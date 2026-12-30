"""Offline Index-Time Multi-View Intent Enrichment (`mcp-sifter index --enrich`).

Zero-leakage invariant:
  - Generates 3-5 natural everyday user request phrases per tool STRICTLY from that
    single tool's `{routing_name, clean_title, clean_description, inputSchema}` at
    offline index-build time.
  - Zero access to `benchmark/*`, `train`/`cal`/`test` queries, or cluster definitions.
  - Caches deterministically on disk keyed by `sha256(canonical_tool_input)` and the
    canonical public model identifier (never persisting local filesystem paths).
  - Online routing encodes `{stage1_routing_text, phrase_1, ..., phrase_m}` once at
    index load time and computes Multi-View MaxSim with zero online LLM latency.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .catalog import canonical_json
from .denoiser import DenoisedTool

_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•]+|\d+[\.\)\-:]|\([a-zA-Z0-9]+\))\s*")
_WHITESPACE_RE = re.compile(r"\s+")
_LOCAL_PATH_HINT_RE = re.compile(r"^(/|[A-Za-z]:\\|~)")


def canonicalize_public_model_id(model_path_or_repo: str, explicit_label: str | None = None) -> str:
    """Return a clean public HuggingFace repo ID (never leaking a local filesystem path)."""
    if explicit_label and not _LOCAL_PATH_HINT_RE.match(explicit_label.strip()):
        return explicit_label.strip()
    raw = (model_path_or_repo or "").strip()
    if not _LOCAL_PATH_HINT_RE.match(raw) and "/" in raw and not Path(raw).exists():
        return raw
    p = Path(raw)
    name = p.name
    parent = p.parent.name
    if parent in ("mlx-community", "BAAI", "Qwen"):
        return f"{parent}/{name}"
    if name.startswith("models--"):
        parts = name.split("--")
        if len(parts) >= 3:
            return f"{parts[1]}/{parts[2]}"
    return name or "local-llm"


def _summarize_input_modality(input_schema: Mapping[str, Any]) -> str:
    """Summarize concrete inputs the caller holds from `inputSchema` (zero external hints)."""
    props = input_schema.get("properties")
    if not isinstance(props, Mapping) or not props:
        return "no parameters required"
    required = set(input_schema.get("required") or [])
    items: list[str] = []
    for key, spec in list(props.items())[:10]:
        if not isinstance(spec, Mapping):
            items.append(str(key))
            continue
        ptype = str(spec.get("type", "any"))
        tag = "required" if key in required else "optional"
        pdesc = str(spec.get("description", "") or "").strip()
        if len(pdesc) > 96:
            pdesc = pdesc[:93] + "..."
        enum_vals = spec.get("enum")
        enum_note = f" [choices: {', '.join(str(v) for v in enum_vals[:5])}]" if isinstance(enum_vals, list) and enum_vals else ""
        if pdesc:
            items.append(f"{key} ({ptype}, {tag}: {pdesc}{enum_note})")
        else:
            items.append(f"{key} ({ptype}, {tag}{enum_note})")
    return "; ".join(items)


def tool_enrichment_fingerprint(dt: DenoisedTool) -> tuple[str, dict[str, Any]]:
    """Build canonical tool-only payload and its SHA-256 digest for cache indexing."""
    payload = {
        "name": dt.name,
        "routing_name": dt.routing_name,
        "clean_title": dt.clean_title,
        "clean_description": dt.clean_description,
        "input_schema": dt.input_schema,
    }
    digest = hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()
    return digest, payload


def sanitize_enriched_phrases(
    raw_generation: str,
    tool_name: str,
    *,
    routing_name: str | None = None,
    max_phrases: int = 4,
) -> list[str]:
    """Parse and clean 3-5 everyday user intent phrases from raw LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", raw_generation or "", flags=re.DOTALL)
    cleaned = cleaned.replace("```", "\n")

    # Strip accidental raw tool identifiers so views express user intents, not function IDs
    name_variants = {tool_name, tool_name.replace("_", "-")}
    if routing_name and routing_name != tool_name:
        name_variants.add(routing_name)
        name_variants.add(routing_name.replace("_", "-"))
    if "__" in tool_name:
        stem = tool_name.split("__", 1)[1]
        if "_" in stem:
            name_variants.add(stem)
    elif tool_name.count("_") >= 2:
        stem = tool_name.split("_", 1)[1]
        if "_" in stem:
            name_variants.add(stem)

    phrases: list[str] = []
    seen_low: set[str] = set()
    for raw_line in cleaned.splitlines():
        line = _BULLET_PREFIX_RE.sub("", raw_line).strip(" \t\"'`")
        if not line:
            continue
        low_check = line.lower()
        if low_check.startswith(("here are", "sure,", "user phrases", "everyday", "intent:")):
            continue
        for nv in sorted(name_variants, key=len, reverse=True):
            if len(nv) >= 5 and "_" in nv:
                line = re.sub(re.escape(nv), " ", line, flags=re.IGNORECASE)
        line = re.sub(r"/(?:Users|Volumes)/[A-Za-z0-9_.\-]+/", "./workspace/", line)
        line = _WHITESPACE_RE.sub(" ", line).strip(" -:;,.!")
        if not (10 <= len(line) <= 180):
            continue
        norm_key = line.lower()
        if norm_key not in seen_low:
            seen_low.add(norm_key)
            phrases.append(line)
        if len(phrases) >= max_phrases:
            break
    return phrases


def heuristic_schema_phrases(dt: DenoisedTool, *, max_phrases: int = 3) -> list[str]:
    """Pure-CPU zero-LLM deterministic fallback view builder from title & parameter names."""
    views: list[str] = []
    title = (dt.clean_title or dt.routing_name).strip()
    props = (dt.input_schema or {}).get("properties") or {}
    prop_words = [re.sub(r"[_\-]+", " ", str(k)).strip() for k in list(props.keys())[:5]]
    if title and prop_words:
        views.append(f"{title} using {', '.join(prop_words)}")
    elif title:
        views.append(title)
    if dt.clean_description:
        first_clause = re.split(r"[.!?;]", dt.clean_description)[0].strip()
        if 12 <= len(first_clause) <= 160 and first_clause.lower() not in {v.lower() for v in views}:
            views.append(first_clause)
    return views[:max_phrases]


@dataclass(frozen=True)
class EnrichedToolViews:
    """Cached multi-view phrases for a single tool."""

    tool_name: str
    input_sha256: str
    phrases: list[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "input_sha256": self.input_sha256,
            "phrases": list(self.phrases),
        }


class EnrichmentCache:
    """Disk-backed, SHA-256-verified store of index-time multi-view intent phrases."""

    SCHEMA_VERSION = "1.0.0"

    def __init__(
        self,
        entries: Mapping[str, EnrichedToolViews] | None = None,
        *,
        model_id: str = "heuristic-cpu",
        catalog_sha256: str = "",
        phrases_per_tool: int = 4,
        generation_seconds: float = 0.0,
    ) -> None:
        if _LOCAL_PATH_HINT_RE.match(model_id):
            raise ValueError(f"Refusing to record local path in EnrichmentCache model_id: {model_id!r}")
        self.entries: dict[str, EnrichedToolViews] = dict(entries or {})
        self.model_id = model_id
        self.catalog_sha256 = catalog_sha256
        self.phrases_per_tool = int(phrases_per_tool)
        self.generation_seconds = float(generation_seconds)

    def phrases_for(self, dt: DenoisedTool, *, verify_hash: bool = True) -> list[str]:
        item = self.entries.get(dt.name)
        if item is None:
            return []
        if verify_hash:
            digest, _ = tool_enrichment_fingerprint(dt)
            if item.input_sha256 != digest:
                return []
        return list(item.phrases)

    def to_dict(self) -> dict[str, Any]:
        ordered = [self.entries[k].to_dict() for k in sorted(self.entries.keys())]
        mean_phrases = (
            sum(len(e.phrases) for e in self.entries.values()) / max(len(self.entries), 1)
            if self.entries
            else 0.0
        )
        return {
            "schema_version": self.SCHEMA_VERSION,
            "model_id": self.model_id,
            "catalog_sha256": self.catalog_sha256,
            "tool_count": len(self.entries),
            "phrases_per_tool_target": self.phrases_per_tool,
            "mean_phrases_per_tool": round(mean_phrases, 3),
            "generation_seconds": round(self.generation_seconds, 2),
            "zero_query_leakage_contract": "Generated strictly from per-tool {routing_name, clean_title, clean_description, inputSchema} with zero access to train/cal/test queries.",
            "tools": ordered,
        }

    def save(self, path: str | Path) -> None:
        out_p = Path(path).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "EnrichmentCache":
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        entries: dict[str, EnrichedToolViews] = {}
        for row in raw.get("tools", []):
            tname = str(row["tool_name"])
            entries[tname] = EnrichedToolViews(
                tool_name=tname,
                input_sha256=str(row["input_sha256"]),
                phrases=[str(p) for p in row.get("phrases", []) if str(p).strip()],
            )
        return cls(
            entries,
            model_id=canonicalize_public_model_id(str(raw.get("model_id", "unknown"))),
            catalog_sha256=str(raw.get("catalog_sha256", "")),
            phrases_per_tool=int(raw.get("phrases_per_tool_target", 4)),
            generation_seconds=float(raw.get("generation_seconds", 0.0)),
        )


def build_enrichment_messages(dt: DenoisedTool, *, phrases_per_tool: int = 4) -> list[dict[str, str]]:
    """Construct generic, benchmark-agnostic offline enrichment prompt for a single tool."""
    inputs_summary = _summarize_input_modality(dt.input_schema)
    system_msg = (
        f"You generate offline search index aliases for developer tools. Given one tool's summary "
        f"and its exact input parameters, write {phrases_per_tool} distinct, natural everyday sentences "
        f"a person would ask when they need this specific tool. Reflect what concrete inputs the user "
        f"actually provides (for example, live URL/hostname/code lookup versus pre-counted numeric metrics "
        f"or raw pasted text), use plain everyday vocabulary rather than internal function identifiers "
        f"or billing boilerplate, and output ONLY {phrases_per_tool} lines with one request per line."
    )
    user_msg = (
        f"Capability title: {dt.clean_title or dt.routing_name}\n"
        f"Summary: {dt.clean_description}\n"
        f"Inputs provided by user: {inputs_summary}\n\n"
        f"{phrases_per_tool} everyday user requests (one per line):"
    )
    return [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]


class MLXIndexEnricher:
    """Offline MLX local-LLM multi-view intent generator (`Qwen3.5-4B-MLX-4bit` default)."""

    def __init__(
        self,
        model_path_or_repo: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
        *,
        public_model_id: str | None = None,
        phrases_per_tool: int = 4,
        batch_size: int = 16,
        max_tokens: int = 112,
    ) -> None:
        self.model_path_or_repo = model_path_or_repo
        self.public_model_id = canonicalize_public_model_id(model_path_or_repo, public_model_id)
        self.phrases_per_tool = int(phrases_per_tool)
        self.batch_size = int(batch_size)
        self.max_tokens = int(max_tokens)
        self._model: Any = None
        self._tokenizer: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import mlx_lm

        self._model, self._tokenizer = mlx_lm.load(self.model_path_or_repo)

    def enrich_catalog(
        self,
        denoised_tools: Sequence[DenoisedTool],
        *,
        catalog_sha256: str = "",
        existing_cache: EnrichmentCache | None = None,
        cache_out_path: str | Path | None = None,
        progress_callback: Callable[[int, int], None] | None = None,
    ) -> EnrichmentCache:
        """Enrich all tools in `denoised_tools`, reusing valid SHA-256 hits from `existing_cache`."""
        entries: dict[str, EnrichedToolViews] = {}
        pending: list[tuple[DenoisedTool, str]] = []

        for dt in denoised_tools:
            digest, _ = tool_enrichment_fingerprint(dt)
            if existing_cache is not None:
                cached_phrases = existing_cache.phrases_for(dt, verify_hash=True)
                if cached_phrases:
                    entries[dt.name] = EnrichedToolViews(dt.name, digest, cached_phrases)
                    continue
            pending.append((dt, digest))

        t0 = time.perf_counter()
        if pending:
            self._ensure_loaded()
            import mlx_lm
            from mlx_lm.sample_utils import make_sampler

            target_m = getattr(self._model, "language_model", self._model)
            sampler = make_sampler(temp=0.0)
            use_batch = hasattr(mlx_lm, "batch_generate")

            for start in range(0, len(pending), self.batch_size):
                chunk = pending[start : start + self.batch_size]
                prompt_texts: list[str] = []
                prompt_token_lists: list[list[int]] = []
                for dt, _ in chunk:
                    msgs = build_enrichment_messages(dt, phrases_per_tool=self.phrases_per_tool)
                    try:
                        txt = self._tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                        )
                    except TypeError:
                        txt = self._tokenizer.apply_chat_template(
                            msgs, tokenize=False, add_generation_prompt=True
                        )
                    prompt_texts.append(txt)
                    prompt_token_lists.append(self._tokenizer.encode(txt))

                raw_outputs: list[str]
                if use_batch and len(chunk) > 1:
                    try:
                        resp = mlx_lm.batch_generate(
                            target_m,
                            self._tokenizer,
                            prompts=prompt_token_lists,
                            max_tokens=self.max_tokens,
                            sampler=sampler,
                            verbose=False,
                        )
                        raw_outputs = list(resp.texts)
                    except Exception:
                        raw_outputs = [
                            str(
                                mlx_lm.generate(
                                    self._model,
                                    self._tokenizer,
                                    prompt=pt,
                                    max_tokens=self.max_tokens,
                                    sampler=sampler,
                                    verbose=False,
                                )
                            )
                            for pt in prompt_texts
                        ]
                else:
                    raw_outputs = [
                        str(
                            mlx_lm.generate(
                                self._model,
                                self._tokenizer,
                                prompt=pt,
                                max_tokens=self.max_tokens,
                                sampler=sampler,
                                verbose=False,
                            )
                        )
                        for pt in prompt_texts
                    ]

                for (dt, digest), raw_out in zip(chunk, raw_outputs):
                    phrases = sanitize_enriched_phrases(
                        raw_out,
                        dt.name,
                        routing_name=dt.routing_name,
                        max_phrases=self.phrases_per_tool,
                    )
                    if not phrases:
                        phrases = heuristic_schema_phrases(dt, max_phrases=3)
                    entries[dt.name] = EnrichedToolViews(dt.name, digest, phrases)

                if progress_callback is not None:
                    progress_callback(min(start + len(chunk), len(pending)), len(pending))

        elapsed = time.perf_counter() - t0
        total_gen_s = (existing_cache.generation_seconds if existing_cache and not pending else elapsed)
        cache = EnrichmentCache(
            entries,
            model_id=self.public_model_id,
            catalog_sha256=catalog_sha256,
            phrases_per_tool=self.phrases_per_tool,
            generation_seconds=total_gen_s,
        )
        if cache_out_path is not None:
            cache.save(cache_out_path)
        return cache

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass
