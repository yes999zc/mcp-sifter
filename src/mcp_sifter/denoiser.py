"""Stage-0 protocol-safe MCP Schema Denoiser and catalog audit engine."""

from __future__ import annotations

import collections
import copy
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .catalog import (
    compact_json_bytes,
    compact_json_chars,
    estimate_tokens,
)

NON_ROUTING_FIELDS: tuple[str, ...] = ("outputSchema", "_meta", "annotations")

_CURRENCY_RE = re.compile(r"\$\d+(?:\.\d+)?")
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_URL_RE = re.compile(r"https?://\S+")
_PATH_RE = re.compile(r"(?<!\w)/[A-Za-z0-9_.\-/]+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_PREFIX_TOKEN_RE = re.compile(r"^([A-Za-z0-9]+[_\-.:/])")
_TITLE_PREFIX_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9\-]*\s+)")
_CAMEL_BOUNDARY_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class BoilerplateTemplate:
    """A catalog-wide repetitive template detected statistically across tool descriptions."""

    template: str
    regex_pattern: str
    doc_count: int
    doc_fraction: float
    chars_removed: int


@dataclass(frozen=True)
class PrefixStat:
    """A dominant shared prefix detected across tool names or titles."""

    prefix: str
    field: str
    doc_count: int
    doc_fraction: float


@dataclass(frozen=True)
class DenoisedTool:
    """Protocol-safe denoised representation of an MCP tool.

    Invariant:
      - `raw_tool`, `name`, and `input_schema` are preserved verbatim for MCP execution.
      - `stage1_schema` strips non-routing fields (`outputSchema`, `_meta`, `annotations`)
        and applies cleaned description text while keeping exact `name` and `inputSchema`.
      - `routing_text` is the normalized, boilerplate-free text fed to Stage-1 retrieval.
    """

    name: str
    routing_name: str
    raw_title: str
    clean_title: str
    raw_description: str
    clean_description: str
    input_schema: dict[str, Any]
    stage1_schema: dict[str, Any]
    raw_text: str
    routing_text: str
    raw_tool: dict[str, Any] = field(repr=False)


@dataclass(frozen=True)
class FieldBreakdown:
    """Byte/character/token breakdown for a single top-level MCP tool field."""

    field: str
    present_count: int
    chars: int
    bytes: int
    estimated_tokens: int
    share_pct: float
    stripped_in_stage1: bool


@dataclass(frozen=True)
class CrowdingMetrics:
    """Geometric cosine crowding / anisotropy diagnostics before vs. after denoising."""

    mean_pairwise_cosine: float
    mean_top5_neighbor_cosine: float
    p95_top1_neighbor_cosine: float
    top1_variance_ratio: float
    effective_rank: float


@dataclass(frozen=True)
class AuditReport:
    """Comprehensive Stage-0 audit report for an MCP tools/list catalog."""

    tool_count: int
    raw_bytes: int
    raw_chars: int
    raw_estimated_tokens: int
    stage1_bytes: int
    stage1_chars: int
    stage1_estimated_tokens: int
    bytes_saved: int
    bytes_reduction_pct: float
    tokens_saved: int
    tokens_reduction_pct: float
    raw_description_chars: int
    clean_description_chars: int
    description_reduction_pct: float
    non_routing_chars_removed: int
    boilerplate_chars_removed: int
    field_breakdown: list[FieldBreakdown]
    boilerplate_templates: list[BoilerplateTemplate]
    dominant_prefixes: list[PrefixStat]
    crowding_raw: CrowdingMetrics | None = None
    crowding_denoised: CrowdingMetrics | None = None
    crowding_whitened: CrowdingMetrics | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def format_text(self) -> str:
        lines = [
            "mcp-sifter Stage-0 Catalog Audit",
            "=" * 64,
            f"Tools audited              : {self.tool_count:,}",
            f"Raw payload (compact JSON) : {self.raw_bytes:,} bytes ({self.raw_chars:,} chars, ~{self.raw_estimated_tokens:,} tokens)",
            f"Stage-1 denoised payload   : {self.stage1_bytes:,} bytes ({self.stage1_chars:,} chars, ~{self.stage1_estimated_tokens:,} tokens)",
            f"Total payload reduction    : -{self.bytes_saved:,} bytes (-{self.bytes_reduction_pct:.1f}%, ~{self.tokens_saved:,} tokens saved)",
            f"Description text reduction : {self.raw_description_chars:,} -> {self.clean_description_chars:,} chars (-{self.description_reduction_pct:.1f}%)",
            "",
            "Field Breakdown (Raw Payload):",
        ]
        for fb in self.field_breakdown:
            tag = " [stripped in Stage-1]" if fb.stripped_in_stage1 else ""
            lines.append(
                f"  - {fb.field:<14s} {fb.chars:>9,d} chars (~{fb.estimated_tokens:>7,d} tok, {fb.share_pct:5.1f}%){tag}"
            )

        lines.append("")
        lines.append(f"Detected Dominant Prefixes ({len(self.dominant_prefixes)}):")
        if not self.dominant_prefixes:
            lines.append("  (none)")
        else:
            for ps in self.dominant_prefixes:
                lines.append(
                    f"  - [{ps.field}] {ps.prefix!r} in {ps.doc_count:,}/{self.tool_count:,} tools ({ps.doc_fraction * 100:.1f}%)"
                )

        lines.append("")
        lines.append(f"Detected Catalog Boilerplate Templates ({len(self.boilerplate_templates)}):")
        if not self.boilerplate_templates:
            lines.append("  (none)")
        else:
            for bt in self.boilerplate_templates[:12]:
                preview = bt.template if len(bt.template) <= 84 else bt.template[:81] + "..."
                lines.append(
                    f"  - ({bt.doc_count:>4d}/{self.tool_count}, {bt.doc_fraction * 100:5.1f}%, -{bt.chars_removed:>7,d} chars) {preview}"
                )

        if self.crowding_raw and self.crowding_denoised:
            lines.append("")
            lines.append("Cosine Crowding / Anisotropy (CPU TF-IDF+SVD Geometry):")
            lines.append(
                f"  - Raw Catalog        : mean_cos={self.crowding_raw.mean_pairwise_cosine:.4f}, "
                f"top5_nn={self.crowding_raw.mean_top5_neighbor_cosine:.4f}, "
                f"top1_var={self.crowding_raw.top1_variance_ratio:.4f}, "
                f"eff_rank={self.crowding_raw.effective_rank:.1f}"
            )
            lines.append(
                f"  - Stage-0 Denoised   : mean_cos={self.crowding_denoised.mean_pairwise_cosine:.4f}, "
                f"top5_nn={self.crowding_denoised.mean_top5_neighbor_cosine:.4f}, "
                f"top1_var={self.crowding_denoised.top1_variance_ratio:.4f}, "
                f"eff_rank={self.crowding_denoised.effective_rank:.1f}"
            )
            if self.crowding_whitened:
                lines.append(
                    f"  - + Ridge Whitened   : mean_cos={self.crowding_whitened.mean_pairwise_cosine:.4f}, "
                    f"top5_nn={self.crowding_whitened.mean_top5_neighbor_cosine:.4f}, "
                    f"top1_var={self.crowding_whitened.top1_variance_ratio:.4f}, "
                    f"eff_rank={self.crowding_whitened.effective_rank:.1f}"
                )
        return "\n".join(lines)


def _normalize_sentence_template(sentence: str) -> str:
    """Replace variable numbers, prices, URLs, and paths with placeholders."""
    s = _URL_RE.sub("<URL>", sentence.strip())
    s = _CURRENCY_RE.sub("$<NUM>", s)
    s = _PATH_RE.sub("<PATH>", s)
    s = _NUMBER_RE.sub("<NUM>", s)
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s


def _template_to_regex(template: str) -> re.Pattern[str]:
    """Compile a normalized placeholder template back into a flexible regex matcher."""
    sentinel_map = {
        "<URL>": r"https?://\S+",
        "$<NUM>": r"\$\d+(?:\.\d+)?",
        "<PATH>": r"/[A-Za-z0-9_.\-/]+",
        "<NUM>": r"\d+(?:\.\d+)?",
    }
    pattern = re.escape(template)
    for token, repl in sentinel_map.items():
        pattern = pattern.replace(re.escape(token), repl)
    # Allow minor whitespace variation and optional trailing punctuation.
    pattern = re.sub(r"\\\s+", r"\\s+", pattern)
    return re.compile(pattern)


def _humanize_identifier(identifier: str) -> str:
    """Convert snake_case, kebab-case, dot.case, or camelCase identifier to space-separated words."""
    text = _CAMEL_BOUNDARY_RE.sub(" ", identifier)
    text = re.sub(r"[_\-.:/]+", " ", text)
    return _WHITESPACE_RE.sub(" ", text).strip()


def _format_non_routing_text(raw_tool: Mapping[str, Any], non_routing_fields: Sequence[str]) -> str:
    """Serialize non-routing MCP fields (`outputSchema`, `_meta`, `annotations`) as indexed by naive raw pipelines."""
    chunks: list[str] = []
    for field_name in non_routing_fields:
        val = raw_tool.get(field_name)
        if val is None:
            continue
        if isinstance(val, Mapping):
            # Include field name, top-level keys, and compact scalar values (realistic raw schema indexing)
            sub_parts: list[str] = [field_name]
            props = val.get("properties")
            if isinstance(props, Mapping):
                for pk, pv in list(props.items())[:24]:
                    sub_parts.append(str(pk))
                    if isinstance(pv, Mapping):
                        if "type" in pv:
                            sub_parts.append(str(pv["type"]))
                        if "enum" in pv and isinstance(pv["enum"], list):
                            sub_parts.extend(str(e) for e in pv["enum"][:6])
            else:
                for k, v in list(val.items())[:20]:
                    sub_parts.append(f"{k} {v}")
            chunks.append(" ".join(sub_parts))
        else:
            chunks.append(f"{field_name} {val}")
    return " ".join(chunks)


def _format_input_schema_text(input_schema: Mapping[str, Any], *, include_examples: bool = True) -> str:
    """Extract clean, high-signal routing text from JSON Schema input properties."""
    props = input_schema.get("properties")
    if not isinstance(props, Mapping) or not props:
        return ""
    required = set(input_schema.get("required") or [])
    parts: list[str] = []
    for prop_name, prop_def in props.items():
        if not isinstance(prop_def, Mapping):
            parts.append(_humanize_identifier(str(prop_name)))
            continue
        segs = [_humanize_identifier(str(prop_name))]
        if prop_name in required:
            segs.append("(required)")
        desc = prop_def.get("description")
        if isinstance(desc, str) and desc.strip():
            segs.append(desc.strip())
        enum_vals = prop_def.get("enum")
        if include_examples and isinstance(enum_vals, list) and enum_vals:
            joined = ", ".join(str(v) for v in enum_vals[:8])
            segs.append(f"options: {joined}")
        examples = prop_def.get("examples")
        if include_examples and isinstance(examples, list) and examples:
            joined = ", ".join(str(v) for v in examples[:3])
            segs.append(f"e.g. {joined}")
        parts.append(" ".join(segs))
    return "; ".join(parts)


class SchemaDenoiser:
    """Data-driven Stage-0 MCP schema denoiser.

    Automatically discovers and strips:
      1. Non-routing top-level fields (`outputSchema`, `_meta`, `annotations`).
      2. Catalog-wide repetitive boilerplate templates in tool descriptions
         (detected purely statistically by document frequency, with zero hardcoded
         vendor rules).
      3. Dominant shared prefixes in tool names and titles for index-time routing
         text only, strictly preserving upstream `name` and `inputSchema` verbatim.
    """

    def __init__(
        self,
        *,
        boilerplate_min_fraction: float = 0.08,
        boilerplate_min_count: int = 5,
        boilerplate_min_chars: int = 12,
        prefix_min_fraction: float = 0.15,
        prefix_min_count: int = 5,
        title_prefix_min_fraction: float = 0.25,
        non_routing_fields: Sequence[str] = NON_ROUTING_FIELDS,
    ) -> None:
        self.boilerplate_min_fraction = float(boilerplate_min_fraction)
        self.boilerplate_min_count = int(boilerplate_min_count)
        self.boilerplate_min_chars = int(boilerplate_min_chars)
        self.prefix_min_fraction = float(prefix_min_fraction)
        self.prefix_min_count = int(prefix_min_count)
        self.title_prefix_min_fraction = float(title_prefix_min_fraction)
        self.non_routing_fields = tuple(non_routing_fields)

        self.boilerplate_templates_: list[BoilerplateTemplate] = []
        self.dominant_name_prefixes_: list[PrefixStat] = []
        self.dominant_title_prefixes_: list[PrefixStat] = []
        self._compiled_templates: list[tuple[BoilerplateTemplate, re.Pattern[str]]] = []

    def fit(self, tools: Sequence[Mapping[str, Any]]) -> "SchemaDenoiser":
        """Learn catalog-wide boilerplate templates and dominant prefixes from a tool list."""
        n = len(tools)
        if n == 0:
            self.boilerplate_templates_ = []
            self.dominant_name_prefixes_ = []
            self.dominant_title_prefixes_ = []
            self._compiled_templates = []
            return self

        min_bp_docs = max(self.boilerplate_min_count, int(np.ceil(self.boilerplate_min_fraction * n)))
        min_pfx_docs = max(self.prefix_min_count, int(np.ceil(self.prefix_min_fraction * n)))
        min_title_pfx_docs = max(
            self.prefix_min_count, int(np.ceil(self.title_prefix_min_fraction * n))
        )

        # 1. Detect dominant shared prefixes in tool names & titles
        name_pfx_counts: collections.Counter[str] = collections.Counter()
        title_pfx_counts: collections.Counter[str] = collections.Counter()
        for tool in tools:
            name = str(tool.get("name", ""))
            m = _PREFIX_TOKEN_RE.match(name)
            if m:
                name_pfx_counts[m.group(1)] += 1
            title = str(tool.get("title", "") or "")
            mt = _TITLE_PREFIX_RE.match(title)
            if mt:
                title_pfx_counts[mt.group(1)] += 1

        self.dominant_name_prefixes_ = [
            PrefixStat(prefix=pfx, field="name", doc_count=cnt, doc_fraction=cnt / n)
            for pfx, cnt in name_pfx_counts.most_common()
            if cnt >= min_pfx_docs
        ]
        self.dominant_title_prefixes_ = [
            PrefixStat(prefix=pfx, field="title", doc_count=cnt, doc_fraction=cnt / n)
            for pfx, cnt in title_pfx_counts.most_common()
            if cnt >= min_title_pfx_docs
        ]

        # 2. Detect repetitive sentence-level boilerplate templates across descriptions
        descriptions = [str(tool.get("description", "") or "") for tool in tools]
        sent_doc_freq: collections.Counter[str] = collections.Counter()
        for desc in descriptions:
            seen_in_doc: set[str] = set()
            for raw_sent in _SENTENCE_SPLIT_RE.split(desc):
                norm = _normalize_sentence_template(raw_sent)
                if len(norm) >= self.boilerplate_min_chars and norm not in seen_in_doc:
                    sent_doc_freq[norm] += 1
                    seen_in_doc.add(norm)

        # Also check recurring sentence-ending clause tails separated by "; " or " - " or missing period before high-freq templates
        candidate_templates = [
            (tpl, cnt)
            for tpl, cnt in sent_doc_freq.items()
            if cnt >= min_bp_docs
        ]

        # Sort longest templates first so nested fragments don't double-count prematurely
        candidate_templates.sort(key=lambda kv: (-len(kv[0]), -kv[1]))

        # Compile and count actual occurrences across all descriptions (handles glued sentences without periods)
        compiled_prelim: list[tuple[str, re.Pattern[str]]] = [
            (tpl, _template_to_regex(tpl)) for tpl, _ in candidate_templates
        ]

        # Also detect any exact trailing suffix shared by >= 25% of descriptions (for unpunctuated footers)
        if n >= self.boilerplate_min_count:
            tail_counts: collections.Counter[str] = collections.Counter()
            for desc in descriptions:
                d_strip = desc.strip()
                if len(d_strip) >= 32:
                    # Inspect normalized last 1..2 sentences / 120-char tail
                    sents = _SENTENCE_SPLIT_RE.split(d_strip)
                    if sents:
                        tail_norm = _normalize_sentence_template(sents[-1])
                        if len(tail_norm) >= self.boilerplate_min_chars:
                            tail_counts[tail_norm] += 1
            existing_tpls = {tpl for tpl, _ in compiled_prelim}
            for tpl, cnt in tail_counts.most_common(10):
                if cnt >= max(self.boilerplate_min_count, int(np.ceil(0.25 * n))) and tpl not in existing_tpls:
                    compiled_prelim.append((tpl, _template_to_regex(tpl)))
                    existing_tpls.add(tpl)

        # Measure true document coverage and removed chars sequentially
        working = list(descriptions)
        final_templates: list[BoilerplateTemplate] = []
        final_compiled: list[tuple[BoilerplateTemplate, re.Pattern[str]]] = []

        for tpl, regex in compiled_prelim:
            doc_hits = 0
            chars_removed = 0
            for idx, text in enumerate(working):
                matches = list(regex.finditer(text))
                if not matches:
                    continue
                candidate = regex.sub(" ", text)
                candidate = _WHITESPACE_RE.sub(" ", candidate).strip()
                # Safety guardrail: never erase an entire description
                if len(candidate) < 15:
                    continue
                removed = sum(m.end() - m.start() for m in matches)
                if removed > 0:
                    doc_hits += 1
                    chars_removed += removed
                    working[idx] = candidate

            if doc_hits >= min_bp_docs and chars_removed > 0:
                bt = BoilerplateTemplate(
                    template=tpl,
                    regex_pattern=regex.pattern,
                    doc_count=doc_hits,
                    doc_fraction=doc_hits / n,
                    chars_removed=chars_removed,
                )
                final_templates.append(bt)
                final_compiled.append((bt, regex))

        # Order reported templates by chars removed descending
        order = sorted(range(len(final_templates)), key=lambda i: -final_templates[i].chars_removed)
        self.boilerplate_templates_ = [final_templates[i] for i in order]
        self._compiled_templates = [final_compiled[i] for i in order]
        return self

    def clean_description(self, description: str) -> str:
        """Apply learned boilerplate templates to a single description safely."""
        text = description.strip()
        if not text:
            return ""
        for _, regex in self._compiled_templates:
            candidate = _WHITESPACE_RE.sub(" ", regex.sub(" ", text)).strip()
            if len(candidate) >= 15:
                text = candidate
        # Clean stray dangling separators/spaces left at sentence boundaries
        text = re.sub(r"\s+([.,;:])(?=\s|$)", r"\1", text)
        text = _WHITESPACE_RE.sub(" ", text).strip(" -|;:")
        return text or description.strip()

    def normalize_name_for_routing(self, name: str) -> str:
        """Strip learned dominant name prefixes for index-time routing only."""
        stripped = name
        for pfx in self.dominant_name_prefixes_:
            if stripped.startswith(pfx.prefix) and len(stripped) > len(pfx.prefix):
                stripped = stripped[len(pfx.prefix) :]
                break
        return _humanize_identifier(stripped)

    def clean_title(self, title: str) -> str:
        """Strip learned dominant catalog-wide title prefix (e.g., vendor name)."""
        cleaned = title.strip()
        for pfx in self.dominant_title_prefixes_:
            if cleaned.startswith(pfx.prefix) and len(cleaned) > len(pfx.prefix):
                cleaned = cleaned[len(pfx.prefix) :].strip()
                break
        # Also remove dominant name prefix token if repeated inside title (e.g. "x402 ")
        for pfx in self.dominant_name_prefixes_:
            tok = pfx.prefix.rstrip("_-.:/") + " "
            if cleaned.lower().startswith(tok.lower()) and len(cleaned) > len(tok):
                cleaned = cleaned[len(tok) :].strip()
                break
        return cleaned

    def transform_tool(self, tool: Mapping[str, Any]) -> DenoisedTool:
        """Produce a protocol-safe `DenoisedTool` while preserving raw `name` and `inputSchema`."""
        raw_copy = copy.deepcopy(dict(tool))
        name = str(raw_copy["name"])
        raw_title = str(raw_copy.get("title", "") or "")
        raw_desc = str(raw_copy.get("description", "") or "")
        input_schema = copy.deepcopy(raw_copy.get("inputSchema") or {})

        clean_desc = self.clean_description(raw_desc)
        clean_title = self.clean_title(raw_title)
        routing_name = self.normalize_name_for_routing(name)

        # Stage-1 compact wire/routing schema: strips non-routing fields, keeps exact name & inputSchema
        stage1_schema: dict[str, Any] = {}
        for k, v in raw_copy.items():
            if k in self.non_routing_fields:
                continue
            if k == "description":
                stage1_schema[k] = clean_desc
            else:
                stage1_schema[k] = copy.deepcopy(v)

        params_text = _format_input_schema_text(input_schema, include_examples=True)
        non_routing_text = _format_non_routing_text(raw_copy, self.non_routing_fields)

        raw_parts = [p for p in (name, raw_title, raw_desc, params_text, non_routing_text) if p]
        raw_text = "\n".join(raw_parts)

        # Weight normalized name & clean title mildly by repeating concise semantic header once
        routing_parts = [p for p in (routing_name, clean_title, clean_desc, params_text) if p]
        routing_text = "\n".join(routing_parts)

        return DenoisedTool(
            name=name,
            routing_name=routing_name,
            raw_title=raw_title,
            clean_title=clean_title,
            raw_description=raw_desc,
            clean_description=clean_desc,
            input_schema=input_schema,
            stage1_schema=stage1_schema,
            raw_text=raw_text,
            routing_text=routing_text,
            raw_tool=raw_copy,
        )

    def fit_transform(self, tools: Sequence[Mapping[str, Any]]) -> list[DenoisedTool]:
        """Fit catalog statistics and transform every tool."""
        self.fit(tools)
        return [self.transform_tool(t) for t in tools]

    def audit(
        self,
        tools: Sequence[Mapping[str, Any]],
        *,
        compute_crowding: bool = True,
        svd_dim: int = 128,
    ) -> tuple[AuditReport, list[DenoisedTool]]:
        """Run full Stage-0 audit on an MCP tools list, including optional crowding comparison."""
        denoised = self.fit_transform(tools)
        n = len(denoised)

        raw_list = [d.raw_tool for d in denoised]
        stage1_list = [d.stage1_schema for d in denoised]

        raw_bytes = compact_json_bytes(raw_list)
        raw_chars = compact_json_chars(raw_list)
        stage1_bytes = compact_json_bytes(stage1_list)
        stage1_chars = compact_json_chars(stage1_list)

        raw_toks = estimate_tokens(raw_chars)
        stage1_toks = estimate_tokens(stage1_chars)
        bytes_saved = max(0, raw_bytes - stage1_bytes)
        tokens_saved = max(0, raw_toks - stage1_toks)

        # Per-field breakdown across raw tools
        field_chars: collections.Counter[str] = collections.Counter()
        field_bytes: collections.Counter[str] = collections.Counter()
        field_counts: collections.Counter[str] = collections.Counter()
        for t in raw_list:
            for k, v in t.items():
                field_counts[k] += 1
                field_chars[k] += compact_json_chars(v)
                field_bytes[k] += compact_json_bytes(v)

        total_field_chars = sum(field_chars.values()) or 1
        breakdown = [
            FieldBreakdown(
                field=k,
                present_count=field_counts[k],
                chars=field_chars[k],
                bytes=field_bytes[k],
                estimated_tokens=estimate_tokens(field_chars[k]),
                share_pct=100.0 * field_chars[k] / total_field_chars,
                stripped_in_stage1=k in self.non_routing_fields,
            )
            for k, _ in field_chars.most_common()
        ]

        raw_desc_chars = sum(len(d.raw_description) for d in denoised)
        clean_desc_chars = sum(len(d.clean_description) for d in denoised)
        desc_red_pct = (
            100.0 * (raw_desc_chars - clean_desc_chars) / raw_desc_chars
            if raw_desc_chars > 0
            else 0.0
        )

        non_routing_chars = sum(
            field_chars[f] for f in self.non_routing_fields if f in field_chars
        )
        boilerplate_chars = max(0, raw_desc_chars - clean_desc_chars)

        crowding_raw: CrowdingMetrics | None = None
        crowding_denoised: CrowdingMetrics | None = None
        crowding_whitened: CrowdingMetrics | None = None

        if compute_crowding and n >= 6:
            from .encoders import TfidfSvdEncoder
            from .whitening import OnlineRidgeWhitener, compute_crowding_metrics

            dim = min(svd_dim, max(4, n - 2))
            enc_raw = TfidfSvdEncoder(n_components=dim).fit([d.raw_text for d in denoised])
            emb_raw = enc_raw.encode_documents([d.raw_text for d in denoised])
            crowding_raw = compute_crowding_metrics(emb_raw)

            enc_den = TfidfSvdEncoder(n_components=dim).fit([d.routing_text for d in denoised])
            emb_den = enc_den.encode_documents([d.routing_text for d in denoised])
            crowding_denoised = compute_crowding_metrics(emb_den)

            whitener = OnlineRidgeWhitener().fit(emb_den)
            emb_whi = whitener.transform(emb_den)
            crowding_whitened = compute_crowding_metrics(emb_whi)

        report = AuditReport(
            tool_count=n,
            raw_bytes=raw_bytes,
            raw_chars=raw_chars,
            raw_estimated_tokens=raw_toks,
            stage1_bytes=stage1_bytes,
            stage1_chars=stage1_chars,
            stage1_estimated_tokens=stage1_toks,
            bytes_saved=bytes_saved,
            bytes_reduction_pct=(100.0 * bytes_saved / raw_bytes) if raw_bytes > 0 else 0.0,
            tokens_saved=tokens_saved,
            tokens_reduction_pct=(100.0 * tokens_saved / raw_toks) if raw_toks > 0 else 0.0,
            raw_description_chars=raw_desc_chars,
            clean_description_chars=clean_desc_chars,
            description_reduction_pct=desc_red_pct,
            non_routing_chars_removed=non_routing_chars,
            boilerplate_chars_removed=boilerplate_chars,
            field_breakdown=breakdown,
            boilerplate_templates=list(self.boilerplate_templates_),
            dominant_prefixes=list(self.dominant_name_prefixes_) + list(self.dominant_title_prefixes_),
            crowding_raw=crowding_raw,
            crowding_denoised=crowding_denoised,
            crowding_whitened=crowding_whitened,
        )
        return report, denoised
