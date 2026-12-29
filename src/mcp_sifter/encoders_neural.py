"""Optional zero-fine-tuning neural encoders, cross-encoder reranker, and full-JSON E2E evaluators.

Implements:
  - `BgeM3Encoder` (`BAAI/bge-m3`, CLS pooling, `max_length=512` unified).
  - `Qwen4BPrefillEncoder` (`Qwen/Qwen3-4B` & `Qwen3.5-*` MLX static prefill, `max_length=512` unified).
  - `BgeRerankerV2M3` (`BAAI/bge-reranker-v2-m3` Stage-1.5 cross-encoder reranker, `max_length=512`,
    `truncation="only_second"`, parameter-free composite score with Stage-1 monotone tail floor).
  - `MLXToolCallEvaluator` & `OpenAICompatToolCallEvaluator`: full untruncated MCP JSON tool-call
    evaluators (`|Y| in {0, 1, 2+}`) with strict `inputSchema` argument-key validation, supporting
    both local MLX models (4B/9B/14B x 4-bit/8-bit/BF16) and cloud `deepseek-chat` API (`temp=0`).
  - Backwards-compatible `Qwen4BToolSelector` single-tool helper.

All heavy neural dependencies (`torch`, `transformers`, `mlx`, `mlx_lm`) are imported lazily so
pure-CPU installations of `mcp-sifter` remain zero-bloat (`numpy` + `scipy`).
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Mapping, Sequence

import numpy as np

from .catalog import compact_json
from .conformal import build_composite_rerank_scores
from .encoders import BaseEncoder, l2_normalize_rows
from .enrichment import canonicalize_public_model_id


def _paley_hadamard_20() -> np.ndarray:
    """Exact 20x20 Paley Type-I orthogonal Hadamard matrix (q = 19, q == 3 mod 4)."""
    q = 19
    quad_res = {(x * x) % q for x in range(1, q)}
    q_mat = np.zeros((q, q), dtype=np.float64)
    for i in range(q):
        for j in range(q):
            diff = (i - j) % q
            if diff != 0:
                q_mat[i, j] = 1.0 if diff in quad_res else -1.0
    h = np.ones((20, 20), dtype=np.float64)
    h[1:, 1:] = q_mat - np.eye(q, dtype=np.float64)
    h[0, 1:] = 1.0
    h[1:, 0] = 1.0
    return h / np.sqrt(20.0)


def _sylvester_hadamard(n: int) -> np.ndarray:
    """Normalized power-of-two Sylvester Hadamard matrix (n must be a power of 2)."""
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(float(n))


def apply_kronecker_hadamard_2560(vectors: np.ndarray, *, seed: int = 2026) -> np.ndarray:
    """Exact 0%-padding orthogonal Kronecker-Hadamard transform (H_20^Paley x H_128) for d=2560."""
    x = np.asarray(vectors, dtype=np.float64)
    if x.shape[-1] != 2560:
        raise ValueError(f"Expected last dimension 2560, got {x.shape[-1]}.")
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=2560)
    h20 = _paley_hadamard_20()
    h128 = _sylvester_hadamard(128)
    xs = (x * signs).reshape(-1, 20, 128)
    rot = np.einsum("ij,njk,lk->nil", h20, xs, h128, optimize=True)
    return rot.reshape(x.shape)


class BgeM3Encoder(BaseEncoder):
    """Official unmodified `BAAI/bge-m3` dense encoder (`CLS` pooling, 1024-d, `max_length=512`)."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-m3",
        *,
        device: str | None = None,
        batch_size: int = 32,
        max_length: int = 512,
        local_files_only: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.public_model_id = canonicalize_public_model_id(model_name)
        self.name = f"bge_m3:{self.public_model_id}"
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.local_files_only = local_files_only
        self._requested_device = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"
        self._dim: int = 1024

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoTokenizer

        if self._requested_device is not None:
            dev = self._requested_device
        elif torch.backends.mps.is_available():
            dev = "mps"
        elif torch.cuda.is_available():
            dev = "cuda"
        else:
            dev = "cpu"
        self._device = dev

        if self.local_files_only is not None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
            self._model = AutoModel.from_pretrained(self.model_name, local_files_only=self.local_files_only)
        else:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModel.from_pretrained(self.model_name, local_files_only=True)
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModel.from_pretrained(self.model_name)

        self._model.eval()
        if dev in ("mps", "cuda"):
            self._model = self._model.to(device=dev, dtype=torch.float16)
        else:
            self._model = self._model.to(device=dev)
        self._dim = int(getattr(self._model.config, "hidden_size", 1024))

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def device(self) -> str:
        self._ensure_loaded()
        return self._device

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        self._ensure_loaded()
        if not texts:
            return np.empty((0, self._dim), dtype=np.float64)

        import torch

        chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(texts), self.batch_size):
                batch = list(texts[start : start + self.batch_size])
                enc = self._tokenizer(
                    batch,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                outputs = self._model(**enc)
                cls_vec = outputs.last_hidden_state[:, 0].detach().to("cpu", dtype=torch.float32).numpy()
                chunks.append(cls_vec)

        return l2_normalize_rows(np.vstack(chunks))

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._tokenizer = None
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass


class BgeRerankerV2M3:
    """Official unmodified `BAAI/bge-reranker-v2-m3` Stage-1.5 cross-encoder reranker.

    Scores Stage-1 Top-M candidate `(query, tool_routing_text)` pairs with `max_length=512`
    and `truncation="only_second"` (so user queries are never truncated by verbose tool texts),
    producing calibrated relevance log-odds `ell(q, j) in R` combined cleanly with Stage-1's
    order-preserving tail floor via `build_composite_rerank_scores`.
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        device: str | None = None,
        batch_size: int = 64,
        max_length: int = 512,
        pool_top_m: int = 20,
        local_files_only: bool | None = None,
    ) -> None:
        self.model_name = model_name
        self.public_model_id = canonicalize_public_model_id(model_name)
        self.batch_size = int(batch_size)
        self.max_length = int(max_length)
        self.pool_top_m = int(pool_top_m)
        self.local_files_only = local_files_only
        self._requested_device = device
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._requested_device is not None:
            dev = self._requested_device
        elif torch.backends.mps.is_available():
            dev = "mps"
        elif torch.cuda.is_available():
            dev = "cuda"
        else:
            dev = "cpu"
        self._device = dev

        if self.local_files_only is not None:
            self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=self.local_files_only)
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.model_name, local_files_only=self.local_files_only
            )
        else:
            try:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, local_files_only=True)
                self._model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_name, local_files_only=True
                )
            except Exception:
                self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
                self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)

        self._model.eval()
        if dev in ("mps", "cuda"):
            dtype = torch.bfloat16 if (dev == "mps" or torch.cuda.is_bf16_supported()) else torch.float16
            self._model = self._model.to(device=dev, dtype=dtype)
        else:
            self._model = self._model.to(device=dev)

    @property
    def device(self) -> str:
        self._ensure_loaded()
        return self._device

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> np.ndarray:
        """Compute cross-encoder relevance logits `(len(pairs),)` in float64."""
        self._ensure_loaded()
        if not pairs:
            return np.empty(0, dtype=np.float64)

        import torch

        out_chunks: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(pairs), self.batch_size):
                chunk = [[q, d] for q, d in pairs[start : start + self.batch_size]]
                enc = self._tokenizer(
                    chunk,
                    padding=True,
                    truncation="only_second",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = self._model(**enc).logits.squeeze(-1).detach().to("cpu", dtype=torch.float32).numpy()
                if logits.ndim == 0:
                    logits = logits.reshape(1)
                out_chunks.append(np.asarray(logits, dtype=np.float64))

        res = np.concatenate(out_chunks, axis=0)
        if not np.all(np.isfinite(res)):
            res = np.nan_to_num(res, nan=-20.0, posinf=20.0, neginf=-20.0)
        return res

    def rerank_stage1_matrix(
        self,
        queries: Sequence[str],
        stage1_scores: np.ndarray,
        tool_texts: Sequence[str],
        *,
        pool_top_m: int | None = None,
    ) -> np.ndarray:
        """Rerank top-M candidates per query and return composite `(Q, N)` score matrix."""
        s1 = np.asarray(stage1_scores, dtype=np.float64)
        single = s1.ndim == 1
        if single:
            s1 = s1[None, :]
        n_q, n_tools = s1.shape
        if n_q != len(queries):
            raise ValueError(f"queries length ({len(queries)}) != stage1_scores rows ({n_q}).")
        if n_q == 0 or n_tools == 0:
            return s1[0] if single else s1.copy()

        m = min(int(pool_top_m or self.pool_top_m), n_tools)
        top_indices = np.argsort(s1, axis=1)[:, ::-1][:, :m]  # (Q, M)
        flat_pairs: list[tuple[str, str]] = []
        for qi in range(n_q):
            q_str = queries[qi]
            for tidx in top_indices[qi]:
                flat_pairs.append((q_str, tool_texts[int(tidx)]))

        flat_logits = self.score_pairs(flat_pairs).reshape(n_q, m)
        composite = build_composite_rerank_scores(s1, top_indices, flat_logits)
        return composite[0] if single else composite

    def close(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        self._tokenizer = None
        try:
            import torch

            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
        except Exception:
            pass


class Qwen4BPrefillEncoder(BaseEncoder):
    """Official unmodified Qwen-4B MLX static-prefill hidden-state encoder (`max_length=512`)."""

    def __init__(
        self,
        model_path_or_repo: str = "Qwen/Qwen3-4B",
        *,
        display_name: str | None = None,
        pooling: str = "mean",
        max_length: int = 512,
        batch_size: int = 8,
        doc_prefix: str = "",
        query_prefix: str = "",
        hadamard_rotate: bool = False,
    ) -> None:
        if pooling not in ("mean", "last"):
            raise ValueError(f"pooling must be 'mean' or 'last', got {pooling!r}.")
        self.model_path_or_repo = model_path_or_repo
        self.public_model_id = canonicalize_public_model_id(model_path_or_repo, display_name)
        self.name = display_name if (display_name and not display_name.startswith("/")) else self.public_model_id
        self.pooling = pooling
        self.max_length = int(max_length)
        self.batch_size = int(batch_size)
        self.doc_prefix = doc_prefix
        self.query_prefix = query_prefix
        self.hadamard_rotate = bool(hadamard_rotate)

        self._model: Any = None
        self._backbone: Any = None
        self._tokenizer: Any = None
        self._dim: int = 2560

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import mlx_lm

        self._model, self._tokenizer = mlx_lm.load(self.model_path_or_repo)
        lm = getattr(self._model, "language_model", self._model)
        self._backbone = getattr(lm, "model", lm)
        args = getattr(lm, "args", getattr(self._model, "args", None))
        self._dim = int(getattr(args, "hidden_size", 2560))

    @property
    def dim(self) -> int:
        return self._dim

    def _encode_batch(self, texts: Sequence[str], prefix: str) -> np.ndarray:
        self._ensure_loaded()
        if not texts:
            return np.empty((0, self._dim), dtype=np.float64)

        import mlx.core as mx

        pad_id = getattr(self._tokenizer, "pad_token_id", None)
        if pad_id is None:
            pad_id = getattr(self._tokenizer, "eos_token_id", 0) or 0

        encoded_ids: list[list[int]] = []
        for txt in texts:
            full = f"{prefix}{txt}" if prefix else txt
            ids = self._tokenizer.encode(full)
            if len(ids) > self.max_length:
                ids = ids[: self.max_length]
            if not ids:
                ids = [int(pad_id)]
            encoded_ids.append(ids)

        order = sorted(range(len(encoded_ids)), key=lambda i: len(encoded_ids[i]))
        out = np.empty((len(texts), self._dim), dtype=np.float64)

        for start in range(0, len(order), self.batch_size):
            batch_idxs = order[start : start + self.batch_size]
            batch_seqs = [encoded_ids[i] for i in batch_idxs]
            lens = [len(seq) for seq in batch_seqs]
            max_len = max(lens)

            padded = np.full((len(batch_seqs), max_len), int(pad_id), dtype=np.int32)
            mask = np.zeros((len(batch_seqs), max_len), dtype=np.float32)
            for row_i, seq in enumerate(batch_seqs):
                padded[row_i, : len(seq)] = seq
                mask[row_i, : len(seq)] = 1.0

            h = self._backbone(mx.array(padded))
            if self.pooling == "last":
                last_idx = mx.array([l - 1 for l in lens], dtype=mx.int32)
                batch_idx = mx.arange(len(batch_seqs), dtype=mx.int32)
                pooled = h[batch_idx, last_idx, :].astype(mx.float32)
            else:
                m_mx = mx.array(mask)[:, :, None]
                denom = mx.maximum(mx.sum(m_mx, axis=1), 1.0)
                pooled = (mx.sum(h.astype(mx.float32) * m_mx, axis=1) / denom).astype(mx.float32)

            mx.eval(pooled)
            arr = np.asarray(pooled, dtype=np.float64)
            for row_i, orig_idx in enumerate(batch_idxs):
                out[orig_idx] = arr[row_i]

        mx.clear_cache()
        if self.hadamard_rotate and out.shape[-1] == 2560:
            out = apply_kronecker_hadamard_2560(out)
        return l2_normalize_rows(out)

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        return self._encode_batch(texts, self.doc_prefix)

    def encode_queries(self, queries: Sequence[str]) -> np.ndarray:
        return self._encode_batch(queries, self.query_prefix)

    def close(self) -> None:
        self._backbone = None
        self._model = None
        self._tokenizer = None
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Full Untruncated MCP JSON Tool-Call Formatting, Parsing & Schema Validation
# ---------------------------------------------------------------------------

FULL_JSON_E2E_SYSTEM_PROMPT = (
    "You are an MCP tool-calling engine. You receive the user's request and an array of MCP tool "
    "definitions in full JSON Schema format.\n"
    "Rules:\n"
    "1. Select every candidate tool needed to fulfill the user's request based on capability match "
    "(usually 1 tool, 2 tools if the request asks for two distinct operations, or 0 tools if NONE of "
    "the candidate tools support the requested operation).\n"
    "2. Even when the user states an intent without concrete literal parameter values yet, still select "
    "the matching tool(s) and populate every key listed in `inputSchema.required` using either values "
    "from the request or a schema-type-valid placeholder/example value. Output `{\"calls\": []}` ONLY "
    "when no candidate tool provides the requested capability.\n"
    "3. Never invent parameter keys outside `inputSchema.properties`.\n"
    "4. Reply with ONLY valid compact JSON in the exact shape:\n"
    "{\"calls\":[{\"name\":\"<exact_tool_name>\",\"arguments\":{...}}]}"
)


def build_full_mcp_json_messages(
    query: str,
    candidate_tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, str]]:
    """Format full untruncated MCP JSON candidate tool definitions (zero `desc[:260]` truncation)."""
    tools_json = "\n".join(compact_json(t) for t in candidate_tools) if candidate_tools else "[]"
    user_msg = (
        f"Available MCP tools (JSON):\n{tools_json}\n\n"
        f"User request: {query}\n\n"
        f"Respond with compact JSON {{\"calls\":[...]}} only:"
    )
    return [
        {"role": "system", "content": FULL_JSON_E2E_SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]


def parse_llm_tool_calls(
    raw_output: str,
    candidate_tools: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Deterministically parse `{"calls": [{"name": ..., "arguments": {...}}]}` from LLM output."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(raw_output or ""), flags=re.DOTALL)
    # Also strip unclosed leading <think> block if a model emitted thinking before JSON
    if "<think>" in cleaned and "</think>" not in cleaned:
        idx_brace = cleaned.find('{"calls"')
        if idx_brace >= 0:
            cleaned = cleaned[idx_brace:]
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned).strip()

    valid_names = [str(t["name"]) for t in candidate_tools]
    valid_set = set(valid_names)

    def _normalize_list(items: Any) -> list[dict[str, Any]] | None:
        if not isinstance(items, list):
            return None
        parsed_calls: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in items:
            if isinstance(entry, str):
                if entry in valid_set and entry not in seen:
                    seen.add(entry)
                    parsed_calls.append({"name": entry, "arguments": {}})
                continue
            if not isinstance(entry, Mapping):
                continue
            tname = str(entry.get("name") or entry.get("tool") or "").strip()
            args = entry.get("arguments")
            if args is None and "params" in entry:
                args = entry.get("params")
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except Exception:
                    args = None
            if tname and tname not in seen:
                seen.add(tname)
                parsed_calls.append({"name": tname, "arguments": args if isinstance(args, Mapping) else args})
        return parsed_calls

    # 1. Direct JSON parse or outermost JSON object/array slice
    candidates_to_try = [cleaned]
    first_obj = cleaned.find("{")
    last_obj = cleaned.rfind("}")
    if 0 <= first_obj < last_obj:
        candidates_to_try.append(cleaned[first_obj : last_obj + 1])

    for snippet in candidates_to_try:
        try:
            obj = json.loads(snippet)
        except Exception:
            continue
        if isinstance(obj, Mapping):
            if "calls" in obj:
                norm = _normalize_list(obj["calls"])
                if norm is not None:
                    return norm
            if "name" in obj:
                norm = _normalize_list([obj])
                if norm is not None:
                    return norm
        elif isinstance(obj, list):
            norm = _normalize_list(obj)
            if norm is not None:
                return norm

    if cleaned.upper() in ("NONE", "NULL", "[]", '{"CALLS":[]}'):
        return []

    # Fallback: extract explicit `"name": "<candidate>"` pairs if JSON trailing brace truncated
    fallback_calls: list[dict[str, Any]] = []
    seen_fb: set[str] = set()
    for m in re.finditer(r'"name"\s*:\s*"([^"]+)"', cleaned):
        nm = m.group(1).strip()
        if nm in valid_set and nm not in seen_fb:
            seen_fb.add(nm)
            # Mark arguments=None when outer JSON failed to parse so schema validator flags incomplete JSON honestly!
            fallback_calls.append({"name": nm, "arguments": None})
    return fallback_calls


def validate_calls_against_schemas(
    calls: Sequence[Mapping[str, Any]],
    schema_by_name: Mapping[str, Mapping[str, Any]],
    allowed_candidate_names: set[str],
) -> tuple[bool, list[str]]:
    """Verify every predicted call's tool name and argument keys against `inputSchema`.

    Checks:
      1. Every called tool `name` is in `allowed_candidate_names` and `schema_by_name`.
      2. `arguments` is a valid JSON object (`Mapping`, not `None` / truncated).
      3. Every key in `inputSchema.required` is present in `arguments`.
      4. Zero hallucinated keys outside `inputSchema.properties` (unless `properties` is
         absent/empty AND `additionalProperties` is not `False`, or `additionalProperties`
         explicitly allows extra keys via `True` or a sub-schema dict).
    """
    errors: list[str] = []
    for idx, call in enumerate(calls):
        tname = str(call.get("name", ""))
        if tname not in allowed_candidate_names or tname not in schema_by_name:
            errors.append(f"call[{idx}]: tool {tname!r} not in candidate set")
            continue
        args = call.get("arguments")
        if not isinstance(args, Mapping):
            errors.append(f"call[{idx}]({tname}): arguments is not a valid JSON object")
            continue

        tool_def = schema_by_name[tname]
        in_schema = tool_def.get("inputSchema")
        if not isinstance(in_schema, Mapping):
            continue

        req_keys = [str(k) for k in (in_schema.get("required") or [])]
        missing = [k for k in req_keys if k not in args]
        if missing:
            errors.append(f"call[{idx}]({tname}): missing required keys {missing}")

        props = in_schema.get("properties")
        addl = in_schema.get("additionalProperties", None)
        allows_extra = (addl is True) or isinstance(addl, Mapping) or (not props and addl is not False)
        if isinstance(props, Mapping) and not allows_extra:
            allowed_keys = {str(k) for k in props.keys()}
            unknown = sorted(str(k) for k in args.keys() if str(k) not in allowed_keys)
            if unknown:
                errors.append(f"call[{idx}]({tname}): unknown argument keys {unknown}")

    return (len(errors) == 0), errors


class MLXToolCallEvaluator:
    """Full-JSON end-to-end MCP tool-call evaluator for local MLX checkpoints (`4B / 9B / 14B`)."""

    def __init__(
        self,
        model_path_or_repo: str = "Qwen/Qwen3-4B",
        *,
        display_name: str | None = None,
        max_tokens: int = 192,
        prefill_step_size: int = 384,
        inter_query_yield_s: float = 0.008,
    ) -> None:
        self.model_path_or_repo = model_path_or_repo
        self.display_name = canonicalize_public_model_id(model_path_or_repo, display_name)
        self.max_tokens = int(max_tokens)
        self.prefill_step_size = int(prefill_step_size)
        self.inter_query_yield_s = float(inter_query_yield_s)
        self._model: Any = None
        self._tokenizer: Any = None
        self._call_counter: int = 0

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import mlx_lm

        self._model, self._tokenizer = mlx_lm.load(self.model_path_or_repo)

    def evaluate_query(
        self,
        query: str,
        candidate_tools: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Run deterministic greedy (`temp=0.0`) full-JSON MCP tool selection on one query."""
        if not candidate_tools:
            return {
                "calls": [],
                "selected_names": [],
                "raw_output": '{"calls":[]}',
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "llm_latency_ms": 0.0,
            }
        self._ensure_loaded()

        import mlx.core as mx
        from mlx_lm import generate
        from mlx_lm.sample_utils import make_sampler

        messages = build_full_mcp_json_messages(query, candidate_tools)
        try:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            prompt = self._tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )

        prompt_tokens = len(self._tokenizer.encode(prompt))
        sampler = make_sampler(temp=0.0)
        t0 = time.perf_counter()
        raw_out = str(
            generate(
                self._model,
                self._tokenizer,
                prompt=prompt,
                max_tokens=self.max_tokens,
                sampler=sampler,
                prefill_step_size=self.prefill_step_size,
                verbose=False,
            )
        )
        llm_ms = (time.perf_counter() - t0) * 1000.0
        comp_tokens = len(self._tokenizer.encode(raw_out)) if raw_out else 0
        calls = parse_llm_tool_calls(raw_out, candidate_tools)
        self._call_counter += 1
        if self._call_counter % 64 == 0:
            mx.clear_cache()
        if self.inter_query_yield_s > 0.0:
            time.sleep(self.inter_query_yield_s)

        return {
            "calls": calls,
            "selected_names": [str(c["name"]) for c in calls],
            "raw_output": raw_out.strip()[:400],
            "prompt_tokens": prompt_tokens,
            "completion_tokens": comp_tokens,
            "llm_latency_ms": round(llm_ms, 2),
        }

    def close(self) -> None:
        self._model = None
        self._tokenizer = None
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass


DEEPSEEK_V4_PRICING_USD_PER_MTOK: dict[str, dict[str, Any]] = {
    "deepseek-flash": {
        "official_name": "DeepSeek-V4.1-Flash",
        "input_cache_miss": 0.30,
        "input_cache_hit": 0.006,
        "output": 1.20,
        "off_peak_discount_factor": 0.50,
    },
    "deepseek-v4-pro": {
        "official_name": "DeepSeek-V4-Pro",
        "input_cache_miss": 1.32,
        "input_cache_hit": 0.044,
        "output": 3.96,
        "off_peak_discount_factor": 0.50,
    },
}


class OpenAICompatToolCallEvaluator:
    """Zero-dependency OpenAI-compatible cloud API evaluator (e.g. `deepseek-flash`, `deepseek-v4-pro`).

    Reads API credentials exclusively from an environment variable at call time and never
    logs, stores, or serializes any credential material.
    """

    def __init__(
        self,
        *,
        base_url: str = "https://api.deepseek.com",
        model: str = "deepseek-flash",
        api_key_env: str = "DEEPSEEK_API_KEY",
        display_name: str | None = None,
        max_tokens: int = 360,
        timeout_s: float = 90.0,
        max_retries: int = 3,
        disable_thinking: bool = True,
        input_price_per_mtok_usd: float | None = None,
        cache_hit_input_price_per_mtok_usd: float | None = None,
        output_price_per_mtok_usd: float | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key_env = api_key_env
        self.display_name = display_name or model
        self.max_tokens = int(max_tokens)
        self.timeout_s = float(timeout_s)
        self.max_retries = int(max_retries)
        self.disable_thinking = bool(disable_thinking)
        preset = DEEPSEEK_V4_PRICING_USD_PER_MTOK.get(model, {})
        self.official_model_name = str(preset.get("official_name", model))
        self.input_price_per_mtok_usd = float(
            input_price_per_mtok_usd if input_price_per_mtok_usd is not None else preset.get("input_cache_miss", 0.30)
        )
        self.cache_hit_input_price_per_mtok_usd = float(
            cache_hit_input_price_per_mtok_usd
            if cache_hit_input_price_per_mtok_usd is not None
            else preset.get("input_cache_hit", 0.006)
        )
        self.output_price_per_mtok_usd = float(
            output_price_per_mtok_usd if output_price_per_mtok_usd is not None else preset.get("output", 1.20)
        )

    def _get_api_key(self) -> str:
        val = os.environ.get(self.api_key_env, "").strip()
        if not val:
            raise RuntimeError(
                f"Environment variable {self.api_key_env!r} is not set; required for {self.display_name} evaluation."
            )
        return val

    def evaluate_query(
        self,
        query: str,
        candidate_tools: Sequence[Mapping[str, Any]],
    ) -> dict[str, Any]:
        """Call OpenAI-compatible `/chat/completions` (`temperature=0`) for one query."""
        if not candidate_tools:
            return {
                "calls": [],
                "selected_names": [],
                "raw_output": '{"calls":[]}',
                "prompt_tokens": 0,
                "prompt_cache_hit_tokens": 0,
                "prompt_cache_miss_tokens": 0,
                "completion_tokens": 0,
                "llm_latency_ms": 0.0,
            }

        api_key = self._get_api_key()
        messages = build_full_mcp_json_messages(query, candidate_tools)
        endpoint = f"{self.base_url}/chat/completions"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
        if self.disable_thinking and self.model.startswith("deepseek-"):
            payload["thinking"] = {"type": "disabled"}
        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(
                endpoint,
                data=body_bytes,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {api_key}",
                },
                method="POST",
            )
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw_body = resp.read().decode("utf-8")
                llm_ms = (time.perf_counter() - t0) * 1000.0
                parsed = json.loads(raw_body)
                choices = parsed.get("choices") or []
                content = str(((choices[0].get("message") or {}).get("content")) or "") if choices else ""
                usage = parsed.get("usage") or {}
                p_tok = int(usage.get("prompt_tokens", 0))
                c_tok = int(usage.get("completion_tokens", 0))
                hit_tok = int(usage.get("prompt_cache_hit_tokens", 0))
                miss_tok = int(usage.get("prompt_cache_miss_tokens", max(p_tok - hit_tok, 0)))
                calls = parse_llm_tool_calls(content, candidate_tools)
                return {
                    "calls": calls,
                    "selected_names": [str(c["name"]) for c in calls],
                    "raw_output": content.strip()[:400],
                    "prompt_tokens": p_tok,
                    "prompt_cache_hit_tokens": hit_tok,
                    "prompt_cache_miss_tokens": miss_tok,
                    "completion_tokens": c_tok,
                    "llm_latency_ms": round(llm_ms, 2),
                }
            except urllib.error.HTTPError as exc:
                # Retry without optional fields if an OpenAI-compatible endpoint rejects them, or on 429/5xx
                if exc.code == 400 and ("thinking" in payload or "response_format" in payload):
                    if "thinking" in payload:
                        payload.pop("thinking", None)
                    else:
                        payload.pop("response_format", None)
                    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    continue
                last_err = RuntimeError(f"HTTP {exc.code} from {self.base_url}")
                if exc.code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err from None
            except Exception as exc:
                last_err = RuntimeError(f"{type(exc).__name__} calling {self.base_url}")
                if attempt + 1 < self.max_retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise last_err from None

        raise last_err or RuntimeError(f"Failed calling {self.base_url}")

    def evaluate_batch_concurrent(
        self,
        items: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
        *,
        max_workers: int = 6,
    ) -> list[dict[str, Any]]:
        """Evaluate `(query, candidate_tools)` items concurrently while preserving exact order."""
        results: list[dict[str, Any] | None] = [None] * len(items)
        with ThreadPoolExecutor(max_workers=max(1, int(max_workers))) as pool:
            fut_to_idx = {
                pool.submit(self.evaluate_query, q, cands): idx
                for idx, (q, cands) in enumerate(items)
            }
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                results[idx] = fut.result()
        return [r if r is not None else {} for r in results]

    def close(self) -> None:
        return None


class Qwen4BToolSelector:
    """Backwards-compatible single-tool selector wrapper using `MLXToolCallEvaluator`."""

    def __init__(
        self,
        model_path_or_repo: str = "Qwen/Qwen3-4B",
        *,
        display_name: str | None = None,
        max_tokens: int = 24,
    ) -> None:
        self.model_path_or_repo = model_path_or_repo
        self.display_name = canonicalize_public_model_id(model_path_or_repo, display_name)
        self.max_tokens = int(max_tokens)
        self._evaluator = MLXToolCallEvaluator(
            model_path_or_repo,
            display_name=self.display_name,
            max_tokens=max(int(max_tokens), 128),
        )

    def select_tool(
        self,
        query: str,
        candidate_tools: Sequence[Mapping[str, Any]],
        *,
        strip_non_routing: bool = True,
    ) -> dict[str, Any]:
        del strip_non_routing
        if not candidate_tools:
            return {
                "selected_tool": "NONE",
                "raw_output": "NONE",
                "prompt_tokens": 0,
                "llm_latency_ms": 0.0,
            }
        out = self._evaluator.evaluate_query(query, candidate_tools)
        chosen = out["selected_names"][0] if out["selected_names"] else "NONE"
        return {
            "selected_tool": chosen,
            "raw_output": out["raw_output"],
            "prompt_tokens": out["prompt_tokens"],
            "llm_latency_ms": out["llm_latency_ms"],
        }

    def close(self) -> None:
        self._evaluator.close()
