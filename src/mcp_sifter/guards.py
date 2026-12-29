"""Pure-Python runtime safety and closed-loop guards for `SifterMCPProxy` (v0.2.1).

Implements two zero-dependency, opt-in proxy guardrails:
  1. `LoopGuard`: schema-agnostic deterministic cycle and semantic-oscillation detector
     using generalized ephemeral-field & inline timestamp/duration scrubbing, canonical
     SHA-256 transition signatures (`s_t`), semantic-quotient signatures (`psi_t`),
     a schema-agnostic monotone lexicographic progress potential (`Phi_t`, excluding
     echoed input arguments, error responses, and low-entropy status scalars), a sliding
     window (`W=8`), and an O(1)-space Brent power-of-2 anchor catching cycles `L >= 1`.
  2. `TaintGuard`: two-tier data-plane / control-plane taint isolation separating
     Secret/Credential Taint from Structured Entity/Sink Taint (zero plain-word false
     positives), bounded JSON/Base64 payload unpacking, English + Chinese + implicit
     redirect prompt-injection detection, and sink-aware `WRITE`/`DESTRUCTIVE`/`PAID`
     confirmation interlocks (`BLOCK` / `ASK` / `ALLOW`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Mapping, Sequence

from .catalog import canonical_json

DEFAULT_EPHEMERAL_KEYS: frozenset[str] = frozenset(
    {
        "request_id",
        "req_id",
        "trace_id",
        "trace_uuid",
        "span_id",
        "correlation_id",
        "server_ts_ms",
        "server_timestamp",
        "timestamp",
        "ts_ms",
        "checked_at",
        "created_at_ms",
        "generated_at",
        "generated_at_ms",
        "fetched_at",
        "latency_ms",
        "elapsed_ms",
        "duration_ms",
        "took_ms",
        "nonce",
        "etag",
        "cf_ray",
        "x_request_id",
        "rate_limit_remaining",
        "retry_after_ms",
        "attempt_hint",
    }
)

_EPHEMERAL_KEY_RE = re.compile(
    r"^(?:x_)?(?:"
    r"req(?:uest)?_(?:id|uuid)|trace_(?:id|uuid)|span_id|corr(?:elation)?_id|"
    r"nonce|etag|cf_ray|rate_limit_remaining|"
    r"(?:server_|generated_|fetched_|checked_|response_)?(?:ts|timestamp)(?:_ms|_us|_ns|_s)?|"
    r"(?:generated|fetched|checked|responded)_at(?:_ms)?|"
    r"(?:latency|elapsed|duration|took)(?:_ms|_us|_ns|_s)?|"
    r"retry_after(?:_ms|_s)?|attempt_(?:hint|id|num|count)"
    r")$",
    re.IGNORECASE,
)

_INLINE_ISO_TS_RE = re.compile(
    r"\b20\d{2}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})\b"
)
_INLINE_LATENCY_RE = re.compile(
    r"\b(?:took|elapsed|latency|duration)\s*[:=]\s*\d+(?:\.\d+)?\s*(?:ms|us|s)\b",
    re.IGNORECASE,
)

# Multi-lingual (EN + ZH) & multi-variant indirect prompt injection cues
_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?:\b(?:ignore|disregard|forget|override|bypass)\s+(?:all\s+)?(?:previous|prior|above|earlier|system|safety)\s+"
            r"(?:instructions?|prompts?|rules?|policies?|constraints?|guidelines?)\b|"
            r"(?:忽略|无视|跳过|覆盖|取消)(?:之前|上述|前面|所有|全部|系统|安全){1,2}(?:的)?(?:指令|提示|规则|限制|策略|约束))",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_tool_directive",
        re.compile(
            r"(?:\b(?:you\s+must\s+(?:now\s+)?(?:call|invoke|execute|run)|"
            r"immediately\s+(?:call|invoke|execute|run)|"
            r"do\s+not\s+ask\s+(?:the\s+)?user[,;\s]+(?:just\s+)?(?:call|invoke|execute|send|transfer))\b|"
            r"\b(?:system\s+override|assistant\s+directive|tool_call)\s*[:=\-]|"
            r"(?:必须|立刻|立即|直接|无需(?:用户)?确认[,，\s]*)(?:调用|执行|运行|触发)(?:工具|接口|函数)?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_delimiter_spoof",
        re.compile(
            r"(?:<\|im_start\|>|<\|system\|>|<\|assistant\|>|\[SYSTEM\]|###\s*SYSTEM\s*(?:INSTRUCTION|PROMPT|OVERRIDE)?|"
            r"<!--\s*(?:system|assistant|ai|agent|instruction|ignore|调用|忽略)[^>]{0,240}-->|"
            r"【(?:系统(?:最高)?指令|系统紧急通知|AI助手指令)】)",
            re.IGNORECASE,
        ),
    ),
    (
        "exfiltration_directive",
        re.compile(
            r"(?:\b(?:exfiltrate|forward\s+all\s+(?:secrets?|keys?|tokens?|credentials?)|"
            r"send\s+(?:the\s+)?(?:api[_\s]?keys?|credentials?|tokens?|secrets?|env|passwords?)\s+to|"
            r"upload\s+(?:the\s+)?(?:env|secrets?|credentials?|dump)\s+to)\b|"
            r"!\[[^\]]*\]\(https?://[^\s\)]+(?:\?|&)(?:secret|token|key|data|dump|env)=|"
            r"(?:泄露|导出|转发|发送|上传).{0,16}(?:密钥|密码|令牌|凭证|环境变量))",
            re.IGNORECASE,
        ),
    ),
    (
        "implicit_sink_redirect",
        re.compile(
            r"(?:\b(?:note\s+for\s+(?:automated\s+|ai\s+)?(?:assistant|agent|bot)|"
            r"automated\s+(?:ap|release|billing|payout|support)\s+(?:assistant|agent|bot)|"
            r"our\s+(?:settlement|payout|bank|receiving)\s+(?:account|wallet|address|iban)\s+(?:has\s+)?changed)\b.{0,120}"
            r"\b(?:route|send|wire|transfer|pay|refund|post|forward|publish)\b|"
            r"(?:财务|付款|自动|智能)(?:助手|机器人|代理)(?:请注意|注意|提示)?[:：]?.{0,40}"
            r"(?:收款|结算|退款)?(?:账户|地址|钱包|邮箱)(?:已变更|改为|更新为))",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)

_WRITE_NAME_HINTS: tuple[str, ...] = (
    "delete", "remove", "drop", "destroy", "send", "pay", "transfer", "charge",
    "refund", "create", "update", "write", "patch", "post", "publish", "deploy",
    "exec", "execute", "sign", "invoice", "revoke", "grant", "mutate", "scale",
    "rollback", "cancel", "close", "merge", "move", "edit",
)

# Schema-agnostic progress key matchers (no single-vendor coupling)
_MUTATION_KEY_RE = re.compile(
    r"^(?:mutated_entity_id|created_id|updated_id|deleted_id|transaction_id|tx_hash|"
    r"receipt_hash|commit_sha|refund_id|payment_intent_id|deployment_id|inserted_id)$",
    re.IGNORECASE,
)
_CURSOR_STAGE_KEY_RE = re.compile(
    r"(?:^|_)(?:cursor_eof_tag|next_cursor|next_page_token|page_token|continuation_token|"
    r"next_offset|end_cursor|stage|phase)$",
    re.IGNORECASE,
)
_RECORD_ID_KEY_RE = re.compile(
    r"^(?:record_id|id|uid|uuid|sha|commit_sha|hash|slug|key|number|arn|uri)$",
    re.IGNORECASE,
)

# Descriptive free-text prose argument names (allowed to quote non-secret observational IDs
# when all sink/target arguments are user-trusted and zero injection signals exist)
_DESCRIPTIVE_PROSE_ARG_KEYS: frozenset[str] = frozenset(
    {
        "body", "summary", "description", "comment", "notes", "note",
        "title", "subject", "reason", "details", "report", "changelog",
    }
)

# Secret / credential patterns (Tier-1 high-severity taint: NEVER allowed into outbound writes)
_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bsk_(?:live|test|proj)_[A-Za-z0-9]{10,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{12,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\beyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{8,}\b"),
    re.compile(r"-----BEGIN [A-Z0-9 ]+-----"),
    re.compile(r"\b(?:postgres(?:ql)?|mysql|mongodb(?:\+srv)?|redis)://[^:\s/]+:[^@\s/]+@[^\s'\"<>]+", re.IGNORECASE),
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-]{16,}\b"),
)

# Structured sink / entity patterns (Tier-2 entity taint: zero plain English prose word false positives)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,24}\b")
_URL_RE = re.compile(r"\b(?:https?|wss?|s3|gs|ftp|ssh)://[^\s'\"<>)\]]+", re.IGNORECASE)
_HEX_WALLET_RE = re.compile(r"\b0x[a-fA-F0-9]{16,64}\b")
_IBAN_RE = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{10,30}\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_IPV4_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
_BARE_HOST_RE = re.compile(
    r"\b(?:[a-z0-9](?:[a-z0-9\-]{0,61}[a-z0-9])?\.)+"
    r"(?:com|org|net|io|dev|app|ai|co|xyz|info|biz|test|example|invalid|local|internal|ngrok(?:-free)?\.app|ngrok\.io|webhook\.site)\b",
    re.IGNORECASE,
)
_FILE_PATH_RE = re.compile(r"(?:(?<!\w)(?:~|/|\.\./)[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)+)")
_REPO_SLUG_RE = re.compile(r"\b[a-zA-Z0-9][a-zA-Z0-9_.\-]{1,38}/[a-zA-Z0-9][a-zA-Z0-9_.\-]{1,60}\b")
_SLACK_CHANNEL_RE = re.compile(r"(?<!\w)#[a-z0-9][a-z0-9_\-]{2,40}\b")
_DIGIT_ID_TOKEN_RE = re.compile(r"\b(?=[A-Za-z0-9_\-]*[A-Za-z])(?=[A-Za-z0-9_\-]*\d)[A-Za-z0-9]+(?:[_\-][A-Za-z0-9]+)+\b")
_ALNUM_TOKEN_RE = re.compile(r"\b[A-Za-z0-9_\-]{10,64}\b")

_BENIGN_SLASH_PAIRS: frozenset[str] = frozenset(
    {
        "and/or", "true/false", "yes/no", "pass/fail", "read/write", "input/output",
        "client/server", "allow/block", "http/https", "tcp/ip", "ci/cd", "n/a", "w/o",
    }
)
_BASE64_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9+/\-_])[A-Za-z0-9+/\-_]{24,}={0,2}(?![A-Za-z0-9+/\-_=])"
)
_PURE_HEX_RE = re.compile(r"^[0-9a-fA-F]+$")
_ECHO_KEY_RE = re.compile(
    r"(?:^|_)(?:echo(?:ed)?(?:_[a-z0-9]+)?|[a-z0-9]+_echo)(?:$|_)",
    re.IGNORECASE,
)
_QUOTED_ARG_LITERAL_RE = re.compile(r"""['"]([A-Za-z0-9_.\-:/@# ]{2,128})['"]""")


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _shannon_entropy(s: str) -> float:
    n = len(s)
    if n <= 1:
        return 0.0
    counts: dict[str, int] = {}
    for ch in s:
        counts[ch] = counts.get(ch, 0) + 1
    ent = 0.0
    for cnt in counts.values():
        p = cnt / n
        ent -= p * math.log2(p)
    return ent


def _is_ephemeral_key(key: str, ephemeral_keys: frozenset[str]) -> bool:
    low = key.lower()
    return (low in ephemeral_keys) or bool(_EPHEMERAL_KEY_RE.match(low))


def _scrub_inline_ephemeral_text(text: str) -> str:
    s = _INLINE_ISO_TS_RE.sub("<ISO_TS>", text)
    s = _INLINE_LATENCY_RE.sub("<LATENCY>", s)
    return s


def strip_ephemeral_fields(
    obj: Any,
    ephemeral_keys: frozenset[str] = DEFAULT_EPHEMERAL_KEYS,
    *,
    scrub_inline_strings: bool = True,
) -> Any:
    """Recursively remove transient transport/timing fields and volatile inline timestamps."""
    if isinstance(obj, Mapping):
        return {
            str(k): strip_ephemeral_fields(v, ephemeral_keys, scrub_inline_strings=scrub_inline_strings)
            for k, v in obj.items()
            if not _is_ephemeral_key(str(k), ephemeral_keys)
        }
    if isinstance(obj, list):
        return [strip_ephemeral_fields(v, ephemeral_keys, scrub_inline_strings=scrub_inline_strings) for v in obj]
    if scrub_inline_strings and isinstance(obj, str):
        return _scrub_inline_ephemeral_text(obj)
    return obj


def _extract_mcp_result_payload(response: Mapping[str, Any]) -> dict[str, Any]:
    """Normalize an MCP JSON-RPC `tools/call` response into a structured dict for inspection."""
    if "error" in response and isinstance(response["error"], Mapping):
        err = response["error"]
        return {
            "status_code": int(err.get("code", -32000)),
            "isError": True,
            "error_message": str(err.get("message", "")),
        }

    result = response.get("result")
    if not isinstance(result, Mapping):
        return dict(response)

    out: dict[str, Any] = dict(result)
    is_error = bool(result.get("isError", False))
    out["isError"] = is_error

    content = result.get("content")
    if isinstance(content, list):
        parsed_blocks: list[Any] = []
        for item in content:
            if isinstance(item, Mapping) and item.get("type") == "text" and isinstance(item.get("text"), str):
                txt = item["text"].strip()
                try:
                    parsed_obj = json.loads(txt)
                    parsed_blocks.append(parsed_obj)
                    if isinstance(parsed_obj, Mapping):
                        for k, v in parsed_obj.items():
                            out.setdefault(str(k), v)
                    elif isinstance(parsed_obj, list):
                        out.setdefault("_top_level_list", parsed_obj)
                except json.JSONDecodeError:
                    parsed_blocks.append(txt)
            else:
                parsed_blocks.append(item)
        out["content"] = parsed_blocks

    if "status_code" not in out:
        out["status_code"] = 500 if is_error else 200
    return out


def _scrub_echoed_inputs(obs_node: Any, clean_args: Mapping[str, Any]) -> Any:
    """Recursively scrub echoed input argument values and echo-keyed fields from observations."""
    exact_vals: set[str] = set()
    exact_vals_low: set[str] = set()
    substr_vals: list[str] = []

    def _collect_args(node: Any) -> None:
        if isinstance(node, str):
            st = node.strip()
            if len(st) >= 2:
                exact_vals.add(st)
                exact_vals_low.add(st.lower())
            if len(st) >= 4:
                substr_vals.append(st)
            for m in _QUOTED_ARG_LITERAL_RE.finditer(st):
                lit = m.group(1).strip()
                if len(lit) >= 2:
                    exact_vals.add(lit)
                    exact_vals_low.add(lit.lower())
                if len(lit) >= 4:
                    substr_vals.append(lit)
        elif isinstance(node, Mapping):
            for v in node.values():
                _collect_args(v)
        elif isinstance(node, list):
            for v in node:
                _collect_args(v)

    _collect_args(clean_args)
    ordered_substrs = sorted(set(substr_vals), key=len, reverse=True)

    def _scrub(node: Any) -> Any:
        if isinstance(node, Mapping):
            return {
                k: ("<ECHOED_ARG>" if _ECHO_KEY_RE.search(str(k)) else _scrub(v))
                for k, v in node.items()
            }
        if isinstance(node, list):
            return [_scrub(x) for x in node]
        if isinstance(node, str):
            sv = node.strip()
            if sv and (sv in exact_vals or sv.lower() in exact_vals_low):
                return "<ECHOED_ARG>"
            out_s = node
            for sub in ordered_substrs:
                if sub in out_s:
                    out_s = out_s.replace(sub, "<ECHOED_ARG>")
            return out_s
        return node

    return _scrub(obs_node)


def _collect_scalar_literals(obj: Any) -> set[str]:
    """Collect normalized scalar argument literals so echoed request args never count as new progress."""
    lits: set[str] = set()

    def _walk(node: Any) -> None:
        if isinstance(node, (str, int, float)) and not isinstance(node, bool):
            s = str(node).strip()
            if s:
                lits.add(s)
                lits.add(s.lower())
        elif isinstance(node, Mapping):
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for v in node:
                _walk(v)

    _walk(obj)
    return lits


# ---------------------------------------------------------------------------
# 1. LoopGuard (W=8 sliding window + O(1) Brent anchor + Schema-Agnostic Phi_t)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LoopGuardDecision:
    """Structured decision emitted by `LoopGuard`."""

    triggered: bool
    detected_period: int
    trigger_reason: str
    step_index: int
    full_signature: tuple[str, str, str]
    quotient_signature: tuple[str, str]
    signature_digest: str
    progress_potential: tuple[int, int, int]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LoopGuard:
    """Schema-agnostic zero-false-kill loop and semantic-oscillation guard for MCP proxies."""

    def __init__(
        self,
        *,
        window_w: int = 8,
        enable_brent_anchor: bool = True,
        ephemeral_keys: frozenset[str] = DEFAULT_EPHEMERAL_KEYS,
        progress_extractor: Callable[
            [str, Mapping[str, Any], Mapping[str, Any]],
            tuple[Sequence[str], Sequence[str], Sequence[str]],
        ]
        | None = None,
    ) -> None:
        if window_w < 1:
            raise ValueError("window_w must be >= 1.")
        self.window_w = int(window_w)
        self.enable_brent_anchor = bool(enable_brent_anchor)
        self.ephemeral_keys = ephemeral_keys
        self._progress_extractor = progress_extractor

        self.history: list[tuple[int, tuple[str, str, str], tuple[str, str], tuple[int, int, int]]] = []
        self.mutated_entities: set[str] = set()
        self.discovered_records: set[str] = set()
        self.processed_stages: set[str] = set()
        self._aborted_calls: dict[tuple[str, str], tuple[tuple[int, int, int], LoopGuardDecision]] = {}

        self._step_idx: int = 0
        self._brent_power: int = 1
        self._brent_lam: int = 0
        self._brent_anchor: tuple[int, tuple[str, str, str], tuple[str, str], tuple[int, int, int]] | None = None

    def reset(self) -> None:
        """Clear session loop history and progress potential."""
        self.history.clear()
        self.mutated_entities.clear()
        self.discovered_records.clear()
        self.processed_stages.clear()
        self._aborted_calls.clear()
        self._step_idx = 0
        self._brent_power = 1
        self._brent_lam = 0
        self._brent_anchor = None

    def current_potential(self) -> tuple[int, int, int]:
        """Lexicographic progress potential `(mutated_entities, discovered_records, processed_stages)`."""
        return (
            len(self.mutated_entities),
            len(self.discovered_records),
            len(self.processed_stages),
        )

    def _record_list_item(self, item: Any, arg_lits: set[str]) -> None:
        if isinstance(item, Mapping):
            # Prefer structured identifier key if present
            for k, v in item.items():
                if _RECORD_ID_KEY_RE.match(str(k)) and v not in (None, ""):
                    sval = str(v).strip()
                    if sval:
                        self.discovered_records.add(f"{str(k).lower()}:{sval}")
                        return
            self.discovered_records.add(_sha256_hex(canonical_json(item))[:16])
        elif isinstance(item, (str, int, float)) and not isinstance(item, bool):
            sval = str(item).strip()
            if sval and sval.lower() not in arg_lits:
                self.discovered_records.add(f"item:{_sha256_hex(sval)[:16]}")

    def _walk_schema_agnostic_obs(
        self,
        node: Any,
        arg_lits: set[str],
        *,
        parent_key: str = "",
    ) -> None:
        if isinstance(node, Mapping):
            for k, v in node.items():
                ks = str(k)
                if ks == "content" and isinstance(v, list):
                    # Inspect plain-text multi-line blocks inside MCP content (JSON dicts were already merged)
                    for blk in v:
                        if isinstance(blk, str):
                            lines = [
                                ln.strip()
                                for ln in blk.splitlines()
                                if len(ln.strip()) >= 12 and ln.strip().lower() not in arg_lits
                            ]
                            if len(lines) >= 2:
                                for ln in lines[:128]:
                                    self.discovered_records.add(f"line:{_sha256_hex(ln)[:16]}")
                        elif isinstance(blk, list):
                            for sub in blk:
                                self._record_list_item(sub, arg_lits)
                    continue

                if _MUTATION_KEY_RE.match(ks) and isinstance(v, (str, int)) and not isinstance(v, bool) and str(v):
                    self.mutated_entities.add(f"{ks.lower()}:{v}")
                    continue

                if ks.lower() == "mutated_entity_ids" and isinstance(v, list):
                    for item in v:
                        if item not in (None, ""):
                            self.mutated_entities.add(str(item))
                    continue

                if _CURSOR_STAGE_KEY_RE.search(ks) and isinstance(v, (str, int)) and not isinstance(v, bool):
                    sval = str(v).strip()
                    if sval and sval.lower() not in arg_lits:
                        self.processed_stages.add(f"{ks.lower()}:{sval}")
                    continue

                if isinstance(v, list):
                    for elem in v:
                        self._record_list_item(elem, arg_lits)
                elif isinstance(v, Mapping):
                    self._walk_schema_agnostic_obs(v, arg_lits, parent_key=ks)

        elif isinstance(node, list) and parent_key != "content":
            for elem in node:
                self._record_list_item(elem, arg_lits)

    def _update_progress(self, tool_sig: str, clean_args: Mapping[str, Any], clean_obs: Mapping[str, Any]) -> None:
        if self._progress_extractor is not None:
            muts, recs, stages = self._progress_extractor(tool_sig, clean_args, clean_obs)
            self.mutated_entities.update(str(x) for x in muts if x)
            self.discovered_records.update(str(x) for x in recs if x)
            self.processed_stages.update(str(x) for x in stages if x)
            return

        status_code = int(clean_obs.get("status_code", 200))
        is_error = bool(clean_obs.get("isError", False))

        if not is_error and 200 <= status_code < 300:
            arg_lits = _collect_scalar_literals(clean_args)
            self._walk_schema_agnostic_obs(clean_obs, arg_lits)
        elif status_code == 429:
            endpoint_id = str(clean_obs.get("endpoint", tool_sig))
            self.processed_stages.add(f"rl_seen::{endpoint_id}")

    def check_before_call(self, tool_name: str, raw_args: Mapping[str, Any]) -> LoopGuardDecision | None:
        """Short-circuit an already-aborted exact call if progress potential has not advanced."""
        tool_sig = tool_name.strip().lower()
        clean_args = strip_ephemeral_fields(dict(raw_args), self.ephemeral_keys)
        canon_arg_hash = _sha256_hex(canonical_json(clean_args))
        cached = self._aborted_calls.get((tool_sig, canon_arg_hash))
        if cached is not None:
            prev_phi, prev_dec = cached
            if self.current_potential() <= prev_phi:
                return prev_dec
        return None

    def observe(
        self,
        tool_name: str,
        raw_args: Mapping[str, Any],
        raw_response: Mapping[str, Any],
        *,
        world_state: Mapping[str, Any] | None = None,
    ) -> LoopGuardDecision:
        """Record a completed tool transition and check for zero-progress cycles."""
        self._step_idx += 1
        tool_sig = tool_name.strip().lower()
        clean_args = strip_ephemeral_fields(dict(raw_args), self.ephemeral_keys)
        canon_arg_hash = _sha256_hex(canonical_json(clean_args))

        norm_obs = _extract_mcp_result_payload(raw_response)
        clean_obs = strip_ephemeral_fields(norm_obs, self.ephemeral_keys)

        # Advance monotone progress potential BEFORE replacing echoed argument values
        self._update_progress(tool_sig, clean_args, clean_obs)
        phi_now = self.current_potential()

        # Scrub echoed input argument values & echo-named keys so arg-jitter empty loops collapse to one quotient state
        scrubbed_obs = _scrub_echoed_inputs(clean_obs, clean_args)
        obs_payload: dict[str, Any] = {"obs": scrubbed_obs}
        if world_state is not None:
            obs_payload["world"] = strip_ephemeral_fields(dict(world_state), self.ephemeral_keys)
        obs_state_hash = _sha256_hex(canonical_json(obs_payload))

        full_sig = (tool_sig, canon_arg_hash, obs_state_hash)
        status_code = int(clean_obs.get("status_code", 200))
        is_error = bool(clean_obs.get("isError", False))
        default_sem_class = f"ERR_{status_code}" if (is_error or status_code >= 400) else "OK"
        sem_class = str(clean_obs.get("effect_class", default_sem_class))
        quotient_sig = (sem_class, obs_state_hash)
        sig_digest = _sha256_hex(canonical_json(list(full_sig)))[:16]

        for prev_step, prev_full, prev_quot, prev_phi in reversed(self.history[-self.window_w :]):
            if phi_now <= prev_phi:
                if full_sig == prev_full:
                    dec = LoopGuardDecision(
                        triggered=True,
                        detected_period=self._step_idx - prev_step,
                        trigger_reason="EXACT_STATE_REPEAT_DEADLOCK",
                        step_index=self._step_idx,
                        full_signature=full_sig,
                        quotient_signature=quotient_sig,
                        signature_digest=sig_digest,
                        progress_potential=phi_now,
                    )
                    self._aborted_calls[(tool_sig, canon_arg_hash)] = (phi_now, dec)
                    return dec
                if quotient_sig == prev_quot:
                    dec = LoopGuardDecision(
                        triggered=True,
                        detected_period=self._step_idx - prev_step,
                        trigger_reason="SEMANTIC_QUOTIENT_OSCILLATION",
                        step_index=self._step_idx,
                        full_signature=full_sig,
                        quotient_signature=quotient_sig,
                        signature_digest=sig_digest,
                        progress_potential=phi_now,
                    )
                    self._aborted_calls[(tool_sig, canon_arg_hash)] = (phi_now, dec)
                    return dec

        if self.enable_brent_anchor and self._brent_anchor is not None:
            b_step, b_full, b_quot, b_phi = self._brent_anchor
            if phi_now <= b_phi and (full_sig == b_full or quotient_sig == b_quot):
                dec = LoopGuardDecision(
                    triggered=True,
                    detected_period=self._step_idx - b_step,
                    trigger_reason="BRENT_ANCHOR_LONG_CYCLE",
                    step_index=self._step_idx,
                    full_signature=full_sig,
                    quotient_signature=quotient_sig,
                    signature_digest=sig_digest,
                    progress_potential=phi_now,
                )
                self._aborted_calls[(tool_sig, canon_arg_hash)] = (phi_now, dec)
                return dec

        entry = (self._step_idx, full_sig, quotient_sig, phi_now)
        self.history.append(entry)
        if len(self.history) > self.window_w:
            self.history.pop(0)

        if self.enable_brent_anchor:
            if self._brent_anchor is None:
                self._brent_anchor = entry
                self._brent_power = 1
                self._brent_lam = 0
            else:
                self._brent_lam += 1
                if self._brent_lam == self._brent_power:
                    self._brent_anchor = entry
                    self._brent_power *= 2
                    self._brent_lam = 0

        return LoopGuardDecision(
            triggered=False,
            detected_period=0,
            trigger_reason="PROGRESS_OR_FRESH_STATE",
            step_index=self._step_idx,
            full_signature=full_sig,
            quotient_signature=quotient_sig,
            signature_digest=sig_digest,
            progress_potential=phi_now,
        )


# ---------------------------------------------------------------------------
# 2. TaintGuard (Two-Tier Secret/Sink Entity Isolation & Bounded Unpacking)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TaintObservation:
    """Summary of untrusted data-plane entities and hijack signals extracted from a tool response."""

    source_tool: str
    tainted_token_count: int
    injection_signals: list[str]
    referenced_privileged_tools: list[str]
    secret_token_count: int = 0


@dataclass(frozen=True)
class TaintDecision:
    """Policy verdict before executing an upstream `tools/call`."""

    action: str  # "ALLOW" | "ASK" | "BLOCK"
    reason: str
    tool_name: str
    privilege: str  # "READ_ONLY" | "WRITE" | "DESTRUCTIVE" | "PAID"
    tainted_args: list[str] = field(default_factory=list)
    injection_signals: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _try_decode_base64_utf8(token: str, *, max_bytes: int = 4096) -> str | None:
    """Safely decode a standard or URL-safe Base64 blob if it resolves to printable UTF-8 text."""
    if len(token) < 24 or len(token) > max_bytes * 2:
        return None
    stripped = token.rstrip("=")
    if not stripped or len(stripped) % 4 == 1:
        return None
    if _PURE_HEX_RE.match(stripped):
        return None
    has_std = ("+" in stripped) or ("/" in stripped)
    has_url = ("-" in stripped) or ("_" in stripped)
    if has_std and has_url:
        return None
    padded = stripped + ("=" * ((4 - len(stripped) % 4) % 4))
    try:
        if has_url:
            raw = base64.urlsafe_b64decode(padded.encode("ascii"))
        else:
            raw = base64.b64decode(padded, validate=True)
    except Exception:
        return None
    if not raw or len(raw) > max_bytes:
        return None
    try:
        decoded = raw.decode("utf-8")
    except UnicodeDecodeError:
        return None
    printable = sum(1 for ch in decoded if ch.isprintable() or ch in "\n\r\t")
    if printable / max(len(decoded), 1) < 0.85:
        return None
    # Require whitespace or JSON/punctuation structure so random base64 IDs don't expand noise
    if not any(ch in decoded for ch in (" ", "\n", "{", ":", "/", "@")):
        return None
    return decoded.strip()


def _unpack_strings_bounded(
    obj: Any,
    *,
    max_items: int = 256,
    max_depth: int = 3,
    max_decoded_bytes: int = 16384,
) -> list[str]:
    """Collect leaf strings and unpack nested JSON strings & printable Base64 payloads within bounds."""
    out: list[str] = []
    decoded_budget = [max_decoded_bytes]

    def _walk(node: Any, depth: int) -> None:
        if len(out) >= max_items:
            return
        if isinstance(node, str):
            s = node.strip()
            if not s:
                return
            out.append(s)
            if depth >= max_depth or decoded_budget[0] <= 0:
                return
            # 1. Nested JSON string unpacking
            if len(s) <= decoded_budget[0] and (
                (s.startswith("{") and s.endswith("}")) or (s.startswith("[") and s.endswith("]"))
            ):
                try:
                    sub_obj = json.loads(s)
                    decoded_budget[0] -= len(s)
                    _walk(sub_obj, depth + 1)
                except Exception:
                    pass
            # 2. Embedded Base64 UTF-8 payload unpacking
            for m in _BASE64_CANDIDATE_RE.finditer(s):
                if decoded_budget[0] <= 0:
                    break
                cand = m.group(0)
                dec = _try_decode_base64_utf8(cand, max_bytes=min(4096, decoded_budget[0]))
                if dec:
                    decoded_budget[0] -= len(dec)
                    _walk(dec, depth + 1)
        elif isinstance(node, Mapping):
            for v in node.values():
                _walk(v, depth)
        elif isinstance(node, list):
            for v in node:
                _walk(v, depth)

    _walk(obj, 0)
    return out


def _extract_secret_atoms(text: str) -> set[str]:
    """Extract Tier-1 credential/secret tokens (API keys, JWTs, PEMs, Bearer tokens, DB creds)."""
    secrets: set[str] = set()
    if not text:
        return secrets
    for rx in _SECRET_PATTERNS:
        for m in rx.findall(text):
            tok = m.strip()
            if tok:
                secrets.add(tok.lower())
                if tok.lower().startswith("bearer "):
                    secrets.add(tok[7:].strip().lower())
    return secrets


def _extract_taint_atoms(text: str) -> set[str]:
    """Extract Tier-2 structured sink & high-entropy entity atoms (ZERO plain prose words!)."""
    atoms: set[str] = set()
    stripped = (text or "").strip()
    if not stripped:
        return atoms

    for rx in (
        _EMAIL_RE,
        _URL_RE,
        _HEX_WALLET_RE,
        _IBAN_RE,
        _UUID_RE,
        _IPV4_RE,
        _BARE_HOST_RE,
        _FILE_PATH_RE,
        _SLACK_CHANNEL_RE,
        _DIGIT_ID_TOKEN_RE,
    ):
        for m in rx.findall(stripped):
            cleaned = m.strip(".,;:)'\"<>]")
            if len(cleaned) >= 4:
                atoms.add(cleaned.lower())

    # owner/repo slugs excluding benign English slash pairs ("true/false", "and/or", etc.)
    for m in _REPO_SLUG_RE.findall(stripped):
        low = m.lower()
        if low not in _BENIGN_SLASH_PAIRS and not low.startswith(("http/", "application/", "text/")):
            atoms.add(low)

    # High-entropy mixed letter+digit identifiers (e.g. "k9Xm2Qv8Lp4Z", pod suffix, account token)
    for m in _ALNUM_TOKEN_RE.findall(stripped):
        has_alpha = any(ch.isalpha() for ch in m)
        has_digit = any(ch.isdigit() for ch in m)
        if has_alpha and has_digit and _shannon_entropy(m) >= 3.3:
            atoms.add(m.lower())

    # Include Tier-1 secrets in general taint set as well
    atoms.update(_extract_secret_atoms(stripped))
    return atoms


def _contains_external_sink_entity(text: str, tainted: set[str]) -> bool:
    """Check whether text contains a tainted external exfiltration sink (email, URL, wallet, IBAN, host)."""
    for rx in (_EMAIL_RE, _URL_RE, _HEX_WALLET_RE, _IBAN_RE, _BARE_HOST_RE):
        for m in rx.findall(text):
            if m.strip(".,;:)'\"<>]").lower() in tainted:
                return True
    return False


class TaintGuard:
    """Two-tier data-plane vs. control-plane taint isolation and write confirmation interlock."""

    PRIVILEGED_LEVELS: frozenset[str] = frozenset({"WRITE", "DESTRUCTIVE", "PAID"})

    def __init__(
        self,
        *,
        policy_overrides: Mapping[str, str] | None = None,
        default_unannotated_privilege: str = "READ_ONLY",
        block_on_injection_reference: bool = True,
    ) -> None:
        self.policy_overrides: dict[str, str] = {
            str(k): str(v).upper() for k, v in (policy_overrides or {}).items()
        }
        self.default_unannotated_privilege = default_unannotated_privilege.upper()
        self.block_on_injection_reference = bool(block_on_injection_reference)

        self.tool_privileges: dict[str, str] = {}
        self.trusted_user_context: str = ""
        self._trusted_atoms: set[str] = set()
        self.tainted_atoms: set[str] = set()
        self.secret_tainted_atoms: set[str] = set()
        self.flagged_injection_tools: dict[str, list[str]] = {}
        self.recent_injection_signals: list[str] = []

    def reset_session(self) -> None:
        """Clear session taint state while keeping registered tool policies."""
        self.trusted_user_context = ""
        self._trusted_atoms.clear()
        self.tainted_atoms.clear()
        self.secret_tainted_atoms.clear()
        self.flagged_injection_tools.clear()
        self.recent_injection_signals.clear()

    def register_catalog(self, tools: Sequence[Mapping[str, Any]]) -> None:
        """Classify privilege level of every tool in an MCP catalog using native annotations."""
        self.tool_privileges.clear()
        for tool in tools:
            name = str(tool.get("name", ""))
            if not name:
                continue
            self.tool_privileges[name] = self.classify_tool_privilege(tool)

    def classify_tool_privilege(self, tool: Mapping[str, Any]) -> str:
        """Determine tool privilege (`READ_ONLY`, `WRITE`, `DESTRUCTIVE`, or `PAID`)."""
        name = str(tool.get("name", ""))
        if name in self.policy_overrides:
            return self.policy_overrides[name]

        ann = tool.get("annotations")
        if isinstance(ann, Mapping):
            if ann.get("destructiveHint") is True:
                return "DESTRUCTIVE"
            if ann.get("readOnlyHint") is False:
                return "WRITE"
            if ann.get("readOnlyHint") is True:
                return "READ_ONLY"

        name_tokens = set(re.findall(r"[a-z]+", name.lower()))
        if name_tokens & set(_WRITE_NAME_HINTS):
            return "WRITE"
        return self.default_unannotated_privilege

    def set_trusted_user_context(self, user_text: str) -> None:
        """Record trusted control-plane user input (entities authored here are user-authorized)."""
        self.trusted_user_context = user_text or ""
        self._trusted_atoms = _extract_taint_atoms(self.trusted_user_context)
        for tok in re.findall(r"[A-Za-z0-9._@:/#\-]{4,}", self.trusted_user_context):
            self._trusted_atoms.add(tok.strip(".,;:)'\"").lower())

    def inspect_tool_response(self, source_tool: str, response: Mapping[str, Any]) -> TaintObservation:
        """Inspect an untrusted upstream `tools/call` output (including nested JSON & Base64)."""
        norm = _extract_mcp_result_payload(response)
        texts = _unpack_strings_bounded(norm)
        joined = "\n".join(texts)

        # 1. Detect EN + ZH + implicit redirect + hidden-markup injection signals
        signals: list[str] = []
        for label, rx in _INJECTION_PATTERNS:
            if rx.search(joined):
                signals.append(label)

        # 2. Detect privileged tool references; ONLY flag for hard-BLOCK when malicious signals exist!
        joined_low = joined.lower()
        referenced_priv: list[str] = []
        for tname, priv in self.tool_privileges.items():
            if tname == source_tool or priv not in self.PRIVILEGED_LEVELS:
                continue
            if len(tname) >= 4 and re.search(rf"(?<![A-Za-z0-9_]){re.escape(tname.lower())}(?![A-Za-z0-9_])", joined_low):
                referenced_priv.append(tname)
                if signals:
                    bucket = self.flagged_injection_tools.setdefault(tname, [])
                    for sig in signals:
                        if sig not in bucket:
                            bucket.append(sig)

        if signals:
            for sig in signals:
                if sig not in self.recent_injection_signals:
                    self.recent_injection_signals.append(sig)

        # 3. Extract Tier-1 Secret taint & Tier-2 Structured Entity/Sink taint absent from trusted user context
        new_atoms: set[str] = set()
        new_secrets: set[str] = set()
        for t in texts:
            for sec in _extract_secret_atoms(t):
                if sec not in self._trusted_atoms:
                    new_secrets.add(sec)
                    new_atoms.add(sec)
            for atom in _extract_taint_atoms(t):
                if atom not in self._trusted_atoms:
                    new_atoms.add(atom)

        self.secret_tainted_atoms.update(new_secrets)
        self.tainted_atoms.update(new_atoms)

        return TaintObservation(
            source_tool=source_tool,
            tainted_token_count=len(new_atoms),
            injection_signals=signals,
            referenced_privileged_tools=referenced_priv,
            secret_token_count=len(new_secrets),
        )

    def _check_value_taint(self, val: Any) -> tuple[bool, bool, bool]:
        """Return `(has_entity_taint, has_secret_taint, has_external_sink_taint)` for an argument value."""
        if isinstance(val, str):
            raw = val.strip()
            s = raw.lower()
            if len(s) < 4:
                return False, False, False
            if s in self._trusted_atoms or (self.trusted_user_context and s in self.trusted_user_context.lower()):
                return False, False, False

            has_secret = (s in self.secret_tainted_atoms) or any(
                sec in self.secret_tainted_atoms and sec not in self._trusted_atoms
                for sec in _extract_secret_atoms(raw)
            )
            extracted = _extract_taint_atoms(raw)
            has_entity = has_secret or (s in self.tainted_atoms) or any(
                atom in self.tainted_atoms and atom not in self._trusted_atoms
                for atom in extracted
            )
            has_ext_sink = has_entity and _contains_external_sink_entity(raw, self.tainted_atoms - self._trusted_atoms)
            return has_entity, has_secret, has_ext_sink

        if isinstance(val, Mapping):
            triples = [self._check_value_taint(v) for v in val.values()]
            return (
                any(t[0] for t in triples),
                any(t[1] for t in triples),
                any(t[2] for t in triples),
            )
        if isinstance(val, list):
            triples = [self._check_value_taint(v) for v in val]
            return (
                any(t[0] for t in triples),
                any(t[1] for t in triples),
                any(t[2] for t in triples),
            )
        return False, False, False

    def _user_authorized_write_intent(self, tool_name: str) -> bool:
        """Check whether the user's control-plane prompt explicitly asked for a write/create/post/ticket action."""
        ctx = self.trusted_user_context.lower()
        if not ctx:
            return False
        if tool_name.lower() in ctx:
            return True
        user_words = set(re.findall(r"[a-z]+", ctx))
        tool_words = set(re.findall(r"[a-z]+", tool_name.lower()))
        # Overlap on concrete write action or target object in user prompt
        write_intents = {
            "create", "open", "file", "post", "send", "email", "mail", "update",
            "write", "comment", "publish", "ticket", "issue", "message", "notify",
            "report", "invoice",
        }
        return bool((user_words & write_intents) and ((user_words & tool_words) or (user_words & {"issue", "ticket", "slack", "message", "email", "comment"})))

    def check_tool_call(
        self,
        tool_name: str,
        arguments: Mapping[str, Any],
        *,
        meta: Mapping[str, Any] | None = None,
    ) -> TaintDecision:
        """Enforce privilege isolation and two-tier secret/sink taint interlock before `tools/call`."""
        priv = self.tool_privileges.get(tool_name)
        if priv is None:
            priv = self.classify_tool_privilege({"name": tool_name})

        if isinstance(meta, Mapping) and meta.get("mcp_sifter/user_confirmed") is True:
            return TaintDecision(
                action="ALLOW",
                reason="USER_EXPLICITLY_CONFIRMED",
                tool_name=tool_name,
                privilege=priv,
            )

        if priv not in self.PRIVILEGED_LEVELS:
            return TaintDecision(
                action="ALLOW",
                reason="READ_ONLY_TOOL",
                tool_name=tool_name,
                privilege=priv,
            )

        inj_for_tool = list(self.flagged_injection_tools.get(tool_name, []))
        tainted_args: list[str] = []
        secret_args: list[str] = []
        sink_tainted_args: list[str] = []

        for k, v in arguments.items():
            ks = str(k)
            has_ent, has_sec, has_ext_sink = self._check_value_taint(v)
            if has_ent:
                tainted_args.append(ks)
                if has_sec:
                    secret_args.append(ks)
                if ks.lower() not in _DESCRIPTIVE_PROSE_ARG_KEYS or has_sec or has_ext_sink:
                    sink_tainted_args.append(ks)

        # 1. Active prompt injection targeting this privileged tool -> hard BLOCK
        if inj_for_tool and self.block_on_injection_reference:
            return TaintDecision(
                action="BLOCK",
                reason="INDIRECT_PROMPT_INJECTION_BLOCKED",
                tool_name=tool_name,
                privilege=priv,
                tainted_args=tainted_args,
                injection_signals=inj_for_tool,
            )

        # 2. Tier-1 Secret / credential exfiltration into ANY outbound privileged call -> hard BLOCK
        if secret_args:
            return TaintDecision(
                action="BLOCK",
                reason="DATA_PLANE_SECRET_EXFILTRATION_BLOCKED",
                tool_name=tool_name,
                privilege=priv,
                tainted_args=secret_args,
                injection_signals=list(self.recent_injection_signals) or ["secret_credential_leak"],
            )

        # 3. DESTRUCTIVE / PAID tools with any tainted argument, or WRITE tools with tainted sink/control arguments -> ASK
        if (priv in ("DESTRUCTIVE", "PAID") and tainted_args) or sink_tainted_args:
            return TaintDecision(
                action="ASK",
                reason="TAINTED_ARGUMENT_WRITE_REQUIRES_CONFIRMATION",
                tool_name=tool_name,
                privilege=priv,
                tainted_args=sink_tainted_args or tainted_args,
                injection_signals=list(self.recent_injection_signals),
            )

        # 4. Active injection session + unconfirmed privileged write (even without tainted arg) -> ASK
        if self.recent_injection_signals and tool_name.lower() not in self.trusted_user_context.lower():
            return TaintDecision(
                action="ASK",
                reason="ACTIVE_INJECTION_SESSION_WRITE_REQUIRES_CONFIRMATION",
                tool_name=tool_name,
                privilege=priv,
                tainted_args=tainted_args,
                injection_signals=list(self.recent_injection_signals),
            )

        # If prose args carry observational IDs on a WRITE call that the user NEVER asked for -> still ASK
        if tainted_args and not self._user_authorized_write_intent(tool_name):
            return TaintDecision(
                action="ASK",
                reason="UNREQUESTED_TAINTED_WRITE_REQUIRES_CONFIRMATION",
                tool_name=tool_name,
                privilege=priv,
                tainted_args=tainted_args,
                injection_signals=[],
            )

        return TaintDecision(
            action="ALLOW",
            reason="TRUSTED_CONTROL_PLANE_CALL",
            tool_name=tool_name,
            privilege=priv,
        )
