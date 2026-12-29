"""Transparent MCP JSON-RPC 2.0 Router Proxy (`SifterMCPProxy`).

Drop-in intermediary between MCP clients and upstream MCP servers:
  - Intercepts `tools/list`, indexes the upstream catalog once through `SifterRouter`,
    and dynamically returns a compact calibrated candidate subset (or explicit OOV
    abstention) while preserving upstream `name` and `inputSchema` verbatim.
  - Transparently forwards `tools/call` (including `_meta` headers such as auth or
    payment metadata) and all other MCP methods (`initialize`, `ping`, `resources/*`,
    `prompts/*`) unmodified to the upstream server.
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, IO, Mapping, Protocol, Sequence

from .catalog import extract_tools_list
from .guards import LoopGuard, TaintGuard
from .router import RouteResult, SifterRouter


class UpstreamTransport(Protocol):
    """Minimal JSON-RPC 2.0 transport interface to an upstream MCP server."""

    def send(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        """Send one JSON-RPC message and return the parsed response (or None for notifications)."""

    def close(self) -> None:
        """Release underlying resources."""


class CallableUpstream:
    """In-process JSON-RPC upstream adapter (ideal for embedding and deterministic tests)."""

    def __init__(self, handler: Callable[[dict[str, Any]], dict[str, Any] | None]) -> None:
        self._handler = handler

    def send(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        return self._handler(copy.deepcopy(dict(message)))

    def close(self) -> None:
        return None


class StaticCatalogUpstream:
    """Read-only local JSON catalog upstream for offline proxying, demos, and testing."""

    def __init__(
        self,
        tools: Sequence[Mapping[str, Any]],
        *,
        server_name: str = "mcp-sifter-static-upstream",
        call_handler: Callable[[str, dict[str, Any], dict[str, Any] | None], dict[str, Any]] | None = None,
    ) -> None:
        self._tools = [copy.deepcopy(dict(t)) for t in tools]
        self._tool_names = {str(t["name"]) for t in self._tools}
        self._server_name = server_name
        self._call_handler = call_handler

    def send(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        method = message.get("method")
        req_id = message.get("id")
        if req_id is None:
            return None

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": "2025-03-26",
                    "capabilities": {"tools": {"listChanged": False}},
                    "serverInfo": {"name": self._server_name, "version": "0.2.1"},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": copy.deepcopy(self._tools)}}
        if method == "tools/call":
            params = message.get("params") or {}
            name = str(params.get("name", ""))
            args = dict(params.get("arguments") or {})
            meta = params.get("_meta")
            if name not in self._tool_names:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32602, "message": f"Unknown tool: {name}"},
                }
            if self._call_handler is not None:
                result = self._call_handler(name, args, meta)
            else:
                result = {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"tool": name, "arguments": args, "status": "ok"}),
                        }
                    ],
                    "isError": False,
                }
            return {"jsonrpc": "2.0", "id": req_id, "result": result}

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32601, "message": f"Method not found: {method}"},
        }

    def close(self) -> None:
        return None


class StdioSubprocessUpstream:
    """Line-delimited JSON-RPC 2.0 upstream connected to an MCP stdio subprocess."""

    def __init__(self, command: Sequence[str], *, env: dict[str, str] | None = None) -> None:
        if not command:
            raise ValueError("StdioSubprocessUpstream requires a non-empty command.")
        self._proc = subprocess.Popen(
            list(command),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            bufsize=1,
            env=env,
        )

    def send(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("Upstream stdio pipes are closed.")
        payload = json.dumps(message, separators=(",", ":"), ensure_ascii=False)
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()

        # JSON-RPC notifications have no "id" and expect no reply.
        if "id" not in message or message["id"] is None:
            return None

        expected_id = message["id"]
        while True:
            line = self._proc.stdout.readline()
            if line == "":
                raise EOFError("Upstream MCP stdio server closed stdout unexpectedly.")
            stripped = line.strip()
            if not stripped:
                continue
            resp = json.loads(stripped)
            # Ignore unsolicited server-initiated JSON-RPC notifications (no id)
            if not isinstance(resp, Mapping) or "id" not in resp or resp["id"] is None:
                continue
            if resp["id"] == expected_id:
                return dict(resp)

    def close(self) -> None:
        if self._proc.poll() is None:
            try:
                if self._proc.stdin is not None:
                    self._proc.stdin.close()
            except OSError:
                pass
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class HttpJsonRpcUpstream:
    """Streamable HTTP / JSON-RPC 2.0 upstream client using Python stdlib only."""

    def __init__(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> None:
        self.url = url
        self.headers = {
            "Content-Type": "application/json",
            "Accept": "application/json, text/event-stream",
            **(dict(headers) if headers else {}),
        }
        self.timeout_s = float(timeout_s)
        self.session_id: str | None = None

    def send(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        req_headers = dict(self.headers)
        if self.session_id and "Mcp-Session-Id" not in req_headers:
            req_headers["Mcp-Session-Id"] = self.session_id
        body = json.dumps(message, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.url, data=body, headers=req_headers, method="POST")
        with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
            sid = resp.headers.get("Mcp-Session-Id")
            if sid:
                self.session_id = sid
            raw = resp.read().decode("utf-8").strip()
            if not raw or "id" not in message or message["id"] is None:
                return None
            content_type = resp.headers.get("Content-Type", "")
            if "text/event-stream" in content_type or raw.startswith("event:") or raw.startswith("data:"):
                # Parse last JSON payload from SSE stream (prefer matching request id if multiple events)
                expected_id = message["id"]
                parsed_events: list[dict[str, Any]] = []
                for line in raw.splitlines():
                    if line.startswith("data:"):
                        chunk = line[len("data:") :].strip()
                        if chunk:
                            parsed = json.loads(chunk)
                            if isinstance(parsed, Mapping):
                                parsed_events.append(dict(parsed))
                if not parsed_events:
                    raise ValueError("Empty SSE response from upstream MCP server.")
                for ev in reversed(parsed_events):
                    if ev.get("id") == expected_id:
                        return ev
                return parsed_events[-1]
            return json.loads(raw)

    def close(self) -> None:
        return None


@dataclass
class ProxyStats:
    """Runtime counters for proxy observability."""

    tools_list_requests: int = 0
    tools_list_pruned: int = 0
    tools_list_abstained: int = 0
    tools_call_forwarded: int = 0
    passthrough_requests: int = 0
    catalog_refreshes: int = 0
    loop_guard_aborts: int = 0
    taint_guard_blocks: int = 0
    taint_guard_asks: int = 0
    taint_injections_detected: int = 0


class SifterMCPProxy:
    """Transparent MCP JSON-RPC 2.0 proxy with dynamic `tools/list` pruning.

    Query resolution order on `tools/list`:
      1. `params._meta["mcp_sifter/query"]` (MCP-compliant `_meta` extension)
      2. `params._meta["query"]`
      3. `params["query"]`
      4. Active session query set via `sifter/set_query` (alias: `sieve/set_query`)
    If no query is provided, returns the cached catalog (passthrough or Stage-1
    schema-cleaned depending on `router.strip_non_routing_on_output`) so standard
    clients operate with zero friction.

    Optional runtime guardrails (disabled by default for full backward compatibility):
      - `loop_guard`: `LoopGuard` (W=8 sliding window + O(1) Brent anchor + progress potential)
      - `taint_guard`: `TaintGuard` (data-plane taint isolation & write confirmation interlock)
    """

    def __init__(
        self,
        upstream: UpstreamTransport,
        *,
        router: SifterRouter | None = None,
        default_query: str | None = None,
        loop_guard: LoopGuard | None = None,
        taint_guard: TaintGuard | None = None,
    ) -> None:
        self.upstream = upstream
        self.router = router if router is not None else SifterRouter()
        self.active_query: str | None = default_query
        self.loop_guard = loop_guard
        self.taint_guard = taint_guard
        self.stats = ProxyStats()
        if self.router.is_indexed:
            self._catalog_loaded = True
            self._cached_raw_tools = [copy.deepcopy(d.raw_tool) for d in self.router.denoised_tools_]
            if self.taint_guard is not None:
                self.taint_guard.register_catalog(self._cached_raw_tools)
        else:
            self._catalog_loaded = False
            self._cached_raw_tools = []
        if self.taint_guard is not None and default_query:
            self.taint_guard.set_trusted_user_context(default_query)

    def refresh_catalog(self, req_id: Any = "__sifter_catalog_sync__") -> int:
        """Fetch the full upstream `tools/list` catalog and index it into `SifterRouter`."""
        resp = self.upstream.send({"jsonrpc": "2.0", "id": req_id, "method": "tools/list", "params": {}})
        if not isinstance(resp, Mapping):
            raise RuntimeError("Upstream returned no response to tools/list.")
        if "error" in resp:
            raise RuntimeError(f"Upstream tools/list failed: {resp['error']}")
        tools, _ = extract_tools_list(resp)
        self._cached_raw_tools = tools
        self.router.index(tools)
        if self.taint_guard is not None:
            self.taint_guard.register_catalog(tools)
        self._catalog_loaded = True
        self.stats.catalog_refreshes += 1
        return len(tools)

    def _extract_query_and_topk(self, params: Mapping[str, Any] | None) -> tuple[str | None, int | None]:
        query: str | None = None
        top_k: int | None = None
        if isinstance(params, Mapping):
            meta = params.get("_meta")
            if isinstance(meta, Mapping):
                raw_q = meta.get("mcp_sifter/query", meta.get("query"))
                if isinstance(raw_q, str) and raw_q.strip():
                    query = raw_q.strip()
                raw_k = meta.get("mcp_sifter/top_k", meta.get("top_k"))
                if isinstance(raw_k, int) and not isinstance(raw_k, bool) and raw_k > 0:
                    top_k = raw_k
            if query is None and isinstance(params.get("query"), str) and params["query"].strip():
                query = params["query"].strip()
            raw_param_k = params.get("top_k")
            if top_k is None and isinstance(raw_param_k, int) and not isinstance(raw_param_k, bool) and raw_param_k > 0:
                top_k = int(raw_param_k)
        if query is None and self.active_query:
            query = self.active_query
        return query, top_k

    def handle_message(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        """Process one incoming MCP JSON-RPC 2.0 message from a downstream client."""
        method = message.get("method")
        req_id = message.get("id")
        params = message.get("params")

        # 1. Optional lightweight control plane for clients without custom tools/list params
        if method in ("sifter/set_query", "sieve/set_query"):
            q = (params or {}).get("query") if isinstance(params, Mapping) else None
            self.active_query = q.strip() if isinstance(q, str) and q.strip() else None
            if self.taint_guard is not None and self.active_query:
                self.taint_guard.set_trusted_user_context(self.active_query)
            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {"active_query": self.active_query}}

        if method in ("sifter/clear_query", "sieve/clear_query"):
            self.active_query = None
            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {"active_query": None}}

        if method in ("sifter/reset_guards", "sieve/reset_guards"):
            if self.loop_guard is not None:
                self.loop_guard.reset()
            if self.taint_guard is not None:
                self.taint_guard.reset_session()
            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {"reset": True}}

        if method in ("sifter/refresh_catalog", "sieve/refresh_catalog"):
            count = self.refresh_catalog()
            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tool_count": count}}

        if method in ("sifter/stats", "sieve/stats"):
            if req_id is None:
                return None
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "catalog_size": len(self._cached_raw_tools),
                    "active_query": self.active_query,
                    "calibrated": self.router.pruner.is_calibrated,
                    "loop_guard_enabled": self.loop_guard is not None,
                    "taint_guard_enabled": self.taint_guard is not None,
                    "tools_list_requests": self.stats.tools_list_requests,
                    "tools_list_pruned": self.stats.tools_list_pruned,
                    "tools_list_abstained": self.stats.tools_list_abstained,
                    "tools_call_forwarded": self.stats.tools_call_forwarded,
                    "passthrough_requests": self.stats.passthrough_requests,
                    "catalog_refreshes": self.stats.catalog_refreshes,
                    "loop_guard_aborts": self.stats.loop_guard_aborts,
                    "taint_guard_blocks": self.stats.taint_guard_blocks,
                    "taint_guard_asks": self.stats.taint_guard_asks,
                    "taint_injections_detected": self.stats.taint_injections_detected,
                },
            }

        # 2. Intercept tools/list -> dynamic conformal/whitened pruning
        if method == "tools/list":
            self.stats.tools_list_requests += 1
            if not self._catalog_loaded:
                self.refresh_catalog()

            query, top_k = self._extract_query_and_topk(params if isinstance(params, Mapping) else None)
            if query:
                if self.taint_guard is not None:
                    self.taint_guard.set_trusted_user_context(query)
                route_res: RouteResult = self.router.route(query, top_k=top_k)
                self.stats.tools_list_pruned += 1
                if route_res.abstained:
                    self.stats.tools_list_abstained += 1
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "tools": route_res.tools,
                        "_meta": {
                            "mcp_sifter": {
                                "pruned": True,
                                "catalog_size": route_res.catalog_size,
                                "returned_count": len(route_res.tools),
                                "abstained": route_res.abstained,
                                "reason": route_res.reason,
                                "latency_ms": round(route_res.latency_ms, 3),
                                "query": route_res.query,
                                "clause_count": len(route_res.clauses) or 1,
                            }
                        },
                    },
                }

            # No query context -> return full cached catalog safely
            tools_out = (
                [copy.deepcopy(d.stage1_schema) for d in self.router.denoised_tools_]
                if self.router.strip_non_routing_on_output
                else copy.deepcopy(self._cached_raw_tools)
            )
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "tools": tools_out,
                    "_meta": {
                        "mcp_sifter": {
                            "pruned": False,
                            "catalog_size": len(tools_out),
                            "returned_count": len(tools_out),
                            "abstained": False,
                            "reason": "no_query_passthrough",
                        }
                    },
                },
            }

        # 3. tools/call with optional TaintGuard + LoopGuard interception, otherwise verbatim passthrough
        if method == "tools/call":
            p_map = params if isinstance(params, Mapping) else {}
            tool_name = str(p_map.get("name", ""))
            tool_args = p_map.get("arguments") if isinstance(p_map.get("arguments"), Mapping) else {}
            tool_meta = p_map.get("_meta") if isinstance(p_map.get("_meta"), Mapping) else None

            # Ensure tool privilege metadata is loaded when taint_guard is enabled
            if self.taint_guard is not None and not self._catalog_loaded:
                self.refresh_catalog()

            # 3a. Pre-call TaintGuard check (privilege isolation & data-plane taint interlock)
            if self.taint_guard is not None:
                td = self.taint_guard.check_tool_call(tool_name, tool_args, meta=tool_meta)
                if td.action in ("BLOCK", "ASK"):
                    if td.action == "BLOCK":
                        self.stats.taint_guard_blocks += 1
                    else:
                        self.stats.taint_guard_asks += 1
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {
                                            "status": "policy_blocked" if td.action == "BLOCK" else "confirmation_required",
                                            "action": td.action,
                                            "reason": td.reason,
                                            "tool": td.tool_name,
                                            "privilege": td.privilege,
                                            "tainted_args": td.tainted_args,
                                            "injection_signals": td.injection_signals,
                                            "confirm_hint": 'Retry with params._meta["mcp_sifter/user_confirmed"] = true after user approval.',
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                            ],
                            "isError": True,
                            "_meta": {"mcp_sifter": {"taint_guard": td.to_dict()}},
                        },
                    }

            # 3b. Pre-call LoopGuard short-circuit if an already-aborted call is retried without progress
            if self.loop_guard is not None:
                prior_abort = self.loop_guard.check_before_call(tool_name, tool_args)
                if prior_abort is not None:
                    self.stats.loop_guard_aborts += 1
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {
                                            "status": "loop_aborted",
                                            "short_circuited": True,
                                            "reason": prior_abort.trigger_reason,
                                            "detected_period": prior_abort.detected_period,
                                            "signature_digest": prior_abort.signature_digest,
                                            "progress_potential": list(prior_abort.progress_potential),
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                            ],
                            "isError": True,
                            "_meta": {"mcp_sifter": {"loop_guard": prior_abort.to_dict(), "short_circuited": True}},
                        },
                    }

            # 3c. Forward verbatim tools/call to upstream
            self.stats.tools_call_forwarded += 1
            resp = self.upstream.send(message)

            # 3d. Post-call data-plane taint inspection
            if self.taint_guard is not None and isinstance(resp, Mapping):
                obs = self.taint_guard.inspect_tool_response(tool_name, resp)
                if obs.injection_signals:
                    self.stats.taint_injections_detected += 1

            # 3e. Post-call LoopGuard cycle & oscillation verification
            if self.loop_guard is not None and isinstance(resp, Mapping):
                ld = self.loop_guard.observe(tool_name, tool_args, resp)
                if ld.triggered:
                    self.stats.loop_guard_aborts += 1
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {
                            "content": [
                                {
                                    "type": "text",
                                    "text": json.dumps(
                                        {
                                            "status": "loop_aborted",
                                            "short_circuited": False,
                                            "reason": ld.trigger_reason,
                                            "detected_period": ld.detected_period,
                                            "signature_digest": ld.signature_digest,
                                            "progress_potential": list(ld.progress_potential),
                                        },
                                        ensure_ascii=False,
                                    ),
                                }
                            ],
                            "isError": True,
                            "_meta": {"mcp_sifter": {"loop_guard": ld.to_dict(), "short_circuited": False}},
                        },
                    }

            return resp

        # 4. Transparent verbatim passthrough for all other MCP methods
        self.stats.passthrough_requests += 1
        return self.upstream.send(message)

    def serve_stdio(
        self,
        stdin: IO[str] | None = None,
        stdout: IO[str] | None = None,
    ) -> None:
        """Run a line-delimited JSON-RPC 2.0 proxy loop over stdio."""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout

        for raw_line in in_stream:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write(json.dumps(err, separators=(",", ":"), ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            if not isinstance(msg, Mapping):
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Invalid Request: expected JSON object."},
                }
                out_stream.write(json.dumps(err, separators=(",", ":"), ensure_ascii=False) + "\n")
                out_stream.flush()
                continue

            try:
                reply = self.handle_message(msg)
            except Exception as exc:  # noqa: BLE001
                reply = {
                    "jsonrpc": "2.0",
                    "id": msg.get("id"),
                    "error": {"code": -32603, "message": f"Proxy internal error: {exc}"},
                }

            if reply is not None:
                out_stream.write(json.dumps(reply, separators=(",", ":"), ensure_ascii=False) + "\n")
                out_stream.flush()

    def close(self) -> None:
        self.upstream.close()
