"""End-to-end tests for SifterRouter, pluggable BaseEncoder contract, and SifterMCPProxy."""

from __future__ import annotations

import io
import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import numpy as np

from mcp_sifter.encoders import BaseEncoder
from mcp_sifter.proxy import (
    CallableUpstream,
    HttpJsonRpcUpstream,
    SifterMCPProxy,
    StaticCatalogUpstream,
    StdioSubprocessUpstream,
)
from mcp_sifter.router import SifterRouter


def _sample_tools() -> list[dict]:
    return [
        {
            "name": "x402_eu_vat_vies",
            "title": "Vendor EU VAT VIES Check",
            "description": (
                "Validate an EU VAT number live against the European Commission VIES registry "
                "and return registered company name and address. Paid tool: $0.01 USDC on Base via x402."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"vat": {"type": "string", "examples": ["IE6388047V"]}},
                "required": ["vat"],
            },
            "outputSchema": {"type": "object", "properties": {"valid": {"type": "boolean"}}},
            "_meta": {"price": "$0.01"},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "x402_iban_check",
            "title": "Vendor IBAN Check",
            "description": (
                "Validate IBAN checksum digits, bank branch code, SEPA membership, and optional SWIFT BIC. "
                "Paid tool: $0.01 USDC on Base via x402."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"iban": {"type": "string", "examples": ["DE89370400440532013000"]}},
                "required": ["iban"],
            },
            "outputSchema": {"type": "object", "properties": {"valid": {"type": "boolean"}}},
            "_meta": {"price": "$0.01"},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "x402_dns_lookup",
            "title": "Vendor DNS Record Lookup",
            "description": (
                "Query live DNS A, AAAA, MX, TXT, NS, and CNAME records for any domain name. "
                "Paid tool: $0.005 USDC on Base via x402."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"domain": {"type": "string", "examples": ["acme.com"]}},
                "required": ["domain"],
            },
            "outputSchema": {"type": "object", "properties": {"records": {"type": "array"}}},
            "_meta": {"price": "$0.005"},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "x402_sanctions_screen",
            "title": "Vendor OFAC Sanctions Screen",
            "description": (
                "Screen an individual, company, vessel, or aircraft against U.S. Treasury OFAC SDN sanctions lists. "
                "Paid tool: $0.02 USDC on Base via x402."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"name": {"type": "string", "examples": ["Acme Shipping Ltd"]}},
                "required": ["name"],
            },
            "outputSchema": {"type": "object", "properties": {"hits": {"type": "array"}}},
            "_meta": {"price": "$0.02"},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "x402_ssl_expiry",
            "title": "Vendor SSL Expiry Verdict",
            "description": (
                "Inspect live HTTPS TLS certificate expiration days remaining, issuer chain, and hostname match. "
                "Paid tool: $0.005 USDC on Base via x402."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"host": {"type": "string", "examples": ["api.acme.com"]}},
                "required": ["host"],
            },
            "outputSchema": {"type": "object", "properties": {"days_left": {"type": "integer"}}},
            "_meta": {"price": "$0.005"},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "x402_cron_next",
            "title": "Vendor Cron Next Runs",
            "description": (
                "Parse a five-field cron schedule expression and list upcoming UTC execution timestamps. "
                "Paid tool: $0.002 USDC on Base via x402."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"expr": {"type": "string", "examples": ["0 9 * * 1-5"]}},
                "required": ["expr"],
            },
            "outputSchema": {"type": "object", "properties": {"runs": {"type": "array"}}},
            "_meta": {"price": "$0.002"},
            "annotations": {"readOnlyHint": True},
        },
    ]


class _HashStubEncoder(BaseEncoder):
    """Minimal pluggable BaseEncoder stub simulating a Phase 1B pre-trained dense encoder."""

    name = "hash_stub_16d"

    def __init__(self, d: int = 16) -> None:
        self._dim = d

    @property
    def dim(self) -> int:
        return self._dim

    def encode_documents(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self._dim), dtype=np.float64)
        for i, txt in enumerate(texts):
            for tok in txt.lower().split():
                h = sum(ord(c) * (k + 1) for k, c in enumerate(tok)) % self._dim
                out[i, h] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-12)


def test_router_pluggable_encoder_and_online_add_remove() -> None:
    tools = _sample_tools()
    router = SifterRouter(encoder=_HashStubEncoder(24), use_denoiser=True, use_whitening=True, default_top_k=3)
    router.index(tools[:-1])
    assert len(router.denoised_tools_) == 5

    # Online Sherman-Morrison add
    router.add_tool(tools[-1])
    assert len(router.denoised_tools_) == 6
    assert "x402_cron_next" in router.name_to_idx_

    res = router.route("parse five field cron schedule timestamps")
    assert len(res.tools) == 3
    assert "x402_cron_next" in res.tool_names

    # Online Sherman-Morrison remove
    router.remove_tool("x402_cron_next")
    assert len(router.denoised_tools_) == 5
    assert "x402_cron_next" not in router.name_to_idx_

    # Edge case: 1-tool index followed by add_tool initializes whitener cleanly
    tiny_router = SifterRouter(encoder=_HashStubEncoder(16), use_denoiser=True, use_whitening=True, default_top_k=2)
    tiny_router.index([tools[0]])
    assert not tiny_router.whitener.is_fitted
    tiny_router.add_tool(tools[1])
    assert tiny_router.whitener.is_fitted
    assert len(tiny_router.route("validate IBAN checksum").tools) == 2


def test_proxy_prunes_tools_list_and_forwards_tools_call_verbatim() -> None:
    tools = _sample_tools()
    observed_calls: list[dict] = []

    def _on_call(name: str, args: dict, meta: dict | None) -> dict:
        observed_calls.append({"name": name, "arguments": args, "_meta": meta})
        return {"content": [{"type": "text", "text": f"executed:{name}"}], "isError": False}

    upstream = StaticCatalogUpstream(tools, call_handler=_on_call)
    router = SifterRouter(svd_dim=5, default_top_k=2, strip_non_routing_on_output=True)
    proxy = SifterMCPProxy(upstream, router=router)

    # 1. initialize passthrough
    init_resp = proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init_resp is not None and init_resp["result"]["serverInfo"]["name"] == "mcp-sifter-static-upstream"

    # 2. tools/list without query -> full catalog (6 tools)
    full_resp = proxy.handle_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
    assert full_resp is not None
    assert len(full_resp["result"]["tools"]) == 6
    assert full_resp["result"]["_meta"]["mcp_sifter"]["pruned"] is False

    # 3. tools/list with MCP _meta query -> pruned to 2 tools, exact name & inputSchema preserved
    # Also verify bool top_k (True) is ignored rather than treated as top_k=1
    pruned_resp = proxy.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/list",
            "params": {"top_k": True, "_meta": {"mcp_sifter/query": "Validate EU VAT number IE6388047V via VIES"}},
        }
    )
    assert pruned_resp is not None
    pruned_tools = pruned_resp["result"]["tools"]
    assert len(pruned_tools) == 2
    assert pruned_resp["result"]["_meta"]["mcp_sifter"]["pruned"] is True
    assert pruned_tools[0]["name"] == "x402_eu_vat_vies"
    assert pruned_tools[0]["inputSchema"] == tools[0]["inputSchema"]
    # Because strip_non_routing_on_output=True, outputSchema/_meta/annotations are stripped
    assert "outputSchema" not in pruned_tools[0]
    assert "_meta" not in pruned_tools[0]

    # 4. sifter/set_query control plane + tools/list (plus legacy sieve/set_query alias check)
    proxy.handle_message({"jsonrpc": "2.0", "id": 4, "method": "sifter/set_query", "params": {"query": "OFAC sanctions screen"}})
    ctx_resp = proxy.handle_message({"jsonrpc": "2.0", "id": 5, "method": "tools/list", "params": {}})
    assert ctx_resp is not None
    assert ctx_resp["result"]["tools"][0]["name"] == "x402_sanctions_screen"
    alias_resp = proxy.handle_message({"jsonrpc": "2.0", "id": 40, "method": "sieve/set_query", "params": {"query": "OFAC sanctions screen"}})
    assert alias_resp is not None and alias_resp["result"]["active_query"] == "OFAC sanctions screen"

    # 5. tools/call transparent passthrough (even for a tool NOT in last pruned list, preserving _meta payment)
    call_resp = proxy.handle_message(
        {
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "x402_iban_check",
                "arguments": {"iban": "DE89370400440532013000"},
                "_meta": {"x402/payment": "signed-receipt-token"},
            },
        }
    )
    assert call_resp is not None
    assert call_resp["result"]["content"][0]["text"] == "executed:x402_iban_check"
    assert observed_calls == [
        {
            "name": "x402_iban_check",
            "arguments": {"iban": "DE89370400440532013000"},
            "_meta": {"x402/payment": "signed-receipt-token"},
        }
    ]

    # 6. Stats reflect real traffic
    stats_resp = proxy.handle_message({"jsonrpc": "2.0", "id": 7, "method": "sifter/stats"})
    assert stats_resp is not None
    assert stats_resp["result"]["tools_list_requests"] == 3
    assert stats_resp["result"]["tools_list_pruned"] == 2
    assert stats_resp["result"]["tools_call_forwarded"] == 1


def test_proxy_stdio_loop_and_oov_abstention() -> None:
    tools = _sample_tools()
    upstream = StaticCatalogUpstream(tools)
    # With n_cal=6, single-gate oov_mode="max_score" at alpha_oov=0.2 gives finite quantile ceil(0.8*7)=6 <= 6
    router = SifterRouter(svd_dim=5, alpha=0.2, alpha_oov=0.2, oov_mode="max_score")
    router.index(tools)

    # Calibrate on 6 ID queries (enough for alpha=0.2 -> ceil(0.8*7)=6)
    cal_q = [
        "validate EU VAT number VIES company address",
        "validate IBAN checksum SEPA SWIFT BIC",
        "query live DNS A MX TXT records domain",
        "screen person company OFAC SDN sanctions",
        "inspect HTTPS TLS SSL certificate expiration",
        "parse cron schedule expression UTC timestamps",
    ]
    cal_y = [[t["name"]] for t in tools]
    router.calibrate(cal_q, cal_y)

    # SifterMCPProxy natively adopts an already-indexed/calibrated SifterRouter without private-field hacks
    proxy = SifterMCPProxy(upstream, router=router)

    requests = [
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        "{not valid json",
        json.dumps(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/list",
                "params": {"query": "turn off bedroom Philips Hue lights and set Nest thermostat"},
            }
        ),
        json.dumps({"jsonrpc": "2.0", "id": 11, "method": "ping"}),
    ]
    stdin_buf = io.StringIO("\n".join(requests) + "\n")
    stdout_buf = io.StringIO()
    proxy.serve_stdio(stdin=stdin_buf, stdout=stdout_buf)

    replies = [json.loads(line) for line in stdout_buf.getvalue().splitlines() if line.strip()]
    # Notification produces no reply -> 3 replies total (parse error, tools/list, ping)
    assert len(replies) == 3
    assert replies[0]["error"]["code"] == -32700
    assert replies[1]["id"] == 10
    assert replies[1]["result"]["_meta"]["mcp_sifter"]["abstained"] is True
    assert replies[1]["result"]["tools"] == []
    assert replies[2]["id"] == 11 and replies[2]["result"] == {}


def test_proxy_real_stdio_subprocess_roundtrip(tmp_path: Path) -> None:
    """Spawn a real Python MCP stdio upstream subprocess and verify full proxy round-trip."""
    tools = _sample_tools()
    server_script = tmp_path / "mock_mcp_server.py"
    server_script.write_text(
        f"""
import json, sys
TOOLS = json.loads({json.dumps(json.dumps(tools))})
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    req_id = msg.get("id")
    if req_id is None:
        continue
    m = msg.get("method")
    if m == "initialize":
        resp = {{"jsonrpc": "2.0", "id": req_id, "result": {{"serverInfo": {{"name": "subproc-mock"}}}}}}
    elif m == "tools/list":
        # Emit an unsolicited server notification before the actual response to verify notification skipping
        notif = {{"jsonrpc": "2.0", "method": "notifications/message", "params": {{"level": "info", "data": "loading"}}}}
        sys.stdout.write(json.dumps(notif) + "\\n")
        sys.stdout.flush()
        resp = {{"jsonrpc": "2.0", "id": req_id, "result": {{"tools": TOOLS}}}}
    elif m == "tools/call":
        p = msg.get("params", {{}})
        resp = {{"jsonrpc": "2.0", "id": req_id, "result": {{"echo_name": p["name"], "echo_args": p.get("arguments", {{}})}}}}
    else:
        resp = {{"jsonrpc": "2.0", "id": req_id, "error": {{"code": -32601, "message": "not found"}}}}
    sys.stdout.write(json.dumps(resp) + "\\n")
    sys.stdout.flush()
""".strip()
        + "\n",
        encoding="utf-8",
    )

    upstream = StdioSubprocessUpstream([sys.executable, str(server_script)])
    proxy = SifterMCPProxy(upstream, router=SifterRouter(svd_dim=5, default_top_k=2))
    try:
        r_init = proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init is not None and r_init["result"]["serverInfo"]["name"] == "subproc-mock"

        r_list = proxy.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"query": "live DNS MX TXT records"}}
        )
        assert r_list is not None
        assert len(r_list["result"]["tools"]) == 2
        assert r_list["result"]["tools"][0]["name"] == "x402_dns_lookup"

        r_call = proxy.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "x402_dns_lookup", "arguments": {"domain": "acme.com"}},
            }
        )
        assert r_call is not None
        assert r_call["result"] == {"echo_name": "x402_dns_lookup", "echo_args": {"domain": "acme.com"}}
    finally:
        proxy.close()


def test_callable_upstream_passthrough() -> None:
    seen: list[str] = []

    def handler(msg: dict) -> dict | None:
        seen.append(str(msg.get("method")))
        return {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"ok": True}}

    proxy = SifterMCPProxy(CallableUpstream(handler))
    resp = proxy.handle_message({"jsonrpc": "2.0", "id": 9, "method": "resources/list", "params": {}})
    assert resp is not None and resp["result"] == {"ok": True}
    assert seen == ["resources/list"]


def test_proxy_http_upstream_json_sse_and_session_id() -> None:
    """Real local HTTPServer test covering JSON, SSE text/event-stream, Mcp-Session-Id, and 202 notifications."""
    tools = _sample_tools()
    seen_session_headers: list[str | None] = []
    seen_methods: list[str] = []

    class _MockMcpHttpHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args) -> None:  # noqa: A002
            return None

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length).decode("utf-8")
            msg = json.loads(body)
            method = str(msg.get("method", ""))
            req_id = msg.get("id")
            seen_methods.append(method)
            seen_session_headers.append(self.headers.get("Mcp-Session-Id"))

            if req_id is None:
                self.send_response(202)
                self.send_header("Mcp-Session-Id", "sess-mcp-42")
                self.end_headers()
                return

            if method == "initialize":
                payload = json.dumps(
                    {"jsonrpc": "2.0", "id": req_id, "result": {"serverInfo": {"name": "http-mock"}}}
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Mcp-Session-Id", "sess-mcp-42")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if method == "tools/list":
                # Streamable HTTP SSE format with a notification event followed by the actual response
                notif = json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progress": 1}})
                reply = json.dumps({"jsonrpc": "2.0", "id": req_id, "result": {"tools": tools}})
                sse = f"event: message\ndata: {notif}\n\nevent: message\ndata: {reply}\n\n".encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Mcp-Session-Id", "sess-mcp-42")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)
                return

            if method == "tools/call":
                p = msg.get("params") or {}
                payload = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "result": {"called": p.get("name"), "meta": p.get("_meta")},
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    server = HTTPServer(("127.0.0.1", 0), _MockMcpHttpHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        upstream = HttpJsonRpcUpstream(f"http://127.0.0.1:{port}/mcp")
        proxy = SifterMCPProxy(upstream, router=SifterRouter(svd_dim=5, default_top_k=2))

        r_init = proxy.handle_message({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
        assert r_init is not None and r_init["result"]["serverInfo"]["name"] == "http-mock"
        assert upstream.session_id == "sess-mcp-42"

        # Notification (HTTP 202 empty body -> None, echoes Mcp-Session-Id)
        r_notif = proxy.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        assert r_notif is None

        # tools/list triggers SSE upstream fetch + dynamic pruning
        r_list = proxy.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {"query": "inspect HTTPS TLS certificate expiry"}}
        )
        assert r_list is not None
        assert len(r_list["result"]["tools"]) == 2
        assert r_list["result"]["tools"][0]["name"] == "x402_ssl_expiry"

        # tools/call passthrough echoes session header and _meta
        r_call = proxy.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "x402_ssl_expiry", "arguments": {"host": "api.acme.com"}, "_meta": {"x402/payment": "tok"}},
            }
        )
        assert r_call is not None
        assert r_call["result"] == {"called": "x402_ssl_expiry", "meta": {"x402/payment": "tok"}}

        # Session ID was None on initialize, then echoed on all 3 subsequent requests
        assert seen_methods == ["initialize", "notifications/initialized", "tools/list", "tools/call"]
        assert seen_session_headers == [None, "sess-mcp-42", "sess-mcp-42", "sess-mcp-42"]
    finally:
        server.shutdown()
        server.server_close()

