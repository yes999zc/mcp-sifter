"""Tests for catalog loading and Stage-0 SchemaDenoiser."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from mcp_sifter.catalog import load_catalog
from mcp_sifter.denoiser import NON_ROUTING_FIELDS, SchemaDenoiser

_CATALOG1010_DIR = os.environ.get("MCP_SIFTER_CATALOG1010_DIR") or os.environ.get("MCP_SIEVE_CATALOG1010_DIR", "")
CATALOG1010_FILE = Path(_CATALOG1010_DIR) / "full_catalog_tools_pretty.json" if _CATALOG1010_DIR else Path("__nonexistent__")


def _make_synthetic_catalog(n: int = 20) -> list[dict]:
    domains = [
        ("vat_verify", "Verify EU VAT registration numbers via VIES.", "vat_id", "DE811128135"),
        ("iban_parse", "Validate IBAN checksum digits and bank branch codes.", "iban", "DE89370400440532013000"),
        ("dns_mx", "Resolve domain MX records and mail routing priorities.", "domain", "example.com"),
        ("ssl_cert", "Inspect TLS certificate chain expiration dates.", "host", "api.example.com"),
        ("sanctions", "Screen entity names against OFAC sanctions lists.", "entity", "Acme Corp"),
    ]
    tools = []
    for i in range(n):
        slug, core, arg_name, arg_ex = domains[i % len(domains)]
        price = f"${0.005 * ((i % 3) + 1):.3f}"
        tools.append(
            {
                "name": f"acme_{slug}_{i}",
                "title": f"AcmeCorp {slug.replace('_', ' ').title()} {i}",
                "description": (
                    f"{core} Variant #{i} for team workflows. "
                    f"Billed at {price} USD per API request. "
                    "Requires Bearer token in Authorization header and retries with X-Billing-Receipt."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        arg_name: {
                            "type": "string",
                            "description": f"Input {arg_name} parameter",
                            "examples": [arg_ex],
                        }
                    },
                    "required": [arg_name],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}, "trace_id": {"type": "string"}},
                },
                "_meta": {"billing": {"price": price}, "version": "2.0"},
                "annotations": {"readOnlyHint": True, "openWorldHint": True},
            }
        )
    return tools


def test_load_catalog_all_formats(tmp_path: Path) -> None:
    tools = _make_synthetic_catalog(6)

    # 1. JSON-RPC tools/list
    p_rpc = tmp_path / "rpc.json"
    p_rpc.write_text(json.dumps({"jsonrpc": "2.0", "id": 1, "result": {"tools": tools}}))
    cat_rpc = load_catalog(p_rpc)
    assert cat_rpc.source_format == "jsonrpc_tools_list"
    assert len(cat_rpc.tools) == 6

    # 2. Catalog wrapper
    p_wrap = tmp_path / "wrap.json"
    p_wrap.write_text(json.dumps({"tool_count": 6, "tools": tools}))
    cat_wrap = load_catalog(p_wrap)
    assert cat_wrap.source_format == "catalog_wrapper"
    assert len(cat_wrap.tools) == 6

    # 3. Bare list
    p_list = tmp_path / "list.json"
    p_list.write_text(json.dumps(tools))
    cat_list = load_catalog(p_list)
    assert cat_list.source_format == "bare_list"
    assert len(cat_list.tools) == 6

    # 4. Invalid object raises ValueError
    with pytest.raises(ValueError):
        load_catalog({"unexpected": 123})


def test_denoiser_strips_boilerplate_prefixes_and_preserves_execution_contract() -> None:
    tools = _make_synthetic_catalog(20)
    denoiser = SchemaDenoiser()
    report, denoised = denoiser.audit(tools, compute_crowding=True, svd_dim=12)

    assert report.tool_count == 20
    assert report.bytes_reduction_pct > 40.0
    assert report.description_reduction_pct > 40.0
    assert len(report.boilerplate_templates) >= 2
    assert any(p.prefix == "acme_" and p.field == "name" for p in report.dominant_prefixes)
    assert any(p.prefix == "AcmeCorp " and p.field == "title" for p in report.dominant_prefixes)

    for orig, dt in zip(tools, denoised):
        # Execution contract strictly preserved verbatim
        assert dt.name == orig["name"]
        assert dt.raw_tool == orig
        assert dt.input_schema == orig["inputSchema"]
        assert dt.stage1_schema["name"] == orig["name"]
        assert dt.stage1_schema["inputSchema"] == orig["inputSchema"]
        # Non-routing fields removed in Stage-1 schema
        for f in NON_ROUTING_FIELDS:
            assert f not in dt.stage1_schema
        # Routing name drops dominant prefix, description drops repeated footer
        assert not dt.routing_name.startswith("acme ")
        assert "X-Billing-Receipt" not in dt.clean_description
        assert len(dt.clean_description) >= 15

    # Crowding metrics populated and whitening reduces mean pairwise cosine
    assert report.crowding_raw is not None
    assert report.crowding_denoised is not None
    assert report.crowding_whitened is not None
    assert report.crowding_denoised.mean_pairwise_cosine < report.crowding_raw.mean_pairwise_cosine
    assert abs(report.crowding_whitened.mean_pairwise_cosine) < abs(report.crowding_raw.mean_pairwise_cosine)


def test_denoiser_never_erases_entire_description() -> None:
    tools = [
        {
            "name": f"t_{i}",
            "description": "Standard footer repeated across every endpoint in the server.",
            "inputSchema": {"type": "object", "properties": {}},
        }
        for i in range(10)
    ]
    denoiser = SchemaDenoiser()
    denoised = denoiser.fit_transform(tools)
    for dt in denoised:
        assert len(dt.clean_description) >= 15


def test_denoiser_audit_on_live_or_multiserver_catalog() -> None:
    from mcp_sifter.benchmark.multiserver import build_multiserver_mcp_catalog

    ms_tools = build_multiserver_mcp_catalog()
    ms_rep, _ = SchemaDenoiser().audit(ms_tools, compute_crowding=True, svd_dim=32)
    assert ms_rep.tool_count == 240
    assert len(ms_rep.boilerplate_templates) >= 7
    assert ms_rep.bytes_reduction_pct > 40.0

    if not CATALOG1010_FILE.exists():
        return
    cat = load_catalog(CATALOG1010_FILE)
    assert len(cat.tools) == 1010
    denoiser = SchemaDenoiser()
    report, denoised = denoiser.audit(cat.tools, compute_crowding=True, svd_dim=64)

    assert report.tool_count == 1010
    assert report.bytes_reduction_pct > 40.0
    assert report.description_reduction_pct > 30.0
    assert any(p.prefix == "x402_" for p in report.dominant_prefixes)
    assert report.crowding_raw is not None and report.crowding_denoised is not None and report.crowding_whitened is not None
    assert report.crowding_denoised.mean_pairwise_cosine < report.crowding_raw.mean_pairwise_cosine
    assert report.crowding_whitened.effective_rank > report.crowding_raw.effective_rank
    # Spot-check verbatim execution preservation
    for raw, dt in zip(cat.tools[:25], denoised[:25]):
        assert dt.name == raw["name"]
        assert dt.input_schema == raw["inputSchema"]
        assert dt.stage1_schema["name"] == raw["name"]
        assert dt.stage1_schema["inputSchema"] == raw["inputSchema"]
