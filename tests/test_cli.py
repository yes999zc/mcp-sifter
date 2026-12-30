"""CLI tests for `mcp-sifter` subcommands (`audit`, `denoise`, `proxy`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from mcp_sifter.cli import _build_proxy_runtime, build_parser, main
from mcp_sifter.encoders import TfidfSvdEncoder
from mcp_sifter.router import SifterRouter


def _write_sample_catalog(path: Path) -> list[dict]:
    tools = [
        {
            "name": f"corp_tool_{i}",
            "title": f"CorpSuite Tool {i}",
            "description": (
                f"Perform specialized financial operation {i} for enterprise workflows. "
                "Paid endpoint: $0.01 USDC on Base via x402. "
                "Returns HTTP 402 if unpaid and requires retry with payment proof header."
            ),
            "inputSchema": {
                "type": "object",
                "properties": {"id": {"type": "string", "examples": [f"ID-{i}"]}},
                "required": ["id"],
            },
            "outputSchema": {"type": "object", "properties": {"ok": {"type": "boolean"}}},
            "_meta": {"tier": "pro"},
            "annotations": {"readOnlyHint": True},
        }
        for i in range(12)
    ]
    path.write_text(json.dumps({"tools": tools}), encoding="utf-8")
    return tools


def test_cli_audit_json_and_text(tmp_path: Path, capsys) -> None:
    cat_path = tmp_path / "tools.json"
    out_path = tmp_path / "audit.json"
    _write_sample_catalog(cat_path)

    rc = main(["audit", str(cat_path), "--json", "--out", str(out_path)])
    assert rc == 0
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["audit"]["tool_count"] == 12
    assert stdout_payload["audit"]["bytes_reduction_pct"] > 35.0

    rc2 = main(["audit", str(cat_path), "--no-crowding"])
    assert rc2 == 0
    text_out = capsys.readouterr().out
    assert "mcp-sifter Stage-0 Catalog Audit" in text_out
    assert "corp_" in text_out


def test_cli_denoise_preserves_name_and_input_schema(tmp_path: Path) -> None:
    cat_path = tmp_path / "tools.json"
    out_path = tmp_path / "clean.json"
    orig_tools = _write_sample_catalog(cat_path)

    rc = main(["denoise", str(cat_path), "-o", str(out_path)])
    assert rc == 0
    cleaned = json.loads(out_path.read_text(encoding="utf-8"))
    assert cleaned["tool_count"] == 12
    for orig, cl in zip(orig_tools, cleaned["tools"]):
        assert cl["name"] == orig["name"]
        assert cl["inputSchema"] == orig["inputSchema"]
        assert "outputSchema" not in cl
        assert "_meta" not in cl
        assert "annotations" not in cl


def test_cli_proxy_subprocess_stdio(tmp_path: Path) -> None:
    cat_path = tmp_path / "tools.json"
    _write_sample_catalog(cat_path)

    stdin_lines = "\n".join(
        [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"query": "financial operation 5"}}),
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "tools/call",
                    "params": {"name": "corp_tool_5", "arguments": {"id": "ID-5"}},
                }
            ),
        ]
    ) + "\n"

    proc = subprocess.run(
        [sys.executable, "-m", "mcp_sifter.cli", "proxy", "--catalog", str(cat_path), "--top-k", "3", "--svd-dim", "8"],
        input=stdin_lines,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(replies) == 2
    assert replies[0]["id"] == 1
    assert len(replies[0]["result"]["tools"]) == 3
    assert replies[0]["result"]["_meta"]["mcp_sifter"]["pruned"] is True
    assert replies[1]["id"] == 2
    assert replies[1]["result"]["isError"] is False


def test_cli_proxy_wiring_enrich_cache_split_clauses_strip_calibration_and_encoder(
    tmp_path: Path, monkeypatch
) -> None:
    cat_path = tmp_path / "tools.json"
    cache_path = tmp_path / "enrich.json"
    cal_path = tmp_path / "calibration.json"
    orig_tools = _write_sample_catalog(cat_path)

    # 1. Build offline heuristic enrichment cache via CLI `index`
    assert main(["index", str(cat_path), "--enrich", "--heuristic-only", "-o", str(cache_path)]) == 0

    # 2. Export a calibrated ConformalPruner state to JSON
    cal_router = SifterRouter(
        svd_dim=8,
        split_multi_clause=True,
        strip_non_routing_on_output=True,
        alpha=0.20,
        alpha_oov=0.20,
    ).index(orig_tools)
    cal_queries = [f"financial operation {i} for enterprise workflows" for i in range(10)]
    cal_targets = [[f"corp_tool_{i}"] for i in range(10)]
    cal_router.calibrate(cal_queries, cal_targets)
    cal_router.save_calibration(cal_path)

    # 3. Verify parser + _build_proxy_runtime wires --enrich-cache, --split-clauses, --strip-non-routing,
    #    --calibration-json, and --encoder-model
    created_encoders: list[str] = []

    class _StubBgeEncoder(TfidfSvdEncoder):
        def __init__(self, model_name: str, **kwargs) -> None:
            super().__init__(n_components=8)
            self.stub_model_name = model_name
            self.closed = False
            created_encoders.append(model_name)

        def close(self) -> None:
            self.closed = True

    import mcp_sifter.encoders_neural as enc_neural

    monkeypatch.setattr(enc_neural, "BgeM3Encoder", _StubBgeEncoder)

    parser = build_parser()
    parsed = parser.parse_args(
        [
            "proxy",
            "--catalog",
            str(cat_path),
            "--encoder-model",
            "BAAI/bge-m3",
            "--enrich-cache",
            str(cache_path),
            "--split-clauses",
            "--strip-non-routing",
            "--calibration-json",
            str(cal_path),
            "--alpha",
            "0.15",
        ]
    )
    proxy_obj, enc_obj, rerank_obj = _build_proxy_runtime(parsed)
    assert created_encoders == ["BAAI/bge-m3"]
    assert isinstance(enc_obj, _StubBgeEncoder)
    assert rerank_obj is None
    assert proxy_obj.router.enrichment_cache is not None
    assert proxy_obj.router.split_multi_clause is True
    assert proxy_obj.router.strip_non_routing_on_output is True
    assert proxy_obj.router.pruner.is_calibrated is True
    assert abs(proxy_obj.router.pruner.alpha - 0.15) < 1e-9

    # 4. Run end-to-end stdio subprocess verifying Stage-0 unqueried slimming + calibrated multi-clause routing
    stdin_lines = "\n".join(
        [
            # Unparameterized tools/list {} -> immediate Stage-0 slimming (no outputSchema/_meta/annotations)
            json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list", "params": {}}),
            # Compound two-clause query via _meta["mcp_sifter/query"]
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/list",
                    "params": {
                        "_meta": {
                            "mcp_sifter/query": (
                                "Perform financial operation 2 for enterprise workflows, "
                                "and also run financial operation 7 for enterprise workflows."
                            )
                        }
                    },
                }
            ),
        ]
    ) + "\n"

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mcp_sifter.cli",
            "proxy",
            "--catalog",
            str(cat_path),
            "--svd-dim",
            "8",
            "--enrich-cache",
            str(cache_path),
            "--split-clauses",
            "--strip-non-routing",
            "--calibration-json",
            str(cal_path),
        ],
        input=stdin_lines,
        text=True,
        capture_output=True,
        check=True,
        timeout=15,
    )
    replies = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
    assert len(replies) == 2

    # Unqueried tools/list {} slimmed all 12 tools safely
    unqueried_tools = replies[0]["result"]["tools"]
    assert len(unqueried_tools) == 12
    assert all("outputSchema" not in t and "_meta" not in t and "annotations" not in t for t in unqueried_tools)
    assert all("inputSchema" in t and "name" in t for t in unqueried_tools)

    # Calibrated multi-clause tools/list pruned & slimmed
    routed_res = replies[1]["result"]
    assert routed_res["_meta"]["mcp_sifter"]["pruned"] is True
    assert routed_res["_meta"]["mcp_sifter"]["reason"] == "multi_clause_conformal_union"
    assert all("outputSchema" not in t and "inputSchema" in t for t in routed_res["tools"])


def test_tilde_path_expansion_and_missing_mlx_graceful_error(tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setenv("HOME", str(tmp_path))
    cat_path = tmp_path / "tools.json"
    orig_tools = _write_sample_catalog(cat_path)

    # Tilde paths must work across CLI index, EnrichmentCache.load, load_catalog, and calibration save/load
    rc = main(["index", "~/tools.json", "--enrich", "--heuristic-only", "-o", "~/.mcp-sifter/views.json"])
    assert rc == 0
    assert (tmp_path / ".mcp-sifter" / "views.json").is_file()

    from mcp_sifter import EnrichmentCache
    from mcp_sifter.catalog import load_catalog

    loaded = load_catalog("~/tools.json")
    assert len(loaded.tools) == len(orig_tools)
    cache = EnrichmentCache.load("~/.mcp-sifter/views.json")
    assert len(cache.entries) == len(orig_tools)

    router = SifterRouter(svd_dim=8, enrichment_cache=cache).index(orig_tools)
    router.calibrate(
        [f"financial operation {i} for enterprise workflows" for i in range(6)],
        [[f"corp_tool_{i}"] for i in range(6)],
    )
    router.save_calibration("~/.mcp-sifter/cal.json")
    assert (tmp_path / ".mcp-sifter" / "cal.json").is_file()
    router2 = SifterRouter(svd_dim=8).index(orig_tools).load_calibration("~/.mcp-sifter/cal.json")
    assert router2.pruner.is_calibrated is True

    # Missing MLX on non-Apple-Silicon / pure-CPU installs must exit cleanly with guidance
    import mcp_sifter.cli as cli_mod

    class _NoMlxEnricher:
        def __init__(self, *args, **kwargs) -> None:
            pass

        def enrich_catalog(self, *args, **kwargs):
            raise ImportError("No module named 'mlx_lm'")

        def close(self) -> None:
            pass

    monkeypatch.setattr(cli_mod, "MLXIndexEnricher", _NoMlxEnricher)
    rc_err = main(["index", "~/tools.json", "--enrich", "-o", "~/.mcp-sifter/mlx_views.json"])
    assert rc_err == 2
    assert "--heuristic-only" in capsys.readouterr().err
