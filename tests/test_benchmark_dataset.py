"""Integrity, determinism, and zero-leakage tests for the Catalog-1010 1,010-tool benchmark suite."""

from __future__ import annotations

import os
from pathlib import Path

from mcp_sifter.benchmark.dataset import build_catalog1010_benchmark
from mcp_sifter.benchmark.multiserver import build_multiserver_benchmark
from mcp_sifter.catalog import load_catalog

_CATALOG1010_DIR = os.environ.get("MCP_SIFTER_CATALOG1010_DIR") or os.environ.get("MCP_SIEVE_CATALOG1010_DIR", "")
CATALOG1010_DIR = Path(_CATALOG1010_DIR) if _CATALOG1010_DIR else Path("__nonexistent__")
CATALOG_PATH = CATALOG1010_DIR / "full_catalog_tools_pretty.json"
SLICES_PATH = CATALOG1010_DIR / "slices_manifest.json"


def test_catalog1010_or_multiserver_benchmark_determinism_and_zero_leakage() -> None:
    # Always verify deterministic 240-tool Multi-Server benchmark suite (zero skip in CI/clean clones)
    ms_tools1, ms1 = build_multiserver_benchmark(seed=20261230)
    _, ms2 = build_multiserver_benchmark(seed=20261230)
    assert len(ms_tools1) == 240
    assert ms1.manifest["hashes"] == ms2.manifest["hashes"]
    assert ms1.manifest["leakage_checks"]["all_passed"] is True

    if not (CATALOG_PATH.exists() and SLICES_PATH.exists()):
        return

    suite1 = build_catalog1010_benchmark(CATALOG_PATH, SLICES_PATH, seed=20261228)
    suite2 = build_catalog1010_benchmark(CATALOG_PATH, SLICES_PATH, seed=20261228)

    # Bit-for-bit identical SHA-256 manifest
    assert suite1.manifest["hashes"] == suite2.manifest["hashes"]
    assert suite1.manifest["leakage_checks"]["all_passed"] is True
    assert suite1.manifest["catalog_tool_count"] == 1010

    # All 4 required scenarios exist in train, cal, and test
    required_scenarios = {"single_tool", "cross_slice_unsliced", "confused_pairs", "oov_abstain"}
    for split_name in ("train", "cal", "test"):
        split_counts = suite1.manifest["splits"][split_name]
        for sc in required_scenarios:
            assert split_counts[sc] >= 40, f"Too few examples for {split_name}/{sc}"

    # Required confused clusters (VAT, IBAN, DNS, Sanctions) all present
    clusters = suite1.manifest["confused_clusters"]
    for must_cluster in ("vat", "iban", "dns", "sanctions"):
        assert must_cluster in clusters and clusters[must_cluster] >= 3

    # Verify every target tool exists in the 1,010-tool catalog and OOV has empty targets
    valid_names = {t["name"] for t in load_catalog(CATALOG_PATH).tools}
    for ex in suite1.all_examples():
        if ex.scenario == "oov_abstain":
            assert ex.target_tools == []
        else:
            assert len(ex.target_tools) >= 1
            for t in ex.target_tools:
                assert t in valid_names
                if "_" in t:
                    assert t.lower() not in ex.query.lower()

    # Cross-slice & un-sliced scenario includes both un-sliced tools and multi-tool pairs
    test_cross = [e for e in suite1.test if e.scenario == "cross_slice_unsliced"]
    assert any(not e.metadata.get("is_sliced") for e in test_cross)
    assert any(len(e.target_tools) == 2 for e in test_cross)
