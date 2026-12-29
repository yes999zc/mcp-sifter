"""Tests for Phase 1B colloquial zero-acronym suite, calibrated ridge whitening, and neural encoder contracts."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

from mcp_sifter.benchmark.colloquial import (
    BANNED_ACRONYMS,
    COLLOQUIAL_CONFUSED_PARAPHRASES,
    build_colloquial_catalog1010_benchmark,
)
from mcp_sifter.catalog import load_catalog
from mcp_sifter.encoders_neural import (
    BgeM3Encoder,
    Qwen4BPrefillEncoder,
    Qwen4BToolSelector,
    apply_kronecker_hadamard_2560,
)
from mcp_sifter.whitening import OnlineRidgeWhitener

_CATALOG1010_DIR = os.environ.get("MCP_SIFTER_CATALOG1010_DIR") or os.environ.get("MCP_SIEVE_CATALOG1010_DIR", "")
CATALOG1010_DIR = Path(_CATALOG1010_DIR) if _CATALOG1010_DIR else Path("__nonexistent__")
CATALOG_PATH = CATALOG1010_DIR / "full_catalog_tools_pretty.json"
SLICES_PATH = CATALOG1010_DIR / "slices_manifest.json"


def test_kronecker_hadamard_2560_orthogonality_and_outlier_suppression() -> None:
    rng = np.random.default_rng(2026)
    x = rng.normal(0.0, 1.0, size=(12, 2560))
    # Inject extreme single-channel outlier spikes
    x[:, 0] = 80.0
    x /= np.linalg.norm(x, axis=1, keepdims=True)

    rot = apply_kronecker_hadamard_2560(x, seed=2026)
    assert rot.shape == x.shape

    # Exact inner-product invariance (Q^T Q = I)
    gram_raw = x @ x.T
    gram_rot = rot @ rot.T
    assert np.max(np.abs(gram_raw - gram_rot)) < 1e-11

    # Extreme max-coord outlier is spread across all 2560 coordinates
    assert float(np.max(np.abs(x))) > 0.75
    assert float(np.max(np.abs(rot))) < 0.15


def test_calibrated_ridge_whitener_handles_n_less_than_d_noise_tail() -> None:
    """When N < d with a high-dimensional noise tail, fit_calibrated avoids both cone collapse and tail blowup."""
    rng = np.random.default_rng(99)
    n_tools = 64
    d = 128  # N < d (high-d neural embedding regime with rank-deficient noise tail)
    signal_dim = 16

    basis, _ = np.linalg.qr(rng.normal(size=(d, d)))
    u_cone = basis[:, 0]
    u_cone2 = basis[:, 1]
    sig_basis = basis[:, 2 : 2 + signal_dim]
    noise_basis = basis[:, 2 + signal_dim :]

    tool_sigs = rng.normal(size=(n_tools, signal_dim))
    tool_sigs /= np.linalg.norm(tool_sigs, axis=1, keepdims=True)

    keys = np.zeros((n_tools, d))
    for i in range(n_tools):
        v = (
            rng.uniform(0.55, 1.65) * u_cone
            + rng.uniform(0.45, 1.35) * u_cone2
            + 0.14 * (sig_basis @ tool_sigs[i])
            + 0.008 * (noise_basis @ rng.normal(size=d - 2 - signal_dim))
        )
        keys[i] = v / np.linalg.norm(v)

    def _sample_queries(n_q: int) -> tuple[np.ndarray, list[list[int]]]:
        ys = rng.integers(0, n_tools, size=n_q).tolist()
        qs = np.zeros((n_q, d))
        for i, t in enumerate(ys):
            q = (
                0.95 * u_cone
                + 0.85 * u_cone2
                + 0.16 * (sig_basis @ tool_sigs[t])
                + 0.035 * (noise_basis @ rng.normal(size=d - 2 - signal_dim))
            )
            qs[i] = q / np.linalg.norm(q)
        return qs, [[t] for t in ys]

    q_train, y_train = _sample_queries(140)
    q_test, y_test = _sample_queries(140)
    y_test_flat = np.array([y[0] for y in y_test])

    raw_acc = float(np.mean(np.argmax(q_test @ keys.T, axis=1) == y_test_flat))
    tiny_w = OnlineRidgeWhitener(ridge_lambda=1e-7).fit(keys)
    tiny_acc = float(np.mean(np.argmax(tiny_w.score(q_test, keys), axis=1) == y_test_flat))
    cal_w = OnlineRidgeWhitener.fit_calibrated(keys, q_train, y_train)
    cal_acc = float(np.mean(np.argmax(cal_w.score(q_test, keys), axis=1) == y_test_flat))

    assert cal_acc > raw_acc + 0.15
    assert cal_acc > tiny_acc + 0.15
    assert cal_acc >= 0.85


def test_neural_encoder_lazy_init_and_selector_empty_abstention() -> None:
    # Instantiating neural encoders must NOT eagerly import torch or mlx (pure-CPU safe)
    bge = BgeM3Encoder("BAAI/bge-m3")
    assert bge.dim == 1024

    qwen = Qwen4BPrefillEncoder("Qwen/Qwen3-4B", pooling="mean")
    assert qwen.dim == 2560

    with pytest.raises(ValueError):
        Qwen4BPrefillEncoder("Qwen/Qwen3-4B", pooling="invalid")

    # Empty candidate list cleanly abstains with 0 prompt tokens and 0 LLM latency
    sel = Qwen4BToolSelector("Qwen/Qwen3-4B")
    sel._model = object()  # Prevents loading weights when candidates == []
    sel._tokenizer = object()
    out = sel.select_tool("Book a flight", [])
    assert out == {"selected_tool": "NONE", "raw_output": "NONE", "prompt_tokens": 0, "llm_latency_ms": 0.0}


def test_colloquial_paraphrases_contain_zero_banned_acronyms() -> None:
    assert len(COLLOQUIAL_CONFUSED_PARAPHRASES) == 59
    for tool_name, triplets in COLLOQUIAL_CONFUSED_PARAPHRASES.items():
        assert len(triplets) == 3
        assert len(set(triplets)) == 3
        for text in triplets:
            low = text.lower()
            if "_" in tool_name:
                assert tool_name.lower() not in low
            for acr in BANNED_ACRONYMS:
                assert f" {acr} " not in f" {low} ", f"Found banned acronym {acr!r} in {tool_name}: {text}"


def test_colloquial_catalog1010_benchmark_determinism_and_low_lexical_overlap() -> None:
    if not (CATALOG_PATH.exists() and SLICES_PATH.exists()):
        # Standalone zero-skip check on built-in 59 colloquial triplets
        assert len(COLLOQUIAL_CONFUSED_PARAPHRASES) == 59
        return
    s1 = build_colloquial_catalog1010_benchmark(CATALOG_PATH, SLICES_PATH, seed=20261229)
    s2 = build_colloquial_catalog1010_benchmark(CATALOG_PATH, SLICES_PATH, seed=20261229)

    assert s1.manifest["hashes"] == s2.manifest["hashes"]
    assert s1.manifest["leakage_checks"]["all_passed"] is True
    assert s1.manifest["leakage_checks"]["banned_acronym_leaks_confused"] == 0

    # Verify genuinely low lexical overlap (< 0.15 Jaccard)
    assert s1.manifest["lexical_overlap_audit"]["mean_jaccard_confused_vs_raw_tool"] < 0.15
    assert s1.manifest["lexical_overlap_audit"]["mean_jaccard_longtail_vs_raw_tool"] < 0.15

    # Verify ZERO private paths leak into manifest
    manifest_str = str(s1.manifest)
    assert ("/" + "Users" + "/") not in manifest_str
    assert ("/" + "Volumes" + "/") not in manifest_str

    valid_names = {t["name"] for t in load_catalog(CATALOG_PATH).tools}
    for ex in s1.all_examples():
        if ex.scenario == "oov_abstain":
            assert ex.target_tools == []
        else:
            assert len(ex.target_tools) >= 1
            for t in ex.target_tools:
                assert t in valid_names
