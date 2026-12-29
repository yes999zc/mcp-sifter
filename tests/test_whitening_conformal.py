"""Tests for OnlineRidgeWhitener (closed-form shrinkage + Sherman-Morrison) and ConformalPruner."""

from __future__ import annotations

import math

import numpy as np
import pytest

from mcp_sifter.conformal import ConformalPruner, beta_coverage_lower_bound, conformal_quantile
from mcp_sifter.whitening import OnlineRidgeWhitener, compute_crowding_metrics, ledoit_wolf_shrinkage


def test_ledoit_wolf_shrinkage_well_conditioned() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, size=(120, 32))
    z = x - x.mean(axis=0, keepdims=True)
    alpha, lam, mean_var = ledoit_wolf_shrinkage(z)
    assert 0.0 < alpha < 1.0
    assert lam > 0.0
    assert mean_var > 0.0


def test_whitener_score_matches_explicit_transform() -> None:
    rng = np.random.default_rng(11)
    keys = rng.normal(0.0, 1.0, size=(80, 24))
    queries = rng.normal(0.0, 1.0, size=(15, 24))

    for center in (True, False):
        w = OnlineRidgeWhitener(center=center).fit(keys)
        via_score = w.score(queries, keys)
        via_transform = w.transform(queries) @ w.transform(keys).T
        assert np.allclose(via_score, via_transform, atol=1e-10)


@pytest.mark.parametrize("center", [True, False])
def test_sherman_morrison_add_and_remove_exact_equivalence(center: bool) -> None:
    rng = np.random.default_rng(19)
    d = 16
    x_init = rng.normal(0.0, 1.0, size=(50, d))
    x_add1 = rng.normal(0.0, 1.0, size=(d,))
    x_add2 = rng.normal(0.0, 1.0, size=(d,))
    queries = rng.normal(0.0, 1.0, size=(8, d))

    # Fit initial whitener with fixed ridge_lambda so gamma is exact and verifiable
    w_online = OnlineRidgeWhitener(ridge_lambda=0.25, center=center).fit(x_init)
    gamma = w_online.gamma_

    # Online add 2 vectors
    w_online.add_vector(x_add1)
    w_online.add_vector(x_add2)
    x_plus = np.vstack([x_init, x_add1, x_add2])

    # Batch refit with the same unscaled regularization gamma = n_new * lambda_new
    w_batch_add = OnlineRidgeWhitener(ridge_lambda=gamma / len(x_plus), center=center).fit(x_plus)
    assert np.allclose(w_online.mean_, w_batch_add.mean_, atol=1e-12)
    assert np.allclose(w_online.inv_scatter_, w_batch_add.inv_scatter_, atol=1e-9)
    assert np.allclose(w_online.score(queries, x_plus), w_batch_add.score(queries, x_plus), atol=1e-9)

    # Online remove 1 vector (x_init[5])
    removed = x_init[5].copy()
    w_online.remove_vector(removed)
    x_after_rem = np.delete(x_plus, 5, axis=0)
    w_batch_rem = OnlineRidgeWhitener(ridge_lambda=gamma / len(x_after_rem), center=center).fit(x_after_rem)
    assert np.allclose(w_online.mean_, w_batch_rem.mean_, atol=1e-12)
    assert np.allclose(w_online.inv_scatter_, w_batch_rem.inv_scatter_, atol=1e-9)
    assert np.allclose(w_online.score(queries, x_after_rem), w_batch_rem.score(queries, x_after_rem), atol=1e-9)


def test_whitener_separates_common_mode_crowded_clusters() -> None:
    """Verify online ridge whitening rescues top-1 discrimination under severe prototype-weight anisotropy."""
    rng = np.random.default_rng(123)
    d = 64
    n_groups = 6
    per_group = 16
    n_tools = n_groups * per_group

    # Orthonormal domain centroids + orthogonal unique tool directions
    q_mat, _ = np.linalg.qr(rng.normal(size=(d, d)))
    centroids = q_mat[:, :n_groups].T
    u_global = q_mat[:, n_groups]
    residual_basis = q_mat[:, n_groups + 1 :]

    keys = np.zeros((n_tools, d))
    unique_sigs = np.zeros((n_tools, d))
    for g in range(n_groups):
        for j in range(per_group):
            idx = g * per_group + j
            coeff = rng.normal(size=residual_basis.shape[1])
            sig = residual_basis @ coeff
            sig /= np.linalg.norm(sig)
            unique_sigs[idx] = sig
            # Severe shared-boilerplate + domain-centroid anisotropy with varying norm weight
            w_dom = rng.uniform(0.65, 1.55)
            w_glob = rng.uniform(0.55, 1.45)
            v = w_glob * u_global + w_dom * centroids[g] + 0.14 * sig
            keys[idx] = v / np.linalg.norm(v)

    n_q = 180
    targets = rng.integers(0, n_tools, size=n_q)
    queries = np.zeros((n_q, d))
    for i, t in enumerate(targets):
        g = t // per_group
        q = 0.85 * u_global + 1.05 * centroids[g] + 0.16 * unique_sigs[t] + rng.normal(0.0, 0.01, size=d)
        queries[i] = q / np.linalg.norm(q)

    raw_scores = queries @ keys.T
    raw_acc = float(np.mean(np.argmax(raw_scores, axis=1) == targets))

    whitener = OnlineRidgeWhitener().fit(keys)
    whi_scores = whitener.score(queries, keys)
    whi_acc = float(np.mean(np.argmax(whi_scores, axis=1) == targets))

    c_raw = compute_crowding_metrics(keys)
    c_whi = compute_crowding_metrics(whitener.transform(keys))

    assert raw_acc < 0.75
    assert whi_acc > raw_acc + 0.20
    assert whi_acc >= 0.90
    assert c_whi.mean_pairwise_cosine < c_raw.mean_pairwise_cosine


def test_conformal_quantile_exact_and_inf_fallback() -> None:
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    # ceil(0.95 * 6) = ceil(5.7) = 6 > 5 -> exact +inf fallback
    assert math.isinf(conformal_quantile(s, alpha=0.05))
    # ceil(0.80 * 6) = ceil(4.8) = 5 -> 5th order stat = 0.5
    assert conformal_quantile(s, alpha=0.20) == pytest.approx(0.5)
    # Empty array -> +inf
    assert math.isinf(conformal_quantile(np.array([]), alpha=0.10))
    assert 0.85 < beta_coverage_lower_bound(200, alpha=0.05, delta=0.05) < 0.96


@pytest.mark.parametrize("score_mode,stratify", [("neg_z", False), ("z_margin", True)])
def test_conformal_pruner_multi_tool_coverage_and_oov_abstention(score_mode: str, stratify: bool) -> None:
    rng = np.random.default_rng(42)
    n_tools = 100
    n_cal = 250
    n_test_id = 250
    n_test_oov = 100

    def _sim_id_scores(n: int) -> tuple[np.ndarray, list[list[int]]]:
        scores = rng.normal(0.0, 0.12, size=(n, n_tools))
        targets: list[list[int]] = []
        for i in range(n):
            k = 1 if i % 3 != 0 else 2
            tgts = rng.choice(n_tools, size=k, replace=False).tolist()
            for t in tgts:
                scores[i, t] = rng.uniform(0.65, 0.95)
            targets.append(tgts)
        return scores, targets

    cal_scores, cal_targets = _sim_id_scores(n_cal)
    test_id_scores, test_id_targets = _sim_id_scores(n_test_id)
    test_oov_scores = rng.normal(0.0, 0.12, size=(n_test_oov, n_tools))

    pruner = ConformalPruner(
        alpha=0.05,
        alpha_oov=0.05,
        score_mode=score_mode,
        oov_mode="hybrid_z_max",
        stratify_by_spread=stratify,
    )
    pruner.fit_calibration(cal_scores, cal_targets)

    # Check empirical joint zero-miss coverage on ID test
    covered = 0
    false_abstains = 0
    sizes = []
    for i in range(n_test_id):
        dec = pruner.predict(test_id_scores[i])
        if dec.abstained:
            false_abstains += 1
        else:
            sizes.append(len(dec.candidate_indices))
            if all(t in dec.candidate_indices for t in test_id_targets[i]):
                covered += 1

    oov_rejected = sum(1 for i in range(n_test_oov) if pruner.predict(test_oov_scores[i]).abstained)

    assert covered / n_test_id >= 0.88
    assert false_abstains / n_test_id <= 0.10
    assert oov_rejected / n_test_oov >= 0.95
    assert float(np.mean(sizes)) < 12.0


def test_conformal_pruner_small_cal_full_catalog_fallback() -> None:
    """When calibration set is too small for requested alpha, pruner emits full catalog instead of under-covering."""
    rng = np.random.default_rng(5)
    cal_scores = rng.normal(0.0, 0.1, size=(10, 20))
    for i in range(10):
        cal_scores[i, i] = 0.9
    pruner = ConformalPruner(alpha=0.05, alpha_oov=0.05)  # ceil(0.95 * 11) = 11 > 10 -> +inf
    pruner.fit_calibration(cal_scores, [[i] for i in range(10)])

    assert math.isinf(pruner.q_prune_)
    query_scores = rng.normal(0.0, 0.1, size=20)
    query_scores[3] = 0.92
    dec = pruner.predict(query_scores)
    assert not dec.abstained
    assert dec.reason == "full_catalog_fallback"
    assert len(dec.candidate_indices) == 20
