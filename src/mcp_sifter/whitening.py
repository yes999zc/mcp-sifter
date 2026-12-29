"""Closed-form Online Ridge Whitening, Centering-Only baseline, and crowding diagnostics.

Implements:
  - Closed-form Ledoit-Wolf (2004) covariance shrinkage estimator.
  - Exact `center_only=True` limit (`lambda -> inf`, `P = I`): `(x - mu)` L2 cosine,
    isolating mean centering from spectral covariance whitening in ablations.
  - Parameter-free `fit_calibrated` selecting `lambda*` strictly on `train` via
    symmetric multi-target Mean Reciprocal Rank (`MRR`) over all `N` catalog tools
    (zero hardcoded `Top-K` thresholds or blending weights; supports Multi-View MaxSim).
  - Exact ridge-whitened cosine geometry via `P = (Sigma + lambda * I)^{-1}` and
    `O(d^2)` online rank-1 Sherman-Morrison catalog add/remove updates.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np

from .denoiser import CrowdingMetrics


def compute_crowding_metrics(embeddings: np.ndarray) -> CrowdingMetrics:
    """Measure cosine crowding and spectral anisotropy of an `(N, d)` embedding matrix."""
    x = np.asarray(embeddings, dtype=np.float64)
    n = x.shape[0]
    if n < 2:
        return CrowdingMetrics(0.0, 0.0, 0.0, 1.0, 1.0)

    norms = np.linalg.norm(x, axis=1, keepdims=True)
    xu = x / np.maximum(norms, 1e-12)
    sim = xu @ xu.T

    mask = ~np.eye(n, dtype=np.bool_)
    mean_pair = float(np.mean(sim[mask]))

    sim_no_self = sim.copy()
    np.fill_diagonal(sim_no_self, -np.inf)
    k = min(5, n - 1)
    top_k_vals = np.partition(sim_no_self, -k, axis=1)[:, -k:]
    mean_top5 = float(np.mean(top_k_vals))
    top1_vals = np.max(sim_no_self, axis=1)
    p95_top1 = float(np.percentile(top1_vals, 95))

    centered = xu - np.mean(xu, axis=0, keepdims=True)
    cov = (centered.T @ centered) / max(n, 1)
    cov = 0.5 * (cov + cov.T)
    eigvals = np.maximum(np.linalg.eigvalsh(cov), 0.0)
    total_var = float(np.sum(eigvals))
    if total_var <= 1e-15:
        top1_ratio = 1.0
        eff_rank = 1.0
    else:
        probs = eigvals / total_var
        top1_ratio = float(np.max(probs))
        nz = probs[probs > 1e-15]
        entropy = float(-np.sum(nz * np.log(nz)))
        eff_rank = float(math.exp(entropy))

    return CrowdingMetrics(
        mean_pairwise_cosine=mean_pair,
        mean_top5_neighbor_cosine=mean_top5,
        p95_top1_neighbor_cosine=p95_top1,
        top1_variance_ratio=top1_ratio,
        effective_rank=eff_rank,
    )


def ledoit_wolf_shrinkage(centered: np.ndarray) -> tuple[float, float, float]:
    """Closed-form Ledoit-Wolf (2004) analytical shrinkage toward isotropic covariance.

    Returns `(shrinkage_alpha, ridge_lambda, mean_variance)`.
    """
    z = np.asarray(centered, dtype=np.float64)
    n, d = z.shape
    if n < 2 or d == 0:
        return 0.5, 1.0, 1.0

    cov = (z.T @ z) / n
    mean_var = float(np.trace(cov) / d)
    if mean_var <= 1e-15:
        return 0.5, 1e-6, 1e-6

    cov_frob_sq = float(np.sum(cov * cov))
    delta_sq = max(cov_frob_sq - d * (mean_var**2), 1e-15)

    row_norm_sq = np.sum(z * z, axis=1)
    beta_sq = float(np.sum(row_norm_sq * row_norm_sq) / (n * n) - cov_frob_sq / n)
    beta_sq = max(beta_sq, 0.0)

    alpha = min(max(beta_sq / delta_sq, 1e-4), 0.995)
    ridge_lambda = (alpha / (1.0 - alpha)) * mean_var
    return float(alpha), float(ridge_lambda), float(mean_var)


def symmetric_multi_target_mrr(
    score_matrix: np.ndarray,
    target_sets: Sequence[Sequence[int]],
) -> float:
    """Parameter-free Mean Reciprocal Rank across all `N` tools for `|Y_i| >= 1`.

    For each query `i`, computes `(1 / |Y_i|) * sum_{t in Y_i} 1 / rank(q_i, t)`,
    where `rank(q_i, t) = 1 + #{j != t : s(q_i, j) >= s(q_i, t)}` (conservative tie-break).
    Requires zero `Top-K` cutoff or arbitrary metric blending weights.
    """
    scores = np.asarray(score_matrix, dtype=np.float64)
    n_q = len(target_sets)
    if n_q == 0 or scores.size == 0:
        return 0.0

    total = 0.0
    for i, tgts in enumerate(target_sets):
        if not tgts:
            continue
        row = scores[i]
        acc = 0.0
        for t in tgts:
            st = float(row[t])
            # Conservative rank: count items strictly greater + ties other than t
            ge_count = int(np.sum(row >= st))
            rank = max(1, ge_count)
            acc += 1.0 / float(rank)
        total += acc / float(len(tgts))
    return total / float(n_q)


class OnlineRidgeWhitener:
    """Closed-form Online Ridge Whitener with exact rank-1 Sherman-Morrison updates.

    Supports `center_only=True` (the exact `lambda -> +inf`, `P = I` isotropic limit)
    for clean single-factor ablations separating mean centering from spectral whitening.
    """

    def __init__(
        self,
        *,
        ridge_lambda: float | None = None,
        shrinkage_scale: float = 1.0,
        center: bool = True,
        center_only: bool = False,
        eps: float = 1e-12,
    ) -> None:
        self.ridge_lambda = ridge_lambda
        self.shrinkage_scale = float(shrinkage_scale)
        self.center = bool(center)
        self.center_only = bool(center_only)
        self.eps = float(eps)

        self.n_samples_: int = 0
        self.dim_: int = 0
        self.mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.shrinkage_alpha_: float = 0.0
        self.lambda_: float = 0.0
        self.gamma_: float = 0.0
        self.inv_scatter_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._whitening_matrix: np.ndarray | None = None
        self._fitted = False

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    def fit(self, embeddings: np.ndarray) -> "OnlineRidgeWhitener":
        """Fit covariance precision matrix using closed-form shrinkage (or centering-only)."""
        x = np.asarray(embeddings, dtype=np.float64)
        if x.ndim != 2 or x.shape[0] < 2:
            raise ValueError("OnlineRidgeWhitener requires a 2D array with at least 2 samples.")

        n, d = x.shape
        self.n_samples_ = n
        self.dim_ = d
        self.mean_ = np.mean(x, axis=0) if self.center else np.zeros(d, dtype=np.float64)
        z = x - self.mean_[None, :]

        if self.center_only:
            self.shrinkage_alpha_ = 1.0
            self.lambda_ = float("inf")
            self.gamma_ = float("inf")
            self.inv_scatter_ = np.eye(d, dtype=np.float64)
            self._whitening_matrix = np.eye(d, dtype=np.float64)
            self._fitted = True
            return self

        if self.ridge_lambda is None:
            alpha, lw_lam, _ = ledoit_wolf_shrinkage(z)
            self.shrinkage_alpha_ = alpha
            self.lambda_ = max(lw_lam * self.shrinkage_scale, self.eps)
        else:
            self.shrinkage_alpha_ = 0.0
            self.lambda_ = max(float(self.ridge_lambda) * self.shrinkage_scale, self.eps)

        self.gamma_ = float(n) * self.lambda_
        scatter = z.T @ z
        scatter = 0.5 * (scatter + scatter.T)
        reg_scatter = scatter + self.gamma_ * np.eye(d, dtype=np.float64)

        eigvals, eigvecs = np.linalg.eigh(reg_scatter)
        eigvals = np.maximum(eigvals, self.eps)
        self.inv_scatter_ = (eigvecs / eigvals[None, :]) @ eigvecs.T
        self.inv_scatter_ = 0.5 * (self.inv_scatter_ + self.inv_scatter_.T)

        inv_sqrt = np.sqrt(float(n) / eigvals)
        self._whitening_matrix = (eigvecs * inv_sqrt[None, :]) @ eigvecs.T
        self._fitted = True
        return self

    @classmethod
    def fit_calibrated(
        cls,
        doc_embeddings: np.ndarray,
        train_query_embeddings: np.ndarray,
        train_target_sets: Sequence[Sequence[int]],
        *,
        center: bool = True,
        view_embeddings: np.ndarray | None = None,
        view_tool_idxs: np.ndarray | None = None,
        log10_grid_exponents: tuple[float, ...] = (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0),
    ) -> "OnlineRidgeWhitener":
        """Fit `OnlineRidgeWhitener` selecting `lambda*` strictly on `train` via full-catalog MRR.

        Evaluates closed-form Ledoit-Wolf shrinkage alongside a regular half-decade log10 grid
        `10^e * mean_var` (`mean_var = trace(Sigma) / d`) on the `train` split ONLY (zero
        `cal`/`test` access, zero `Top-K` cutoff or blending weights). When multi-view embeddings
        are provided, evaluates candidate `lambda` values under the exact Multi-View MaxSim rule.
        """
        x = np.asarray(doc_embeddings, dtype=np.float64)
        q = np.asarray(train_query_embeddings, dtype=np.float64)
        n, d = x.shape
        mu = np.mean(x, axis=0) if center else np.zeros(d, dtype=np.float64)
        z = x - mu[None, :]
        _, lw_lam, mean_var = ledoit_wolf_shrinkage(z)

        candidates: list[float] = [max(lw_lam, 1e-8)]
        for exp_val in log10_grid_exponents:
            candidates.append(max((10.0**float(exp_val)) * mean_var, 1e-8))

        unique_cands: list[float] = []
        for c in candidates:
            if not any(abs(c - u) / max(u, 1e-12) < 0.05 for u in unique_cands):
                unique_cands.append(c)

        scatter = 0.5 * ((z.T @ z) + (z.T @ z).T)
        eigvals, eigvecs = np.linalg.eigh(scatter)
        eigvals = np.maximum(eigvals, 0.0)
        qc = q - mu[None, :]
        q_proj = qc @ eigvecs  # (Q, d)

        use_mv = (
            view_embeddings is not None
            and view_tool_idxs is not None
            and len(view_tool_idxs) > 0
        )
        if use_mv:
            v_arr = np.asarray(view_embeddings, dtype=np.float64)
            v_idxs = np.asarray(view_tool_idxs, dtype=np.int64)
            v_proj = (v_arr - mu[None, :]) @ eigvecs  # (V, d)
        else:
            v_proj = z @ eigvecs
            v_idxs = np.empty(0, dtype=np.int64)

        best_lam = unique_cands[0]
        best_mrr = -1.0

        for lam in unique_cands:
            gamma = float(n) * lam
            inv_d = 1.0 / np.maximum(eigvals + gamma, 1e-12)
            k_weighted = v_proj * inv_d[None, :]
            k_norms = np.sqrt(np.maximum(np.sum(k_weighted * v_proj, axis=1), 1e-12))
            q_norms = np.sqrt(np.maximum(np.sum((q_proj * inv_d[None, :]) * q_proj, axis=1), 1e-12))
            raw_scores = (q_proj @ k_weighted.T) / (q_norms[:, None] * k_norms[None, :])

            if use_mv:
                tool_scores = np.full((q.shape[0], n), -np.inf, dtype=np.float64)
                np.maximum.at(tool_scores, (slice(None), v_idxs), raw_scores)
            else:
                tool_scores = raw_scores

            mrr = symmetric_multi_target_mrr(tool_scores, train_target_sets)
            if mrr > best_mrr + 1e-12:
                best_mrr = mrr
                best_lam = lam

        return cls(ridge_lambda=best_lam, center=center).fit(x)

    def add_vector(self, vector: np.ndarray) -> None:
        """Exact O(d^2) online rank-1 Sherman-Morrison update when adding a primary tool vector."""
        if not self._fitted:
            raise RuntimeError("OnlineRidgeWhitener must be fitted before online updates.")
        x = np.asarray(vector, dtype=np.float64).reshape(self.dim_)
        n = self.n_samples_

        if self.center:
            delta = x - self.mean_
            self.mean_ = self.mean_ + delta / float(n + 1)
            u = math.sqrt(float(n) / float(n + 1)) * delta
        else:
            u = x

        if self.center_only:
            self.n_samples_ = n + 1
            return

        pu = self.inv_scatter_ @ u
        denom = 1.0 + float(np.dot(u, pu))
        if denom <= self.eps:
            raise ArithmeticError("Sherman-Morrison update encountered non-positive denominator.")
        self.inv_scatter_ = self.inv_scatter_ - np.outer(pu, pu) / denom
        self.inv_scatter_ = 0.5 * (self.inv_scatter_ + self.inv_scatter_.T)
        self.n_samples_ = n + 1
        self.lambda_ = self.gamma_ / float(self.n_samples_)
        self._whitening_matrix = None

    def remove_vector(self, vector: np.ndarray) -> None:
        """Exact O(d^2) online rank-1 Sherman-Morrison downdate when removing a primary tool vector."""
        if not self._fitted:
            raise RuntimeError("OnlineRidgeWhitener must be fitted before online updates.")
        if self.n_samples_ <= 2:
            raise ValueError("Cannot remove vector when fewer than 3 samples remain.")
        x = np.asarray(vector, dtype=np.float64).reshape(self.dim_)
        n = self.n_samples_

        if self.center:
            delta = x - self.mean_
            self.mean_ = self.mean_ - delta / float(n - 1)
            u = math.sqrt(float(n) / float(n - 1)) * delta
        else:
            u = x

        if self.center_only:
            self.n_samples_ = n - 1
            return

        pu = self.inv_scatter_ @ u
        denom = 1.0 - float(np.dot(u, pu))
        if denom <= 1e-9:
            raise ArithmeticError("Sherman-Morrison downdate denominator became ill-conditioned.")
        self.inv_scatter_ = self.inv_scatter_ + np.outer(pu, pu) / denom
        self.inv_scatter_ = 0.5 * (self.inv_scatter_ + self.inv_scatter_.T)
        self.n_samples_ = n - 1
        self.lambda_ = self.gamma_ / float(self.n_samples_)
        self._whitening_matrix = None

    def _ensure_whitening_matrix(self) -> np.ndarray:
        if self._whitening_matrix is None:
            if self.center_only:
                self._whitening_matrix = np.eye(self.dim_, dtype=np.float64)
            else:
                eigvals, eigvecs = np.linalg.eigh(self.inv_scatter_)
                eigvals = np.maximum(eigvals, self.eps)
                scale = np.sqrt(float(self.n_samples_) * eigvals)
                self._whitening_matrix = (eigvecs * scale[None, :]) @ eigvecs.T
        return self._whitening_matrix

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Map vectors into the L2-normalized ridge-whitened (or centered) space."""
        if not self._fitted:
            raise RuntimeError("OnlineRidgeWhitener must be fitted before transforming.")
        x = np.asarray(embeddings, dtype=np.float64)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        centered = x - self.mean_[None, :]
        if self.center_only:
            whitened = centered
        else:
            w = self._ensure_whitening_matrix()
            whitened = centered @ w.T
        norms = np.linalg.norm(whitened, axis=1, keepdims=True)
        out = whitened / np.maximum(norms, self.eps)
        return out[0] if single else out

    def score(self, queries: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Compute exact whitened (or centered) cosine similarities `(Q, N)`."""
        if not self._fitted:
            raise RuntimeError("OnlineRidgeWhitener must be fitted before scoring.")
        q = np.asarray(queries, dtype=np.float64)
        k = np.asarray(keys, dtype=np.float64)
        if q.ndim == 1:
            q = q[None, :]
        if k.ndim == 1:
            k = k[None, :]

        qc = q - self.mean_[None, :]
        kc = k - self.mean_[None, :]

        if self.center_only:
            q_norms = np.maximum(np.linalg.norm(qc, axis=1, keepdims=True), self.eps)
            k_norms = np.maximum(np.linalg.norm(kc, axis=1, keepdims=True), self.eps)
            return (qc / q_norms) @ (kc / k_norms).T

        kp = kc @ self.inv_scatter_
        qp = qc @ self.inv_scatter_

        k_norms = np.sqrt(np.maximum(np.sum(kp * kc, axis=1), self.eps))
        q_norms = np.sqrt(np.maximum(np.sum(qp * qc, axis=1), self.eps))

        dots = qp @ kc.T
        return dots / (q_norms[:, None] * k_norms[None, :])

    def score_multi_view(
        self,
        queries: np.ndarray,
        view_embeddings: np.ndarray,
        view_tool_idxs: np.ndarray,
        n_tools: int,
    ) -> np.ndarray:
        """Compute exact whitened Multi-View MaxSim `(Q, n_tools)` over `(V, d)` view matrix."""
        if not self._fitted:
            raise RuntimeError("OnlineRidgeWhitener must be fitted before scoring.")
        raw = self.score(queries, view_embeddings)  # (Q, V)
        v_idxs = np.asarray(view_tool_idxs, dtype=np.int64)
        out = np.full((raw.shape[0], int(n_tools)), -np.inf, dtype=np.float64)
        np.maximum.at(out, (slice(None), v_idxs), raw)
        return out
