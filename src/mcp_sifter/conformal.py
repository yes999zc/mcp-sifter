"""Finite-sample split Conformal Pruning, Boole multi-clause union, and ID-calibrated OOV gate."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from scipy.stats import beta as beta_dist


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Exact finite-sample split conformal quantile: ceil((1-alpha)*(n+1))-th order stat.

    Returns `+inf` when `n == 0` or `ceil((1-alpha)*(n+1)) > n`, implementing the
    exact extended-real fallback so finite-sample coverage never silently under-covers.
    """
    arr = np.asarray(scores, dtype=np.float64).ravel()
    n = arr.size
    if n == 0:
        return float("inf")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly in (0, 1), got {alpha}.")
    k_idx = int(math.ceil((1.0 - alpha) * (n + 1)))
    if k_idx > n:
        return float("inf")
    k_idx = max(1, k_idx)
    sorted_s = np.sort(arr)
    return float(sorted_s[k_idx - 1])


def beta_coverage_lower_bound(n_cal: int, alpha: float, delta: float = 0.05) -> float:
    """Vovk (2012) exact training-conditional Beta lower bound at confidence `1 - delta`."""
    if n_cal <= 0:
        return 0.0
    ell = int(math.floor(alpha * (n_cal + 1)))
    if ell <= 0:
        return 1.0
    if ell >= n_cal + 1:
        return 0.0
    return float(beta_dist.ppf(delta, n_cal + 1 - ell, ell))


def build_composite_rerank_scores(
    stage1_scores: np.ndarray,
    top_indices: np.ndarray,
    rerank_logits: np.ndarray,
) -> np.ndarray:
    """Order-preserving parameter-free composite score combining Stage 1 and Stage 1.5 logits.

    For `j in T_M(q)`, `s_tilde(q, j) = ell(q, j)`.
    For `j not in T_M(q)`, `s_tilde(q, j) = min_{u in T_M(q)} ell(q, u) - 1.0 + (s1_norm(q, j) - 1.0)`,
    where `s1_norm(q, j) in [-1, 1]` is Stage-1 normalized similarity.
    Every non-reranked tool sits strictly below all reranked Top-M tools while preserving
    exact Stage-1 strict ordering in the rare tail (eliminating `-inf` ties and 1,010-tool blowups).
    """
    s1 = np.asarray(stage1_scores, dtype=np.float64)
    single = s1.ndim == 1
    if single:
        s1 = s1[None, :]
        top_idx_2d = np.asarray(top_indices, dtype=np.int64)[None, :]
        logits_2d = np.asarray(rerank_logits, dtype=np.float64)[None, :]
    else:
        top_idx_2d = np.asarray(top_indices, dtype=np.int64)
        logits_2d = np.asarray(rerank_logits, dtype=np.float64)

    n_q, n_tools = s1.shape
    if n_tools == 0:
        return s1[0] if single else s1.copy()

    # Bounded monotone map of Stage-1 scores into (-1, 1) even if blended with BM25
    s1_max = np.max(np.abs(s1), axis=1, keepdims=True)
    scale = np.maximum(s1_max, 1.0)
    s1_bounded = np.clip(s1 / scale, -1.0, 1.0)

    if logits_2d.shape[1] == 0:
        return s1_bounded[0] if single else s1_bounded

    min_logit = np.min(logits_2d, axis=1, keepdims=True)  # (Q, 1)
    # Tail sits strictly below min_logit by > max intra-Top-M log-odds span (25.0) while
    # preserving exact strict Stage-1 ordering in [min_logit - 27.0, min_logit - 25.0].
    composite = min_logit - 25.0 + (s1_bounded - 1.0)
    row_arange = np.arange(n_q, dtype=np.int64)[:, None]
    composite[row_arange, top_idx_2d] = logits_2d
    return composite[0] if single else composite


@dataclass(frozen=True)
class PruneDecision:
    """Output of conformal pruning + OOV gate for a single or multi-clause query."""

    candidate_indices: list[int]
    candidate_scores: list[float]
    abstained: bool
    reason: str
    top1_score: float
    oov_nonconformity: float
    oov_threshold: float
    prune_threshold: float
    stratum: int = 0
    clause_count: int = 1


class ConformalPruner:
    """Split-conformal adaptive tool set pruner with Boole multi-clause union & OOV gate.

    Supports both:
      - Direct parameter-free log-odds conformal pruning (`score_mode="similarity"`,
        `oov_mode="max_score"`) for Stage 1.5 Cross-Encoder logits (`0` magic constants
        beyond user-specified `alpha` and `alpha_oov`), and
      - Standardized bi-encoder modes (`neg_z`, `hybrid_z_max`, optional Mondrian spread)
        for pure Stage-1 vector routing.
      - Exact Boole union-bound multi-clause pruning (`predict_multi_clause`): when a
        compound query splits into `k >= 2` clauses, each clause prunes at `alpha / k`
        (without forced `argmax` on empty clause masks) while the OOV gate is evaluated
        once at query level (`min_l r_oov(c_l) > q_oov(alpha_oov)`), preserving both
        `>= 1 - alpha` joint multi-tool coverage and multi-verb OOV rejection.
    """

    VALID_SCORE_MODES = ("neg_z", "z_margin", "margin", "similarity", "aps")
    VALID_OOV_MODES = ("max_score", "top1_zscore", "hybrid_z_max")

    def __init__(
        self,
        *,
        alpha: float = 0.05,
        alpha_oov: float = 0.05,
        score_mode: str = "neg_z",
        oov_mode: str = "hybrid_z_max",
        stratify_by_spread: bool = False,
        spread_threshold: float = 0.65,
        aps_temperature: float = 0.10,
        max_candidates: int | None = None,
        eps: float = 1e-12,
    ) -> None:
        if score_mode not in self.VALID_SCORE_MODES:
            raise ValueError(f"Unsupported score_mode {score_mode!r}; expected one of {self.VALID_SCORE_MODES}.")
        if oov_mode not in self.VALID_OOV_MODES:
            raise ValueError(f"Unsupported oov_mode {oov_mode!r}; expected one of {self.VALID_OOV_MODES}.")
        self.alpha = float(alpha)
        self.alpha_oov = float(alpha_oov)
        self.score_mode = score_mode
        self.oov_mode = oov_mode
        self.stratify_by_spread = bool(stratify_by_spread)
        self.spread_threshold = float(spread_threshold)
        self.aps_temperature = float(aps_temperature)
        self.max_candidates = max_candidates
        self.eps = float(eps)

        self.q_prune_: float = float("inf")
        self.q_prune_by_stratum_: dict[int, float] = {}
        self.stratum_counts_: dict[int, int] = {}
        self.mondrian_active_: bool = False
        self.q_oov_: float = float("inf")
        self.q_oov_max_: float = float("inf")
        self.q_oov_z_: float = float("inf")
        self.n_cal_: int = 0
        self.beta_lower_95_: float = 0.0
        self.cal_nonconf_scores_: np.ndarray = np.empty(0, dtype=np.float64)
        self.cal_nonconf_by_stratum_: dict[int, np.ndarray] = {}
        self.cal_oov_max_scores_: np.ndarray = np.empty(0, dtype=np.float64)
        self.cal_oov_z_scores_: np.ndarray = np.empty(0, dtype=np.float64)
        self._calibrated = False

    @property
    def is_calibrated(self) -> bool:
        return self._calibrated

    @staticmethod
    def _finite_stats(s: np.ndarray, eps: float) -> tuple[float, float]:
        finite = s[np.isfinite(s)]
        if finite.size == 0:
            return 0.0, 0.0
        return float(np.mean(finite)), float(np.std(finite))

    def observable_stratum(self, scores_row: np.ndarray) -> int:
        """Test-time observable Mondrian group `G(s) in {0, 1}` (zero label access)."""
        s = np.asarray(scores_row, dtype=np.float64).ravel()
        finite = s[np.isfinite(s)]
        if finite.size < 2:
            return 0
        mean, std = float(np.mean(finite)), float(np.std(finite))
        if std <= self.eps:
            return 1
        top2 = np.partition(finite, -2)[-2:]
        z_hi = (float(np.max(top2)) - mean) / std
        z_lo = (float(np.min(top2)) - mean) / std
        if z_hi <= self.eps:
            return 1
        return 1 if (z_lo / z_hi) >= self.spread_threshold else 0

    def tool_nonconformity(self, scores_row: np.ndarray) -> np.ndarray:
        """Compute per-tool nonconformity vector `r(q, .)` (lower = more plausible)."""
        s = np.asarray(scores_row, dtype=np.float64).ravel()
        if s.size == 0:
            return s

        if self.score_mode == "similarity":
            return -s

        if self.score_mode == "margin":
            finite = s[np.isfinite(s)]
            if finite.size == 0:
                return np.full_like(s, np.inf)
            return float(np.max(finite)) - s

        mean, std = self._finite_stats(s, self.eps)
        if self.score_mode == "neg_z":
            if std <= self.eps:
                return np.where(np.isfinite(s), 0.0, np.inf)
            return -((s - mean) / std)

        if self.score_mode == "z_margin":
            if std <= self.eps:
                return np.where(np.isfinite(s), 0.0, np.inf)
            z = (s - mean) / std
            z_max = float(np.max(z[np.isfinite(z)]))
            return z_max - z

        # APS
        finite_mask = np.isfinite(s)
        if not np.any(finite_mask):
            return np.full_like(s, np.inf)
        max_s = float(np.max(s[finite_mask]))
        scaled = np.where(finite_mask, (s - max_s) / max(self.aps_temperature, 1e-6), -np.inf)
        probs = np.where(finite_mask, np.exp(np.clip(scaled, -700.0, 0.0)), 0.0)
        probs /= max(float(np.sum(probs)), self.eps)
        order = np.argsort(probs)[::-1]
        cumsum = np.cumsum(probs[order])
        nonconf = np.empty_like(probs)
        nonconf[order] = cumsum
        nonconf[~finite_mask] = np.inf
        return nonconf

    def oov_scores(self, scores_row: np.ndarray) -> tuple[float, float]:
        """Compute OOV nonconformity signals: `(-max_score, -top1_zscore)` (higher = more OOV)."""
        s = np.asarray(scores_row, dtype=np.float64).ravel()
        finite = s[np.isfinite(s)]
        if finite.size == 0:
            return float("inf"), float("inf")
        max_s = float(np.max(finite))
        mean, std = float(np.mean(finite)), float(np.std(finite))
        z_top1 = (max_s - mean) / max(std, self.eps)
        return -max_s, -z_top1

    def fit_calibration(
        self,
        id_score_matrix: np.ndarray,
        id_target_sets: Sequence[Sequence[int]],
    ) -> "ConformalPruner":
        """Calibrate pruning and OOV abstention quantiles strictly on held-out ID queries."""
        scores = np.asarray(id_score_matrix, dtype=np.float64)
        if scores.ndim != 2:
            raise ValueError("id_score_matrix must be 2D of shape (n_cal, n_tools).")
        n_cal, n_tools = scores.shape
        if n_cal != len(id_target_sets):
            raise ValueError("id_score_matrix rows must match len(id_target_sets).")
        if n_cal == 0:
            raise ValueError("Calibration set cannot be empty.")

        max_target_nonconf = np.empty(n_cal, dtype=np.float64)
        oov_max_nc = np.empty(n_cal, dtype=np.float64)
        oov_z_nc = np.empty(n_cal, dtype=np.float64)
        strata = np.empty(n_cal, dtype=np.int32)

        for i in range(n_cal):
            targets = list(id_target_sets[i])
            if not targets:
                raise ValueError(
                    f"Calibration entry {i} has empty target set; pass ID-only queries to fit_calibration."
                )
            for t in targets:
                if t < 0 or t >= n_tools:
                    raise IndexError(f"Target tool index {t} out of range [0, {n_tools}).")

            row_nc = self.tool_nonconformity(scores[i])
            max_target_nonconf[i] = float(np.max(row_nc[targets]))
            nc_max, nc_z = self.oov_scores(scores[i])
            oov_max_nc[i] = nc_max
            oov_z_nc[i] = nc_z
            strata[i] = self.observable_stratum(scores[i])

        self.n_cal_ = n_cal
        self.cal_nonconf_scores_ = np.sort(max_target_nonconf)
        self.cal_oov_max_scores_ = np.sort(oov_max_nc)
        self.cal_oov_z_scores_ = np.sort(oov_z_nc)
        self.q_prune_ = conformal_quantile(self.cal_nonconf_scores_, self.alpha)
        self.beta_lower_95_ = beta_coverage_lower_bound(n_cal, self.alpha, delta=0.05)

        min_stratum_n = max(10, int(math.ceil(1.0 / self.alpha)))
        n0 = int(np.sum(strata == 0))
        n1 = int(np.sum(strata == 1))
        self.stratum_counts_ = {0: n0, 1: n1}
        if self.stratify_by_spread and n0 >= min_stratum_n and n1 >= min_stratum_n:
            self.mondrian_active_ = True
            self.cal_nonconf_by_stratum_ = {
                0: np.sort(max_target_nonconf[strata == 0]),
                1: np.sort(max_target_nonconf[strata == 1]),
            }
            self.q_prune_by_stratum_ = {
                0: conformal_quantile(self.cal_nonconf_by_stratum_[0], self.alpha),
                1: conformal_quantile(self.cal_nonconf_by_stratum_[1], self.alpha),
            }
        else:
            self.mondrian_active_ = False
            self.cal_nonconf_by_stratum_ = {0: self.cal_nonconf_scores_, 1: self.cal_nonconf_scores_}
            self.q_prune_by_stratum_ = {0: self.q_prune_, 1: self.q_prune_}

        if self.oov_mode == "max_score":
            self.q_oov_max_ = conformal_quantile(oov_max_nc, self.alpha_oov)
            self.q_oov_z_ = float("inf")
            self.q_oov_ = self.q_oov_max_
        elif self.oov_mode == "top1_zscore":
            self.q_oov_max_ = float("inf")
            self.q_oov_z_ = conformal_quantile(oov_z_nc, self.alpha_oov)
            self.q_oov_ = self.q_oov_z_
        else:
            half_alpha = 0.5 * self.alpha_oov
            self.q_oov_max_ = conformal_quantile(oov_max_nc, half_alpha)
            self.q_oov_z_ = conformal_quantile(oov_z_nc, half_alpha)
            self.q_oov_ = self.q_oov_max_

        self._calibrated = True
        return self

    @staticmethod
    def _encode_float(val: float) -> float | str:
        if math.isinf(val):
            return "inf" if val > 0 else "-inf"
        if math.isnan(val):
            return "nan"
        return float(val)

    @staticmethod
    def _decode_float(val: Any) -> float:
        return float(val)

    def to_dict(self) -> dict[str, Any]:
        """Serialize calibrated `ConformalPruner` state to strict RFC-8259 JSON-safe dict."""
        if not self._calibrated:
            raise RuntimeError("Cannot serialize an uncalibrated ConformalPruner.")
        return {
            "schema_version": "1.0.0",
            "calibrated": True,
            "alpha": self.alpha,
            "alpha_oov": self.alpha_oov,
            "score_mode": self.score_mode,
            "oov_mode": self.oov_mode,
            "stratify_by_spread": self.stratify_by_spread,
            "spread_threshold": self.spread_threshold,
            "aps_temperature": self.aps_temperature,
            "max_candidates": self.max_candidates,
            "eps": self.eps,
            "n_cal": self.n_cal_,
            "beta_lower_95": self._encode_float(self.beta_lower_95_),
            "mondrian_active": self.mondrian_active_,
            "q_prune": self._encode_float(self.q_prune_),
            "q_prune_by_stratum": {
                str(k): self._encode_float(v) for k, v in sorted(self.q_prune_by_stratum_.items())
            },
            "stratum_counts": {str(k): int(v) for k, v in sorted(self.stratum_counts_.items())},
            "q_oov": self._encode_float(self.q_oov_),
            "q_oov_max": self._encode_float(self.q_oov_max_),
            "q_oov_z": self._encode_float(self.q_oov_z_),
            "cal_nonconf_scores": [self._encode_float(float(x)) for x in self.cal_nonconf_scores_],
            "cal_nonconf_by_stratum": {
                str(k): [self._encode_float(float(x)) for x in arr]
                for k, arr in sorted(self.cal_nonconf_by_stratum_.items())
            },
            "cal_oov_max_scores": [self._encode_float(float(x)) for x in self.cal_oov_max_scores_],
            "cal_oov_z_scores": [self._encode_float(float(x)) for x in self.cal_oov_z_scores_],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        alpha: float | None = None,
        alpha_oov: float | None = None,
    ) -> "ConformalPruner":
        """Restore a calibrated `ConformalPruner` (optionally overriding `alpha` / `alpha_oov`)."""
        if not data.get("calibrated", False):
            raise ValueError("Calibration JSON payload does not represent a calibrated ConformalPruner.")
        saved_alpha = float(data["alpha"])
        saved_alpha_oov = float(data["alpha_oov"])
        eff_alpha = float(alpha) if alpha is not None else saved_alpha
        eff_alpha_oov = float(alpha_oov) if alpha_oov is not None else saved_alpha_oov

        pruner = cls(
            alpha=eff_alpha,
            alpha_oov=eff_alpha_oov,
            score_mode=str(data["score_mode"]),
            oov_mode=str(data["oov_mode"]),
            stratify_by_spread=bool(data.get("stratify_by_spread", False)),
            spread_threshold=float(data.get("spread_threshold", 0.65)),
            aps_temperature=float(data.get("aps_temperature", 0.10)),
            max_candidates=int(data["max_candidates"]) if data.get("max_candidates") is not None else None,
            eps=float(data.get("eps", 1e-12)),
        )
        pruner.n_cal_ = int(data["n_cal"])
        pruner.cal_nonconf_scores_ = np.asarray(
            [cls._decode_float(x) for x in data.get("cal_nonconf_scores", [])], dtype=np.float64
        )
        raw_strata = data.get("cal_nonconf_by_stratum", {})
        pruner.cal_nonconf_by_stratum_ = {
            int(k): np.asarray([cls._decode_float(x) for x in arr], dtype=np.float64)
            for k, arr in raw_strata.items()
        } or {0: pruner.cal_nonconf_scores_, 1: pruner.cal_nonconf_scores_}
        pruner.cal_oov_max_scores_ = np.asarray(
            [cls._decode_float(x) for x in data.get("cal_oov_max_scores", [])], dtype=np.float64
        )
        pruner.cal_oov_z_scores_ = np.asarray(
            [cls._decode_float(x) for x in data.get("cal_oov_z_scores", [])], dtype=np.float64
        )
        pruner.stratum_counts_ = {
            int(k): int(v) for k, v in data.get("stratum_counts", {"0": pruner.n_cal_, "1": 0}).items()
        }
        pruner.mondrian_active_ = bool(data.get("mondrian_active", False))

        # Recompute exact quantiles if alpha/alpha_oov override differs and raw order stats are present
        if abs(eff_alpha - saved_alpha) > 1e-12 and pruner.cal_nonconf_scores_.size > 0:
            pruner.q_prune_ = conformal_quantile(pruner.cal_nonconf_scores_, eff_alpha)
            pruner.beta_lower_95_ = beta_coverage_lower_bound(pruner.n_cal_, eff_alpha, delta=0.05)
            min_stratum_n = max(10, int(math.ceil(1.0 / eff_alpha)))
            n0 = pruner.stratum_counts_.get(0, 0)
            n1 = pruner.stratum_counts_.get(1, 0)
            if pruner.stratify_by_spread and n0 >= min_stratum_n and n1 >= min_stratum_n:
                pruner.mondrian_active_ = True
                pruner.q_prune_by_stratum_ = {
                    0: conformal_quantile(pruner.cal_nonconf_by_stratum_[0], eff_alpha),
                    1: conformal_quantile(pruner.cal_nonconf_by_stratum_[1], eff_alpha),
                }
            else:
                pruner.mondrian_active_ = False
                pruner.q_prune_by_stratum_ = {0: pruner.q_prune_, 1: pruner.q_prune_}
        else:
            pruner.q_prune_ = cls._decode_float(data["q_prune"])
            pruner.beta_lower_95_ = cls._decode_float(data.get("beta_lower_95", 0.0))
            pruner.q_prune_by_stratum_ = {
                int(k): cls._decode_float(v)
                for k, v in data.get("q_prune_by_stratum", {"0": data["q_prune"], "1": data["q_prune"]}).items()
            }

        if (
            abs(eff_alpha_oov - saved_alpha_oov) > 1e-12
            and pruner.cal_oov_max_scores_.size > 0
        ):
            if pruner.oov_mode == "max_score":
                pruner.q_oov_max_ = conformal_quantile(pruner.cal_oov_max_scores_, eff_alpha_oov)
                pruner.q_oov_z_ = float("inf")
                pruner.q_oov_ = pruner.q_oov_max_
            elif pruner.oov_mode == "top1_zscore":
                pruner.q_oov_max_ = float("inf")
                pruner.q_oov_z_ = conformal_quantile(pruner.cal_oov_z_scores_, eff_alpha_oov)
                pruner.q_oov_ = pruner.q_oov_z_
            else:
                half_a = 0.5 * eff_alpha_oov
                pruner.q_oov_max_ = conformal_quantile(pruner.cal_oov_max_scores_, half_a)
                pruner.q_oov_z_ = conformal_quantile(pruner.cal_oov_z_scores_, half_a)
                pruner.q_oov_ = pruner.q_oov_max_
        else:
            pruner.q_oov_ = cls._decode_float(data["q_oov"])
            pruner.q_oov_max_ = cls._decode_float(data["q_oov_max"])
            pruner.q_oov_z_ = cls._decode_float(data["q_oov_z"])

        pruner._calibrated = True
        return pruner

    def _prune_threshold_for(self, stratum: int, alpha_eff: float) -> float:
        if abs(alpha_eff - self.alpha) <= 1e-12:
            return self.q_prune_by_stratum_.get(stratum, self.q_prune_)
        arr = self.cal_nonconf_by_stratum_.get(stratum, self.cal_nonconf_scores_)
        if self.mondrian_active_ and int(math.ceil((1.0 - alpha_eff) * (arr.size + 1))) <= arr.size:
            return conformal_quantile(arr, alpha_eff)
        # Fall back to full-calibration array when a sub-stratum is smaller than 1/alpha_eff
        return conformal_quantile(self.cal_nonconf_scores_, alpha_eff)

    def _check_oov_row(self, s: np.ndarray) -> tuple[bool, float, float]:
        nc_max, nc_z = self.oov_scores(s)
        oov_nc_val = nc_max
        oov_thr = self.q_oov_
        if self.oov_mode == "max_score":
            abstain = nc_max > self.q_oov_max_
        elif self.oov_mode == "top1_zscore":
            oov_nc_val = nc_z
            oov_thr = self.q_oov_z_
            abstain = nc_z > self.q_oov_z_
        else:
            abstain = (nc_max > self.q_oov_max_) or (nc_z > self.q_oov_z_)
            if nc_z > self.q_oov_z_ and not (nc_max > self.q_oov_max_):
                oov_nc_val = nc_z
                oov_thr = self.q_oov_z_
        return abstain, oov_nc_val, oov_thr

    def _prune_indices_without_oov(
        self,
        s: np.ndarray,
        *,
        alpha_eff: float,
        allow_singleton_fallback: bool,
    ) -> tuple[np.ndarray, float, int, str]:
        stratum = self.observable_stratum(s) if self.mondrian_active_ else 0
        q_thr = self._prune_threshold_for(stratum, alpha_eff)
        finite_idxs = np.flatnonzero(np.isfinite(s))
        if finite_idxs.size == 0:
            return np.empty(0, dtype=np.int64), q_thr, stratum, "empty_finite_pool"

        if math.isinf(q_thr) and q_thr > 0:
            chosen = finite_idxs[np.argsort(s[finite_idxs])[::-1]]
            reason = "full_catalog_fallback"
        else:
            row_nc = self.tool_nonconformity(s)
            mask = (row_nc <= q_thr) & np.isfinite(s)
            idxs = np.flatnonzero(mask)
            if idxs.size == 0 and allow_singleton_fallback:
                best_finite = finite_idxs[int(np.argmax(s[finite_idxs]))]
                idxs = np.array([int(best_finite)], dtype=np.int64)
            chosen = idxs[np.argsort(s[idxs])[::-1]] if idxs.size > 0 else np.empty(0, dtype=np.int64)
            reason = "mondrian_conformal_set" if self.mondrian_active_ else "conformal_set"

        if self.max_candidates is not None and chosen.size > self.max_candidates:
            chosen = chosen[: self.max_candidates]
        return chosen, q_thr, stratum, reason

    def predict(self, scores_row: np.ndarray) -> PruneDecision:
        """Emit calibrated compact candidate indices or explicit `ABSTAIN` for a single-clause query."""
        if not self._calibrated:
            raise RuntimeError("ConformalPruner must be calibrated via fit_calibration() first.")
        s = np.asarray(scores_row, dtype=np.float64).ravel()
        if s.size == 0:
            return PruneDecision([], [], True, "empty_catalog", float("-inf"), float("inf"), self.q_oov_, self.q_prune_, 0, 1)

        finite = s[np.isfinite(s)]
        top1_score = float(np.max(finite)) if finite.size > 0 else float("-inf")
        abstain, oov_nc_val, oov_thr = self._check_oov_row(s)
        stratum = self.observable_stratum(s) if self.mondrian_active_ else 0
        q_thr = self.q_prune_by_stratum_.get(stratum, self.q_prune_)

        if abstain:
            return PruneDecision(
                candidate_indices=[],
                candidate_scores=[],
                abstained=True,
                reason="oov_abstain",
                top1_score=top1_score,
                oov_nonconformity=oov_nc_val,
                oov_threshold=oov_thr,
                prune_threshold=q_thr,
                stratum=stratum,
                clause_count=1,
            )

        chosen, q_thr, stratum, reason = self._prune_indices_without_oov(
            s, alpha_eff=self.alpha, allow_singleton_fallback=True
        )
        cand_list = [int(i) for i in chosen.tolist()]
        cand_scores = [float(s[i]) for i in cand_list]
        return PruneDecision(
            candidate_indices=cand_list,
            candidate_scores=cand_scores,
            abstained=len(cand_list) == 0,
            reason=reason if cand_list else "oov_abstain",
            top1_score=top1_score,
            oov_nonconformity=oov_nc_val,
            oov_threshold=oov_thr,
            prune_threshold=q_thr,
            stratum=stratum,
            clause_count=1,
        )

    def predict_multi_clause(self, clause_scores: np.ndarray) -> PruneDecision:
        """Boole union-bound multi-clause conformal pruning decoupled from query-level OOV gate.

        For `k >= 2` clauses:
          1. Query-level OOV gate checks whether ALL `k` clauses fail the unmodified
             `alpha_oov` ID gate (`all(abstain_l for l in 1..k)`). If every clause is OOV,
             abstains immediately (preserving multi-verb OOV rejection!).
          2. Otherwise, each clause `l` prunes at `alpha_clause = alpha / k` WITHOUT
             singleton `argmax` fallback on empty masks and WITHOUT per-clause OOV dropping
             borderline valid targets (`q_oov(alpha_oov) < r <= q_prune(alpha / k)`),
             mathematically preserving `>= 1 - alpha` joint multi-tool coverage.
          3. Merges non-empty clause sets by union, placing each clause's #1 tool first
             so every decomposed sub-intent is prominently represented before remaining
             candidates sorted by `max_l s(c_l, j)`.
        """
        if not self._calibrated:
            raise RuntimeError("ConformalPruner must be calibrated via fit_calibration() first.")
        mat = np.asarray(clause_scores, dtype=np.float64)
        if mat.ndim == 1:
            return self.predict(mat)
        k, n_tools = mat.shape
        if k == 0 or n_tools == 0:
            return PruneDecision([], [], True, "empty_catalog", float("-inf"), float("inf"), self.q_oov_, self.q_prune_, 0, max(k, 1))
        if k == 1:
            return self.predict(mat[0])

        clause_oov = [self._check_oov_row(mat[l]) for l in range(k)]
        finite_all = mat[np.isfinite(mat)]
        top1_global = float(np.max(finite_all)) if finite_all.size > 0 else float("-inf")
        best_oov_idx = min(range(k), key=lambda l: clause_oov[l][1])
        _, best_oov_nc, best_oov_thr = clause_oov[best_oov_idx]

        alpha_clause = max(min(self.alpha / float(k), 0.49), 1e-6)
        q_thr_rep = self._prune_threshold_for(0, alpha_clause)

        # Query-level OOV gate: abstain if EVERY clause fails the ID OOV gate
        if all(item[0] for item in clause_oov):
            return PruneDecision(
                candidate_indices=[],
                candidate_scores=[],
                abstained=True,
                reason="multi_clause_oov_abstain",
                top1_score=top1_global,
                oov_nonconformity=best_oov_nc,
                oov_threshold=best_oov_thr,
                prune_threshold=q_thr_rep,
                stratum=0,
                clause_count=k,
            )

        clause_sets: list[list[int]] = []
        max_scores_across_clauses = np.full(n_tools, -np.inf, dtype=np.float64)
        for l in range(k):
            row = mat[l]
            max_scores_across_clauses = np.maximum(max_scores_across_clauses, row)
            # If an individual sub-clause clearly failed OOV AND has empty mask, skip noise injection
            chosen_l, _, _, _ = self._prune_indices_without_oov(
                row,
                alpha_eff=alpha_clause,
                allow_singleton_fallback=False,
            )
            clause_sets.append([int(x) for x in chosen_l.tolist()])

        # Order union: each non-empty clause's #1 match first (by descending clause peak), then remaining by max score
        ordered_union: list[int] = []
        seen: set[int] = set()
        clause_order = sorted(
            range(k),
            key=lambda l: float(mat[l, clause_sets[l][0]]) if clause_sets[l] else float("-inf"),
            reverse=True,
        )
        for l in clause_order:
            if clause_sets[l]:
                lead = clause_sets[l][0]
                if lead not in seen:
                    seen.add(lead)
                    ordered_union.append(lead)

        remaining: list[int] = []
        for l in clause_order:
            for idx in clause_sets[l][1:]:
                if idx not in seen:
                    seen.add(idx)
                    remaining.append(idx)
        remaining.sort(key=lambda idx: float(max_scores_across_clauses[idx]), reverse=True)
        ordered_union.extend(remaining)

        if not ordered_union:
            return PruneDecision(
                candidate_indices=[],
                candidate_scores=[],
                abstained=True,
                reason="multi_clause_empty_abstain",
                top1_score=top1_global,
                oov_nonconformity=best_oov_nc,
                oov_threshold=best_oov_thr,
                prune_threshold=q_thr_rep,
                stratum=0,
                clause_count=k,
            )

        if self.max_candidates is not None and len(ordered_union) > self.max_candidates:
            ordered_union = ordered_union[: self.max_candidates]

        cand_scores = [float(max_scores_across_clauses[i]) for i in ordered_union]
        return PruneDecision(
            candidate_indices=ordered_union,
            candidate_scores=cand_scores,
            abstained=False,
            reason="multi_clause_conformal_union",
            top1_score=top1_global,
            oov_nonconformity=best_oov_nc,
            oov_threshold=best_oov_thr,
            prune_threshold=q_thr_rep,
            stratum=0,
            clause_count=k,
        )
