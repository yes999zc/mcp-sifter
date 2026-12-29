"""Pure-CPU Phase 1A comparative benchmark runner for `mcp-sifter`.

Evaluates apples-to-apples routing arms on the strictly held-out Catalog-1010 `test` split:
  1. `static_slices_routed`     : Live 5 Catalog-1010 vertical slices (best slice by lexical match)
  2. `static_slices_oracle`     : Upper bound picking whichever of the 5 slices holds most targets
  3. `raw_bm25`                 : Un-denoised catalog + Okapi BM25 (Top-K)
  4. `raw_tfidf_svd`            : Un-denoised catalog + TF-IDF+SVD dense cosine (Top-K)
  5. `denoised_bm25`            : Stage-0 Denoised + Okapi BM25 (Top-K)
  6. `denoised_tfidf_svd`       : Stage-0 Denoised + TF-IDF+SVD dense cosine (Top-K)
  7. `denoised_whitened_topk`   : Stage-0 Denoised + Online Ridge Whitening (closed-form shrinkage, Top-K)
  8. `sieve_conformal`          : Stage-0 Denoised + Online Ridge Whitening + Conformal Pruning & OOV Gate
  9. `sieve_hybrid_conformal`   : Stage-0 Denoised + Hybrid (Whitened SVD + BM25, weight tuned on `train` ONLY)
                                  + Conformal Pruning & OOV Gate

All calibration quantiles are fitted STRICTLY on ID `cal` queries (never OOV, never `test`).
"""

from __future__ import annotations

import gc
import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..catalog import compact_json_chars, estimate_tokens, load_catalog
from ..conformal import ConformalPruner
from ..denoiser import SchemaDenoiser
from ..encoders import BM25Scorer, BaseEncoder, TfidfSvdEncoder
from ..whitening import OnlineRidgeWhitener
from .dataset import BenchmarkExample, BenchmarkSuite, build_catalog1010_benchmark


def peak_rss_mib() -> float:
    """Return current process peak RSS in MiB (macOS reports bytes, Linux reports KiB)."""
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return float(rss) / (1024.0 * 1024.0)
    return float(rss) / 1024.0


@dataclass(frozen=True)
class ArmPrediction:
    """Single-query prediction emitted by a benchmark arm."""

    candidate_names: list[str]
    abstained: bool
    latency_ms: float


def _evaluate_arm(
    arm_name: str,
    examples: Sequence[BenchmarkExample],
    predictions: Sequence[ArmPrediction],
    raw_tool_tokens: Mapping[str, float],
    stage1_tool_tokens: Mapping[str, float],
    full_catalog_raw_tokens: float,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute full Phase 1A metrics over held-out test examples."""
    id_recall_hits: list[float] = []
    id_false_abstains: list[float] = []
    single_recall: list[float] = []
    single_top1: list[float] = []
    cross_recall: list[float] = []
    cross_unsliced_single_recall: list[float] = []
    cross_pair_recall: list[float] = []
    confused_top1: list[float] = []
    confused_recall: list[float] = []
    confused_intra_cluster_top1: list[float] = []
    confused_by_cluster: dict[str, dict[str, list[float]]] = {}
    oov_abstains: list[float] = []

    cand_counts_id: list[int] = []
    cand_counts_all: list[int] = []
    raw_tok_counts_id: list[float] = []
    stage1_tok_counts_id: list[float] = []
    stage1_tok_counts_all: list[float] = []
    latencies_ms: list[float] = []

    for ex, pred in zip(examples, predictions):
        latencies_ms.append(pred.latency_ms)
        cands = pred.candidate_names
        cand_set = set(cands)
        cand_counts_all.append(len(cands))
        raw_tok = sum(raw_tool_tokens.get(n, 0.0) for n in cands)
        s1_tok = sum(stage1_tool_tokens.get(n, 0.0) for n in cands)
        stage1_tok_counts_all.append(s1_tok)

        if ex.scenario == "oov_abstain":
            oov_abstains.append(1.0 if (pred.abstained or len(cands) == 0) else 0.0)
            continue

        targets = ex.target_tools
        all_hit = 1.0 if (not pred.abstained and all(t in cand_set for t in targets)) else 0.0
        top1_hit = 1.0 if (not pred.abstained and cands and cands[0] == targets[0]) else 0.0

        id_recall_hits.append(all_hit)
        id_false_abstains.append(1.0 if pred.abstained else 0.0)
        cand_counts_id.append(len(cands))
        raw_tok_counts_id.append(raw_tok)
        stage1_tok_counts_id.append(s1_tok)

        if ex.scenario == "single_tool":
            single_recall.append(all_hit)
            single_top1.append(top1_hit)
        elif ex.scenario == "cross_slice_unsliced":
            cross_recall.append(all_hit)
            if len(targets) == 1:
                cross_unsliced_single_recall.append(all_hit)
            else:
                cross_pair_recall.append(all_hit)
        elif ex.scenario == "confused_pairs":
            confused_recall.append(all_hit)
            confused_top1.append(top1_hit)
            siblings = set(ex.metadata.get("sibling_tools", []))
            # First candidate appearing from within the sibling cluster
            first_sib = next((c for c in cands if c in siblings), None)
            intra_hit = 1.0 if (not pred.abstained and first_sib == targets[0]) else 0.0
            confused_intra_cluster_top1.append(intra_hit)

            cid = str(ex.metadata.get("cluster_id", "other"))
            bucket = confused_by_cluster.setdefault(cid, {"top1": [], "recall": []})
            bucket["top1"].append(top1_hit)
            bucket["recall"].append(all_hit)

    mean_raw_tok_id = float(np.mean(raw_tok_counts_id)) if raw_tok_counts_id else 0.0
    mean_s1_tok_id = float(np.mean(stage1_tok_counts_id)) if stage1_tok_counts_id else 0.0
    mean_s1_tok_all = float(np.mean(stage1_tok_counts_all)) if stage1_tok_counts_all else 0.0

    def _mean(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    cluster_summary = {
        cid: {
            "count": len(vals["top1"]),
            "top1_hit_rate": round(_mean(vals["top1"]), 4),
            "recall": round(_mean(vals["recall"]), 4),
        }
        for cid, vals in sorted(confused_by_cluster.items())
    }

    res: dict[str, Any] = {
        "arm": arm_name,
        "id_zero_miss_recall": round(_mean(id_recall_hits), 4),
        "single_tool_recall": round(_mean(single_recall), 4),
        "single_tool_top1": round(_mean(single_top1), 4),
        "cross_slice_unsliced_zero_miss_recall": round(_mean(cross_recall), 4),
        "unsliced_single_recall": round(_mean(cross_unsliced_single_recall), 4),
        "cross_pair_joint_recall": round(_mean(cross_pair_recall), 4),
        "confused_pairs_top1_hit_rate": round(_mean(confused_top1), 4),
        "confused_pairs_recall": round(_mean(confused_recall), 4),
        "confused_pairs_intra_cluster_top1": round(_mean(confused_intra_cluster_top1), 4),
        "confused_pairs_by_cluster": cluster_summary,
        "oov_abstention_rate": round(_mean(oov_abstains), 4),
        "id_false_abstention_rate": round(_mean(id_false_abstains), 4),
        "mean_candidates_id": round(float(np.mean(cand_counts_id)) if cand_counts_id else 0.0, 2),
        "median_candidates_id": round(float(np.median(cand_counts_id)) if cand_counts_id else 0.0, 2),
        "p95_candidates_id": round(float(np.percentile(cand_counts_id, 95)) if cand_counts_id else 0.0, 2),
        "mean_candidates_all": round(float(np.mean(cand_counts_all)) if cand_counts_all else 0.0, 2),
        "mean_payload_tokens_id_raw_schema": round(mean_raw_tok_id, 1),
        "mean_payload_tokens_id_stage1_schema": round(mean_s1_tok_id, 1),
        "mean_payload_tokens_all_stage1_schema": round(mean_s1_tok_all, 1),
        "token_compression_pct_id_raw_schema": round(
            100.0 * (1.0 - mean_raw_tok_id / max(full_catalog_raw_tokens, 1.0)), 2
        ),
        "token_compression_pct_id_stage1_schema": round(
            100.0 * (1.0 - mean_s1_tok_id / max(full_catalog_raw_tokens, 1.0)), 2
        ),
        "token_compression_pct_all_stage1_schema": round(
            100.0 * (1.0 - mean_s1_tok_all / max(full_catalog_raw_tokens, 1.0)), 2
        ),
        "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)) if latencies_ms else 0.0, 3),
        "latency_p95_ms": round(float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0, 3),
    }
    if extra:
        res.update(dict(extra))
    return res


def _run_topk_arm_from_scores(
    scores_matrix: np.ndarray,
    tool_names: Sequence[str],
    top_k: int,
    per_query_ms: float,
) -> list[ArmPrediction]:
    preds: list[ArmPrediction] = []
    for i in range(scores_matrix.shape[0]):
        row = scores_matrix[i]
        order = np.argsort(row)[::-1][:top_k]
        preds.append(
            ArmPrediction(
                candidate_names=[tool_names[int(idx)] for idx in order.tolist()],
                abstained=False,
                latency_ms=per_query_ms,
            )
        )
    return preds


def _select_hybrid_weight_on_train(
    dense_train: np.ndarray,
    bm25_train: np.ndarray,
    train_id_targets: Sequence[Sequence[int]],
) -> float:
    """Select hybrid BM25 blend weight strictly on the `train` split (never `cal` or `test`)."""
    bm25_norm = bm25_train / (bm25_train + 10.0)
    best_w = 0.25
    best_obj = -1.0
    for w in (0.10, 0.20, 0.30, 0.40, 0.50):
        comb = (1.0 - w) * dense_train + w * bm25_norm
        top1_hits = 0
        top8_hits = 0
        for i, tgts in enumerate(train_id_targets):
            order = np.argsort(comb[i])[::-1]
            if int(order[0]) == tgts[0]:
                top1_hits += 1
            top8 = set(int(x) for x in order[:8].tolist())
            if all(t in top8 for t in tgts):
                top8_hits += 1
        n = max(len(train_id_targets), 1)
        obj = 0.6 * (top1_hits / n) + 0.4 * (top8_hits / n)
        if obj > best_obj:
            best_obj = obj
            best_w = w
    return float(best_w)


def run_phase1a_benchmark(
    catalog_path: str | Path,
    slices_manifest_path: str | Path,
    *,
    svd_dim: int = 256,
    top_k: int = 8,
    alpha: float = 0.05,
    alpha_oov: float = 0.05,
    score_mode: str = "neg_z",
    oov_mode: str = "hybrid_z_max",
    stratify_by_spread: bool = False,
    seed: int = 20261228,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the full pure-CPU Phase 1A comparative benchmark on Catalog-1010 1,010 tools."""
    t_start = time.perf_counter()

    # Enforce CPU thread discipline inside process
    for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "2")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""

    loaded = load_catalog(catalog_path)
    tools = loaded.tools

    # Stage-0 Audit
    denoiser = SchemaDenoiser()
    audit_report, denoised_tools = denoiser.audit(tools, compute_crowding=True, svd_dim=min(128, svd_dim))
    tool_names = [d.name for d in denoised_tools]
    name_to_idx = {n: i for i, n in enumerate(tool_names)}

    raw_tool_tokens = {
        d.name: float(estimate_tokens(compact_json_chars(d.raw_tool))) for d in denoised_tools
    }
    stage1_tool_tokens = {
        d.name: float(estimate_tokens(compact_json_chars(d.stage1_schema))) for d in denoised_tools
    }
    full_catalog_raw_tokens = float(audit_report.raw_estimated_tokens)

    # Build deterministic zero-leakage train / cal / test suite
    suite: BenchmarkSuite = build_catalog1010_benchmark(
        catalog_path=catalog_path,
        slices_manifest_path=slices_manifest_path,
        seed=seed,
    )

    train_id = [e for e in suite.train if e.scenario != "oov_abstain"]
    cal_id = [e for e in suite.cal if e.scenario != "oov_abstain"]
    test_all = suite.test

    train_id_queries = [e.query for e in train_id]
    train_id_target_idxs = [[name_to_idx[t] for t in e.target_tools] for e in train_id]
    cal_id_queries = [e.query for e in cal_id]
    cal_id_target_idxs = [[name_to_idx[t] for t in e.target_tools] for e in cal_id]
    test_queries = [e.query for e in test_all]

    arm_results: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Arm 1 & 2: Live 5 Static Vertical Slices (routed & oracle upper bound)
    # ------------------------------------------------------------------
    slice_ids = sorted(suite.slices.keys())
    slice_docs = [suite.slice_descriptions[sid] for sid in slice_ids]
    slice_bm25 = BM25Scorer().fit(slice_docs)
    t0 = time.perf_counter()
    slice_scores = slice_bm25.score_queries(test_queries)
    slice_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)

    routed_slice_preds: list[ArmPrediction] = []
    oracle_slice_preds: list[ArmPrediction] = []
    for i, ex in enumerate(test_all):
        best_sid = slice_ids[int(np.argmax(slice_scores[i]))]
        routed_slice_preds.append(
            ArmPrediction(candidate_names=list(suite.slices[best_sid]), abstained=False, latency_ms=slice_ms)
        )
        # Oracle best single slice containing the largest number of target tools
        if ex.target_tools:
            tgt_set = set(ex.target_tools)
            oracle_sid = max(slice_ids, key=lambda sid: (len(tgt_set & set(suite.slices[sid])), -len(suite.slices[sid])))
        else:
            oracle_sid = best_sid
        oracle_slice_preds.append(
            ArmPrediction(candidate_names=list(suite.slices[oracle_sid]), abstained=False, latency_ms=0.0)
        )

    arm_results.append(
        _evaluate_arm(
            "static_slices_routed",
            test_all,
            routed_slice_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"description": "5 live Catalog-1010 vertical slices (routed to top-1 slice by BM25)"},
        )
    )
    arm_results.append(
        _evaluate_arm(
            "static_slices_oracle",
            test_all,
            oracle_slice_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"description": "5 live Catalog-1010 vertical slices (oracle upper bound picking best single slice)"},
        )
    )

    # ------------------------------------------------------------------
    # Arm 3: Raw BM25 (Top-K)
    # ------------------------------------------------------------------
    raw_texts = [d.raw_text for d in denoised_tools]
    raw_bm25 = BM25Scorer().fit(raw_texts)
    t0 = time.perf_counter()
    raw_bm25_test = raw_bm25.score_queries(test_queries)
    ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_results.append(
        _evaluate_arm(
            "raw_bm25",
            test_all,
            _run_topk_arm_from_scores(raw_bm25_test, tool_names, top_k, ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"top_k": top_k},
        )
    )

    # ------------------------------------------------------------------
    # Arm 4: Raw TF-IDF+SVD Dense Cosine (Top-K)
    # ------------------------------------------------------------------
    raw_enc = TfidfSvdEncoder(n_components=svd_dim).fit(raw_texts)
    raw_doc_emb = raw_enc.encode_documents(raw_texts)
    t0 = time.perf_counter()
    raw_q_emb = raw_enc.encode_queries(test_queries)
    raw_svd_test = BaseEncoder.cosine_similarity(raw_q_emb, raw_doc_emb)
    ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_results.append(
        _evaluate_arm(
            "raw_tfidf_svd",
            test_all,
            _run_topk_arm_from_scores(raw_svd_test, tool_names, top_k, ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"top_k": top_k, "svd_dim": svd_dim},
        )
    )
    del raw_enc, raw_doc_emb, raw_q_emb, raw_svd_test
    gc.collect()

    # ------------------------------------------------------------------
    # Arm 5: Denoised BM25 (Top-K)
    # ------------------------------------------------------------------
    den_texts = [d.routing_text for d in denoised_tools]
    den_bm25 = BM25Scorer().fit(den_texts)
    t0 = time.perf_counter()
    den_bm25_test = den_bm25.score_queries(test_queries)
    den_bm25_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_results.append(
        _evaluate_arm(
            "denoised_bm25",
            test_all,
            _run_topk_arm_from_scores(den_bm25_test, tool_names, top_k, den_bm25_ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"top_k": top_k},
        )
    )

    # ------------------------------------------------------------------
    # Fit single Denoised TF-IDF+SVD encoder & reuse cleanly across Arms 6-9
    # (keeps peak RSS well under 400 MiB while guaranteeing exact apples-to-apples vectors)
    # ------------------------------------------------------------------
    den_enc = TfidfSvdEncoder(n_components=svd_dim).fit(den_texts)
    den_doc_emb = den_enc.encode_documents(den_texts)
    den_train_emb = den_enc.encode_queries(train_id_queries)
    den_cal_emb = den_enc.encode_queries(cal_id_queries)

    # Arm 6: Denoised TF-IDF+SVD Dense Cosine (Top-K)
    t0 = time.perf_counter()
    den_test_emb = den_enc.encode_queries(test_queries)
    den_svd_test = BaseEncoder.cosine_similarity(den_test_emb, den_doc_emb)
    ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_results.append(
        _evaluate_arm(
            "denoised_tfidf_svd",
            test_all,
            _run_topk_arm_from_scores(den_svd_test, tool_names, top_k, ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"top_k": top_k, "svd_dim": svd_dim},
        )
    )
    del den_svd_test

    # ------------------------------------------------------------------
    # Arm 7 & 8: Denoised + Online Ridge Whitening (closed-form shrinkage)
    #            -> Top-K AND Calibration-Backed Conformal Pruning + OOV Gate
    # ------------------------------------------------------------------
    whitener = OnlineRidgeWhitener(ridge_lambda=None).fit(den_doc_emb)
    t0 = time.perf_counter()
    whi_test_scores = whitener.score(den_test_emb, den_doc_emb)
    whi_score_ms = ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)

    arm_results.append(
        _evaluate_arm(
            "denoised_whitened_topk",
            test_all,
            _run_topk_arm_from_scores(whi_test_scores, tool_names, top_k, whi_score_ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "top_k": top_k,
                "svd_dim": svd_dim,
                "ledoit_wolf_alpha": round(whitener.shrinkage_alpha_, 6),
                "ridge_lambda": round(whitener.lambda_, 6),
            },
        )
    )

    # Arm 8: Full mcp-sifter (Denoised + Online Ridge Whitening + Conformal Pruning & OOV Gate)
    cal_whi_scores = whitener.score(den_cal_emb, den_doc_emb)
    pruner_whi = ConformalPruner(
        alpha=alpha,
        alpha_oov=alpha_oov,
        score_mode=score_mode,
        oov_mode=oov_mode,
        stratify_by_spread=stratify_by_spread,
    ).fit_calibration(cal_whi_scores, cal_id_target_idxs)

    conformal_preds: list[ArmPrediction] = []
    for i in range(len(test_queries)):
        t_q = time.perf_counter()
        dec = pruner_whi.predict(whi_test_scores[i])
        q_ms = whi_score_ms + (time.perf_counter() - t_q) * 1000.0
        conformal_preds.append(
            ArmPrediction(
                candidate_names=[tool_names[idx] for idx in dec.candidate_indices],
                abstained=dec.abstained,
                latency_ms=q_ms,
            )
        )

    arm_results.append(
        _evaluate_arm(
            "sieve_conformal",
            test_all,
            conformal_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "svd_dim": svd_dim,
                "alpha": alpha,
                "alpha_oov": alpha_oov,
                "score_mode": score_mode,
                "oov_mode": oov_mode,
                "mondrian_active": pruner_whi.mondrian_active_,
                "stratum_counts_cal": pruner_whi.stratum_counts_,
                "q_prune_by_stratum": {str(k): round(v, 4) for k, v in pruner_whi.q_prune_by_stratum_.items()},
                "ledoit_wolf_alpha": round(whitener.shrinkage_alpha_, 6),
                "ridge_lambda": round(whitener.lambda_, 6),
                "q_prune": round(pruner_whi.q_prune_, 4),
                "q_oov_max": round(pruner_whi.q_oov_max_, 4),
                "q_oov_z": round(pruner_whi.q_oov_z_, 4),
                "beta_coverage_lower_95": round(pruner_whi.beta_lower_95_, 4),
            },
        )
    )

    # ------------------------------------------------------------------
    # Arm 9: Hybrid (Denoised Whitened SVD + Denoised BM25, weight fitted on `train` ONLY)
    #        + Conformal Pruning & OOV Gate (calibrated on `cal` ONLY)
    # ------------------------------------------------------------------
    whi_train_scores = whitener.score(den_train_emb, den_doc_emb)
    bm25_train_scores = den_bm25.score_queries(train_id_queries)
    best_bm25_w = _select_hybrid_weight_on_train(whi_train_scores, bm25_train_scores, train_id_target_idxs)

    bm25_cal_scores = den_bm25.score_queries(cal_id_queries)
    cal_hyb_scores = (1.0 - best_bm25_w) * cal_whi_scores + best_bm25_w * (bm25_cal_scores / (bm25_cal_scores + 10.0))

    pruner_hyb = ConformalPruner(
        alpha=alpha,
        alpha_oov=alpha_oov,
        score_mode=score_mode,
        oov_mode=oov_mode,
        stratify_by_spread=stratify_by_spread,
    ).fit_calibration(cal_hyb_scores, cal_id_target_idxs)

    t0 = time.perf_counter()
    hyb_test_scores = (1.0 - best_bm25_w) * whi_test_scores + best_bm25_w * (den_bm25_test / (den_bm25_test + 10.0))
    hyb_score_ms = whi_score_ms + den_bm25_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    hyb_preds: list[ArmPrediction] = []
    for i in range(len(test_queries)):
        t_q = time.perf_counter()
        dec = pruner_hyb.predict(hyb_test_scores[i])
        q_ms = hyb_score_ms + (time.perf_counter() - t_q) * 1000.0
        hyb_preds.append(
            ArmPrediction(
                candidate_names=[tool_names[idx] for idx in dec.candidate_indices],
                abstained=dec.abstained,
                latency_ms=q_ms,
            )
        )

    arm_results.append(
        _evaluate_arm(
            "sieve_hybrid_conformal",
            test_all,
            hyb_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "svd_dim": svd_dim,
                "bm25_weight_selected_on_train": best_bm25_w,
                "alpha": alpha,
                "alpha_oov": alpha_oov,
                "score_mode": score_mode,
                "oov_mode": oov_mode,
                "mondrian_active": pruner_hyb.mondrian_active_,
                "stratum_counts_cal": pruner_hyb.stratum_counts_,
                "q_prune_by_stratum": {str(k): round(v, 4) for k, v in pruner_hyb.q_prune_by_stratum_.items()},
                "q_prune": round(pruner_hyb.q_prune_, 4),
                "q_oov_max": round(pruner_hyb.q_oov_max_, 4),
                "q_oov_z": round(pruner_hyb.q_oov_z_, 4),
                "beta_coverage_lower_95": round(pruner_hyb.beta_lower_95_, 4),
            },
        )
    )

    # Also compute alpha sensitivity curve on held-out test for the conformal arms (alpha in {0.02, 0.05, 0.10})
    alpha_sweep: list[dict[str, Any]] = []
    for a_val in (0.02, 0.05, 0.10):
        for tag, cal_m, test_m in (
            ("sieve_conformal", cal_whi_scores, whi_test_scores),
            ("sieve_hybrid_conformal", cal_hyb_scores, hyb_test_scores),
        ):
            pr = ConformalPruner(
                alpha=a_val,
                alpha_oov=alpha_oov,
                score_mode=score_mode,
                oov_mode=oov_mode,
                stratify_by_spread=stratify_by_spread,
            ).fit_calibration(cal_m, cal_id_target_idxs)
            preds = [
                ArmPrediction(
                    candidate_names=[tool_names[idx] for idx in dec.candidate_indices],
                    abstained=dec.abstained,
                    latency_ms=0.0,
                )
                for dec in (pr.predict(test_m[i]) for i in range(test_m.shape[0]))
            ]
            ev = _evaluate_arm(
                f"{tag}@alpha={a_val:.2f}",
                test_all,
                preds,
                raw_tool_tokens,
                stage1_tool_tokens,
                full_catalog_raw_tokens,
            )
            alpha_sweep.append(
                {
                    "arm": tag,
                    "alpha": a_val,
                    "id_zero_miss_recall": ev["id_zero_miss_recall"],
                    "single_tool_recall": ev["single_tool_recall"],
                    "cross_slice_unsliced_zero_miss_recall": ev["cross_slice_unsliced_zero_miss_recall"],
                    "cross_pair_joint_recall": ev["cross_pair_joint_recall"],
                    "confused_pairs_top1_hit_rate": ev["confused_pairs_top1_hit_rate"],
                    "confused_pairs_recall": ev["confused_pairs_recall"],
                    "oov_abstention_rate": ev["oov_abstention_rate"],
                    "id_false_abstention_rate": ev["id_false_abstention_rate"],
                    "mean_candidates_id": ev["mean_candidates_id"],
                    "median_candidates_id": ev["median_candidates_id"],
                    "p95_candidates_id": ev["p95_candidates_id"],
                    "mean_payload_tokens_id_stage1_schema": ev["mean_payload_tokens_id_stage1_schema"],
                    "token_compression_pct_id_stage1_schema": ev["token_compression_pct_id_stage1_schema"],
                    "beta_coverage_lower_95": round(pr.beta_lower_95_, 4),
                }
            )

    total_wall_s = time.perf_counter() - t_start
    rss_mib = peak_rss_mib()

    payload: dict[str, Any] = {
        "benchmark_version": "phase1a-v1",
        "runtime": {
            "python_version": sys.version.split()[0],
            "device": "cpu",
            "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
            "total_wall_seconds": round(total_wall_s, 3),
            "peak_rss_mib": round(rss_mib, 2),
            "under_1gib_rss": bool(rss_mib < 1024.0),
        },
        "config": {
            "svd_dim": svd_dim,
            "top_k": top_k,
            "alpha": alpha,
            "alpha_oov": alpha_oov,
            "score_mode": score_mode,
            "oov_mode": oov_mode,
            "stratify_by_spread": stratify_by_spread,
            "seed": seed,
        },
        "dataset_manifest": suite.manifest,
        "stage0_audit": audit_report.to_dict(),
        "arms": arm_results,
        "alpha_sweep": alpha_sweep,
    }

    if output_json_path is not None:
        out_path = Path(output_json_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return payload
