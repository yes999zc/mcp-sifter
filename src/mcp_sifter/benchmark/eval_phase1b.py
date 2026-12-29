"""Phase 1B Neural Retrieval & End-to-End LLM Tool-Selection Benchmark Runner.

Evaluates unmodified open-weight neural models on the zero-acronym colloquial
Catalog-1010 1,010-tool evaluation suite (`train` / `cal` / `test` strictly separated):
  1. Static baselines: Catalog-1010 5 live vertical slices (routed & oracle), Raw BM25, Denoised BM25
  2. Official `BAAI/bge-m3` (MPS/CUDA/CPU, 1024-d, CLS pooling):
       - Raw Top-8 -> Stage-0 Denoised Top-8 -> + Online Ridge Whitening Top-8
       - + Mondrian Conformal Pruning & ID-Calibrated OOV Abstention (`mcp-sifter`)
  3. Official `Qwen/Qwen3-4B` (MLX static prefill, 2560-d, mean pooling, zero fine-tuning):
       - Raw Top-8 -> Stage-0 Denoised Top-8 -> + Online Ridge Whitening Top-8
       - + Mondrian Conformal Pruning & ID-Calibrated OOV Abstention (`mcp-sifter`)
  4. Optional 4-bit MLX check (`mlx-community/Qwen3.5-4B-MLX-4bit`):
       - Same 4 progression arms (`Raw -> Denoised -> +Whitened -> +Conformal`)
  5. Mandatory End-to-End Tool Selection Hit Rate using official unmodified
     `Qwen/Qwen3-4B` (MLX greedy `temp=0.0`, no thinking) selecting from:
       - 5 Static Vertical Slices (routed)
       - Raw `BAAI/bge-m3` Top-8
       - `mcp-sifter` Conformal Pruned (BGE-M3 + Denoised + Ridge Whitened + Conformal)
"""

from __future__ import annotations

import gc
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..catalog import compact_json_chars, estimate_tokens, load_catalog
from ..conformal import ConformalPruner
from ..denoiser import DenoisedTool, SchemaDenoiser
from ..encoders import BM25Scorer, BaseEncoder
from ..encoders_neural import BgeM3Encoder, Qwen4BPrefillEncoder, Qwen4BToolSelector
from ..whitening import OnlineRidgeWhitener, compute_crowding_metrics
from .colloquial import build_colloquial_catalog1010_benchmark
from .dataset import BenchmarkExample, BenchmarkSuite
from .eval import ArmPrediction, _run_topk_arm_from_scores, peak_rss_mib


def _evaluate_colloquial_arm(
    arm_name: str,
    examples: Sequence[BenchmarkExample],
    predictions: Sequence[ArmPrediction],
    raw_tool_tokens: Mapping[str, float],
    stage1_tool_tokens: Mapping[str, float],
    full_catalog_raw_tokens: float,
    *,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute comprehensive Phase 1B metrics on the colloquial held-out `test` split."""
    id_recall: list[float] = []
    id_false_abstain: list[float] = []
    unsliced_rec: list[float] = []
    unsliced_top1: list[float] = []
    multi_rec: list[float] = []
    confused_rec: list[float] = []
    confused_top1: list[float] = []
    confused_intra_top1: list[float] = []
    confused_by_cluster: dict[str, dict[str, list[float]]] = {}
    oov_abstain_all: list[float] = []
    oov_abstain_general: list[float] = []
    oov_abstain_hard: list[float] = []

    cand_counts_id: list[int] = []
    cand_counts_all: list[int] = []
    raw_tok_id: list[float] = []
    s1_tok_id: list[float] = []
    s1_tok_all: list[float] = []
    lat_ms: list[float] = []

    for ex, pred in zip(examples, predictions):
        lat_ms.append(pred.latency_ms)
        cands = pred.candidate_names
        cand_set = set(cands)
        cand_counts_all.append(len(cands))
        raw_t = sum(raw_tool_tokens.get(n, 0.0) for n in cands)
        s1_t = sum(stage1_tool_tokens.get(n, 0.0) for n in cands)
        s1_tok_all.append(s1_t)

        if ex.scenario == "oov_abstain":
            rejected = 1.0 if (pred.abstained or len(cands) == 0) else 0.0
            oov_abstain_all.append(rejected)
            if ex.metadata.get("is_hard_near_domain"):
                oov_abstain_hard.append(rejected)
            else:
                oov_abstain_general.append(rejected)
            continue

        targets = ex.target_tools
        all_hit = 1.0 if (not pred.abstained and all(t in cand_set for t in targets)) else 0.0
        top1_hit = 1.0 if (not pred.abstained and cands and cands[0] == targets[0]) else 0.0

        id_recall.append(all_hit)
        id_false_abstain.append(1.0 if pred.abstained else 0.0)
        cand_counts_id.append(len(cands))
        raw_tok_id.append(raw_t)
        s1_tok_id.append(s1_t)

        if ex.scenario == "unsliced_longtail":
            unsliced_rec.append(all_hit)
            unsliced_top1.append(top1_hit)
        elif ex.scenario == "cross_slice_multi":
            multi_rec.append(all_hit)
        elif ex.scenario == "confused_pairs":
            confused_rec.append(all_hit)
            confused_top1.append(top1_hit)
            sibs = set(ex.metadata.get("sibling_tools", []))
            first_sib = next((c for c in cands if c in sibs), None)
            confused_intra_top1.append(1.0 if (not pred.abstained and first_sib == targets[0]) else 0.0)
            cid = str(ex.metadata.get("cluster_id", "other"))
            b = confused_by_cluster.setdefault(cid, {"top1": [], "recall": []})
            b["top1"].append(top1_hit)
            b["recall"].append(all_hit)

    def _m(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    mean_raw_id = _m(raw_tok_id)
    mean_s1_id = _m(s1_tok_id)
    mean_s1_all = _m(s1_tok_all)

    out: dict[str, Any] = {
        "arm": arm_name,
        "id_zero_miss_recall": round(_m(id_recall), 4),
        "unsliced_longtail_recall": round(_m(unsliced_rec), 4),
        "unsliced_longtail_top1": round(_m(unsliced_top1), 4),
        "cross_slice_multi_zero_miss_recall": round(_m(multi_rec), 4),
        "confused_pairs_top1_hit_rate": round(_m(confused_top1), 4),
        "confused_pairs_recall": round(_m(confused_rec), 4),
        "confused_pairs_intra_cluster_top1": round(_m(confused_intra_top1), 4),
        "confused_pairs_by_cluster": {
            cid: {
                "count": len(v["top1"]),
                "top1_hit_rate": round(_m(v["top1"]), 4),
                "recall": round(_m(v["recall"]), 4),
            }
            for cid, v in sorted(confused_by_cluster.items())
        },
        "oov_abstention_rate": round(_m(oov_abstain_all), 4),
        "oov_abstention_general": round(_m(oov_abstain_general), 4),
        "oov_abstention_hard_near_domain": round(_m(oov_abstain_hard), 4),
        "id_false_abstention_rate": round(_m(id_false_abstain), 4),
        "mean_candidates_id": round(float(np.mean(cand_counts_id)) if cand_counts_id else 0.0, 2),
        "median_candidates_id": round(float(np.median(cand_counts_id)) if cand_counts_id else 0.0, 2),
        "p95_candidates_id": round(float(np.percentile(cand_counts_id, 95)) if cand_counts_id else 0.0, 2),
        "mean_candidates_all": round(float(np.mean(cand_counts_all)) if cand_counts_all else 0.0, 2),
        "mean_payload_tokens_id_raw_schema": round(mean_raw_id, 1),
        "mean_payload_tokens_id_stage1_schema": round(mean_s1_id, 1),
        "mean_payload_tokens_all_stage1_schema": round(mean_s1_all, 1),
        "token_compression_pct_id_raw_schema": round(
            100.0 * (1.0 - mean_raw_id / max(full_catalog_raw_tokens, 1.0)), 2
        ),
        "token_compression_pct_id_stage1_schema": round(
            100.0 * (1.0 - mean_s1_id / max(full_catalog_raw_tokens, 1.0)), 2
        ),
        "latency_p50_ms": round(float(np.percentile(lat_ms, 50)) if lat_ms else 0.0, 3),
        "latency_p95_ms": round(float(np.percentile(lat_ms, 95)) if lat_ms else 0.0, 3),
    }
    if extra:
        out.update(dict(extra))
    return out


@dataclass
class _NeuralTrackArtifacts:
    """Intermediate predictions kept cleanly in memory for downstream E2E evaluation."""

    raw_top8_preds: list[ArmPrediction]
    conformal_preds: list[ArmPrediction]
    arm_reports: list[dict[str, Any]]
    crowding_summary: dict[str, Any]
    alpha_sweep: list[dict[str, Any]]
    cal_whitened_scores: np.ndarray
    test_whitened_scores: np.ndarray
    whitened_score_ms: float
    ridge_lambda: float


def _run_neural_encoder_track(
    track_prefix: str,
    model_label: str,
    encoder: BaseEncoder,
    denoised_tools: Sequence[DenoisedTool],
    train_id_queries: Sequence[str],
    train_id_target_idxs: Sequence[list[int]],
    cal_id_queries: Sequence[str],
    cal_id_target_idxs: Sequence[list[int]],
    test_all: Sequence[BenchmarkExample],
    raw_tool_tokens: Mapping[str, float],
    stage1_tool_tokens: Mapping[str, float],
    full_catalog_raw_tokens: float,
    *,
    top_k: int = 8,
    alpha: float = 0.05,
    alpha_oov: float = 0.05,
    score_mode: str = "neg_z",
    oov_mode: str = "hybrid_z_max",
    stratify_by_spread: bool = True,
) -> _NeuralTrackArtifacts:
    """Run the 4-stage ablation track (Raw -> Denoised -> +Whitened -> +Conformal) on one encoder."""
    tool_names = [d.name for d in denoised_tools]
    raw_texts = [d.raw_text for d in denoised_tools]
    den_texts = [d.routing_text for d in denoised_tools]
    test_queries = [e.query for e in test_all]

    # Encode Raw catalog & Denoised catalog once
    t_enc0 = time.perf_counter()
    doc_raw = encoder.encode_documents(raw_texts)
    t_doc_raw = time.perf_counter() - t_enc0

    t_enc1 = time.perf_counter()
    doc_den = encoder.encode_documents(den_texts)
    t_doc_den = time.perf_counter() - t_enc1

    # Encode train/cal/test queries once (identical queries across all arms)
    q_train = encoder.encode_queries(train_id_queries)
    q_cal = encoder.encode_queries(cal_id_queries)
    t_q0 = time.perf_counter()
    q_test = encoder.encode_queries(test_queries)
    q_encode_ms = ((time.perf_counter() - t_q0) * 1000.0) / max(len(test_queries), 1)

    # Fit online ridge whitener with scale-calibrated lambda* selected strictly on `train`
    whitener = OnlineRidgeWhitener.fit_calibrated(
        doc_den,
        q_train,
        list(train_id_target_idxs),
        center=True,
    )
    # Compute raw, denoised, and train-calibrated whitened crowding metrics
    crowding_raw = compute_crowding_metrics(doc_raw)
    crowding_den = compute_crowding_metrics(doc_den)
    crowding_whi = compute_crowding_metrics(whitener.transform(doc_den))

    crowding_summary = {
        "model": model_label,
        "embedding_dim": int(doc_den.shape[1]),
        "doc_raw_encode_s": round(t_doc_raw, 2),
        "doc_denoised_encode_s": round(t_doc_den, 2),
        "query_encode_ms_per_query": round(q_encode_ms, 3),
        "calibrated_ridge_lambda": round(whitener.lambda_, 7),
        "raw": crowding_raw.__dict__,
        "denoised": crowding_den.__dict__,
        "denoised_whitened": crowding_whi.__dict__,
    }

    arm_reports: list[dict[str, Any]] = []

    # 1. Raw Top-K
    t0 = time.perf_counter()
    s_raw_test = BaseEncoder.cosine_similarity(q_test, doc_raw)
    raw_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    raw_preds = _run_topk_arm_from_scores(s_raw_test, tool_names, top_k, raw_ms)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"{track_prefix}_raw_top{top_k}",
            test_all,
            raw_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"model": model_label, "top_k": top_k},
        )
    )

    # 2. Denoised Top-K
    t0 = time.perf_counter()
    s_den_test = BaseEncoder.cosine_similarity(q_test, doc_den)
    den_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    den_preds = _run_topk_arm_from_scores(s_den_test, tool_names, top_k, den_ms)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"{track_prefix}_denoised_top{top_k}",
            test_all,
            den_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"model": model_label, "top_k": top_k},
        )
    )

    # 3. Denoised + Online Ridge Whitening Top-K
    t0 = time.perf_counter()
    s_whi_test = whitener.score(q_test, doc_den)
    whi_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    whi_preds = _run_topk_arm_from_scores(s_whi_test, tool_names, top_k, whi_ms)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"{track_prefix}_denoised_whitened_top{top_k}",
            test_all,
            whi_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "model": model_label,
                "top_k": top_k,
                "ridge_lambda_selected_on_train": round(whitener.lambda_, 7),
            },
        )
    )

    # 4. Full mcp-sifter (Stage-0 Denoised + Online Ridge Whitening + Mondrian Conformal Pruning + OOV Abstention)
    s_whi_cal = whitener.score(q_cal, doc_den)
    pruner = ConformalPruner(
        alpha=alpha,
        alpha_oov=alpha_oov,
        score_mode=score_mode,
        oov_mode=oov_mode,
        stratify_by_spread=stratify_by_spread,
    ).fit_calibration(s_whi_cal, cal_id_target_idxs)

    conf_preds: list[ArmPrediction] = []
    for i in range(len(test_queries)):
        tq = time.perf_counter()
        dec = pruner.predict(s_whi_test[i])
        p_ms = whi_ms + (time.perf_counter() - tq) * 1000.0
        conf_preds.append(
            ArmPrediction(
                candidate_names=[tool_names[idx] for idx in dec.candidate_indices],
                abstained=dec.abstained,
                latency_ms=p_ms,
            )
        )

    arm_reports.append(
        _evaluate_colloquial_arm(
            f"{track_prefix}_sieve_conformal",
            test_all,
            conf_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "model": model_label,
                "alpha": alpha,
                "alpha_oov": alpha_oov,
                "score_mode": score_mode,
                "oov_mode": oov_mode,
                "mondrian_active": pruner.mondrian_active_,
                "stratum_counts_cal": pruner.stratum_counts_,
                "q_prune_by_stratum": {str(k): round(v, 4) for k, v in pruner.q_prune_by_stratum_.items()},
                "ridge_lambda_selected_on_train": round(whitener.lambda_, 7),
                "q_prune": round(pruner.q_prune_, 4),
                "q_oov_max": round(pruner.q_oov_max_, 4),
                "q_oov_z": round(pruner.q_oov_z_, 4),
                "beta_coverage_lower_95": round(pruner.beta_lower_95_, 4),
            },
        )
    )

    # Alpha sensitivity sweep (0.02, 0.05, 0.10, 0.15)
    alpha_sweep: list[dict[str, Any]] = []
    for a_val in (0.02, 0.05, 0.10, 0.15):
        pr_a = ConformalPruner(
            alpha=a_val,
            alpha_oov=alpha_oov,
            score_mode=score_mode,
            oov_mode=oov_mode,
            stratify_by_spread=stratify_by_spread,
        ).fit_calibration(s_whi_cal, cal_id_target_idxs)
        preds_a = [
            ArmPrediction(
                candidate_names=[tool_names[idx] for idx in dec.candidate_indices],
                abstained=dec.abstained,
                latency_ms=whi_ms,
            )
            for dec in (pr_a.predict(s_whi_test[i]) for i in range(s_whi_test.shape[0]))
        ]
        ev_a = _evaluate_colloquial_arm(
            f"{track_prefix}_sieve_conformal@a={a_val:.2f}",
            test_all,
            preds_a,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
        )
        alpha_sweep.append(
            {
                "track": track_prefix,
                "alpha": a_val,
                "mondrian_active": pr_a.mondrian_active_,
                "beta_coverage_lower_95": round(pr_a.beta_lower_95_, 4),
                "id_zero_miss_recall": ev_a["id_zero_miss_recall"],
                "confused_pairs_top1_hit_rate": ev_a["confused_pairs_top1_hit_rate"],
                "confused_pairs_recall": ev_a["confused_pairs_recall"],
                "unsliced_longtail_recall": ev_a["unsliced_longtail_recall"],
                "cross_slice_multi_zero_miss_recall": ev_a["cross_slice_multi_zero_miss_recall"],
                "oov_abstention_rate": ev_a["oov_abstention_rate"],
                "id_false_abstention_rate": ev_a["id_false_abstention_rate"],
                "mean_candidates_id": ev_a["mean_candidates_id"],
                "median_candidates_id": ev_a["median_candidates_id"],
                "p95_candidates_id": ev_a["p95_candidates_id"],
                "mean_payload_tokens_id_stage1_schema": ev_a["mean_payload_tokens_id_stage1_schema"],
                "token_compression_pct_id_stage1_schema": ev_a["token_compression_pct_id_stage1_schema"],
            }
        )

    return _NeuralTrackArtifacts(
        raw_top8_preds=raw_preds,
        conformal_preds=conf_preds,
        arm_reports=arm_reports,
        crowding_summary=crowding_summary,
        alpha_sweep=alpha_sweep,
        cal_whitened_scores=s_whi_cal,
        test_whitened_scores=s_whi_test,
        whitened_score_ms=whi_ms,
        ridge_lambda=whitener.lambda_,
    )


def _run_e2e_llm_selection(
    selector: Qwen4BToolSelector,
    test_examples: Sequence[BenchmarkExample],
    arm_predictions: Mapping[str, tuple[Sequence[ArmPrediction], bool]],
    raw_by_name: Mapping[str, dict[str, Any]],
    stage1_by_name: Mapping[str, dict[str, Any]],
    *,
    raw_baseline_key: str = "bge_m3_raw_top8",
) -> dict[str, Any]:
    """Run deterministic downstream Qwen-4B MLX tool selection across all single-target + OOV test queries.

    `arm_predictions` maps `arm_label -> (predictions_aligned_with_test_examples, strip_non_routing)`.
    Evaluates all `confused_pairs` (59), `unsliced_longtail` (60), and `oov_abstain` (50) = 169 queries.
    """
    selected_indices = [
        i for i, ex in enumerate(test_examples) if ex.scenario in ("confused_pairs", "unsliced_longtail", "oov_abstain")
    ]
    focus_clusters = ("vat", "iban", "dns", "sanctions")
    results_by_arm: dict[str, Any] = {}

    for arm_label, (preds, strip_non_routing) in arm_predictions.items():
        id_hits: list[float] = []
        confused_hits: list[float] = []
        focus_hits: list[float] = []
        unsliced_hits: list[float] = []
        oov_correct_none: list[float] = []
        oov_stage1_abstained: list[float] = []
        prompt_tokens_all: list[int] = []
        prompt_tokens_id: list[int] = []
        e2e_latencies_ms: list[float] = []
        cluster_hits: dict[str, list[float]] = {}
        failure_examples: list[dict[str, Any]] = []

        for idx in selected_indices:
            ex = test_examples[idx]
            pred = preds[idx]

            # If Stage-1 conformal gate abstained, skip LLM call completely (0 prompt tokens, 0 LLM ms)
            if pred.abstained or not pred.candidate_names:
                chosen = "NONE"
                p_tok = 0
                llm_ms = 0.0
                stage1_abstained = True
            else:
                schema_map = stage1_by_name if strip_non_routing else raw_by_name
                cand_objs = [schema_map[n] for n in pred.candidate_names if n in schema_map]
                llm_out = selector.select_tool(ex.query, cand_objs, strip_non_routing=strip_non_routing)
                chosen = str(llm_out["selected_tool"])
                p_tok = int(llm_out["prompt_tokens"])
                llm_ms = float(llm_out["llm_latency_ms"])
                stage1_abstained = False

            total_ms = pred.latency_ms + llm_ms
            prompt_tokens_all.append(p_tok)
            e2e_latencies_ms.append(total_ms)

            if ex.scenario == "oov_abstain":
                ok_none = 1.0 if chosen == "NONE" else 0.0
                oov_correct_none.append(ok_none)
                oov_stage1_abstained.append(1.0 if stage1_abstained else 0.0)
                if not ok_none and len(failure_examples) < 12:
                    failure_examples.append(
                        {
                            "query_id": ex.query_id,
                            "scenario": ex.scenario,
                            "expected": "NONE",
                            "selected": chosen,
                            "candidate_count": len(pred.candidate_names),
                        }
                    )
                continue

            target = ex.target_tools[0]
            hit = 1.0 if chosen == target else 0.0
            id_hits.append(hit)
            prompt_tokens_id.append(p_tok)

            if ex.scenario == "confused_pairs":
                confused_hits.append(hit)
                cid = str(ex.metadata.get("cluster_id", "other"))
                cluster_hits.setdefault(cid, []).append(hit)
                if cid in focus_clusters:
                    focus_hits.append(hit)
            elif ex.scenario == "unsliced_longtail":
                unsliced_hits.append(hit)

            if not hit and len(failure_examples) < 12:
                failure_examples.append(
                    {
                        "query_id": ex.query_id,
                        "scenario": ex.scenario,
                        "cluster_id": ex.metadata.get("cluster_id"),
                        "expected": target,
                        "selected": chosen,
                        "target_in_candidates": target in set(pred.candidate_names),
                        "candidate_count": len(pred.candidate_names),
                    }
                )

        def _m(xs: Sequence[float]) -> float:
            return float(np.mean(xs)) if xs else 0.0

        results_by_arm[arm_label] = {
            "evaluated_queries": len(selected_indices),
            "id_e2e_top1_hit_rate": round(_m(id_hits), 4),
            "confused_pairs_e2e_top1_hit_rate": round(_m(confused_hits), 4),
            "focus_4_clusters_e2e_top1_hit_rate": round(_m(focus_hits), 4),
            "unsliced_longtail_e2e_top1_hit_rate": round(_m(unsliced_hits), 4),
            "oov_e2e_correct_abstention_rate": round(_m(oov_correct_none), 4),
            "oov_stage1_short_circuit_rate": round(_m(oov_stage1_abstained), 4),
            "overall_e2e_accuracy": round(_m([*id_hits, *oov_correct_none]), 4),
            "mean_prompt_tokens_all": round(float(np.mean(prompt_tokens_all)) if prompt_tokens_all else 0.0, 1),
            "mean_prompt_tokens_id": round(float(np.mean(prompt_tokens_id)) if prompt_tokens_id else 0.0, 1),
            "e2e_latency_p50_ms": round(float(np.percentile(e2e_latencies_ms, 50)) if e2e_latencies_ms else 0.0, 2),
            "e2e_latency_p95_ms": round(float(np.percentile(e2e_latencies_ms, 95)) if e2e_latencies_ms else 0.0, 2),
            "e2e_latency_mean_ms": round(float(np.mean(e2e_latencies_ms)) if e2e_latencies_ms else 0.0, 2),
            "confused_by_cluster_e2e_top1": {
                cid: {"count": len(vals), "top1_hit_rate": round(_m(vals), 4)}
                for cid, vals in sorted(cluster_hits.items())
            },
            "sample_failures": failure_examples,
        }

    # Compute prompt token savings relative to static slices and raw Top-K
    ref_slice_tok = results_by_arm.get("static_slices_routed", {}).get("mean_prompt_tokens_all", 0.0)
    ref_raw_tok = results_by_arm.get(raw_baseline_key, {}).get("mean_prompt_tokens_all", 0.0)
    for arm_label, stats in results_by_arm.items():
        tok = stats["mean_prompt_tokens_all"]
        stats["prompt_token_savings_vs_static_slices_pct"] = (
            round(100.0 * (1.0 - tok / ref_slice_tok), 2) if ref_slice_tok > 0 else 0.0
        )
        stats["prompt_token_savings_vs_raw_top8_pct"] = (
            round(100.0 * (1.0 - tok / ref_raw_tok), 2) if ref_raw_tok > 0 else 0.0
        )

    return {
        "downstream_llm": selector.display_name,
        "decoding": "greedy_temp_0.0_no_thinking",
        "evaluated_test_queries": len(selected_indices),
        "arms": results_by_arm,
    }


def run_phase1b_neural_benchmark(
    catalog_path: str | Path,
    slices_manifest_path: str | Path,
    *,
    bge_model: str = "BAAI/bge-m3",
    bge_display_name: str | None = None,
    qwen3_model_path: str = "Qwen/Qwen3-4B",
    qwen3_display_name: str = "Qwen/Qwen3-4B (MLX)",
    qwen35_4bit_path: str | None = None,
    qwen35_display_name: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    top_k: int = 8,
    alpha_bge: float = 0.05,
    alpha_qwen: float = 0.05,
    alpha_oov: float = 0.05,
    score_mode: str = "neg_z",
    oov_mode: str = "hybrid_z_max",
    stratify_by_spread: bool = True,
    e2e_max_candidates_cap: int | None = None,
    seed: int = 20261229,
    output_json_path: str | Path | None = None,
) -> dict[str, Any]:
    """Execute the complete Phase 1B neural retrieval + end-to-end LLM tool selection benchmark."""
    t_total = time.perf_counter()

    loaded = load_catalog(catalog_path)
    tools = loaded.tools
    denoiser = SchemaDenoiser()
    audit_report, denoised_tools = denoiser.audit(tools, compute_crowding=False)

    tool_names = [d.name for d in denoised_tools]
    name_to_idx = {n: i for i, n in enumerate(tool_names)}
    raw_by_name = {d.name: d.raw_tool for d in denoised_tools}
    stage1_by_name = {d.name: d.stage1_schema for d in denoised_tools}
    raw_tool_tokens = {d.name: float(estimate_tokens(compact_json_chars(d.raw_tool))) for d in denoised_tools}
    stage1_tool_tokens = {d.name: float(estimate_tokens(compact_json_chars(d.stage1_schema))) for d in denoised_tools}
    full_catalog_raw_tokens = float(audit_report.raw_estimated_tokens)

    suite: BenchmarkSuite = build_colloquial_catalog1010_benchmark(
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

    all_arms: list[dict[str, Any]] = []
    crowding_by_model: dict[str, Any] = {}
    all_alpha_sweeps: list[dict[str, Any]] = []

    # ------------------------------------------------------------------
    # 1. Static Vertical Slices (routed & oracle) + Raw/Denoised BM25
    # ------------------------------------------------------------------
    slice_ids = sorted(suite.slices.keys())
    slice_bm25 = BM25Scorer().fit([suite.slice_descriptions[sid] for sid in slice_ids])
    t0 = time.perf_counter()
    slice_scores = slice_bm25.score_queries(test_queries)
    slice_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)

    routed_slice_preds: list[ArmPrediction] = []
    oracle_slice_preds: list[ArmPrediction] = []
    for i, ex in enumerate(test_all):
        best_sid = slice_ids[int(np.argmax(slice_scores[i]))]
        routed_slice_preds.append(ArmPrediction(list(suite.slices[best_sid]), False, slice_ms))
        if ex.target_tools:
            tgt_set = set(ex.target_tools)
            oracle_sid = max(
                slice_ids, key=lambda sid: (len(tgt_set & set(suite.slices[sid])), -len(suite.slices[sid]))
            )
        else:
            oracle_sid = best_sid
        oracle_slice_preds.append(ArmPrediction(list(suite.slices[oracle_sid]), False, 0.0))

    all_arms.append(
        _evaluate_colloquial_arm(
            "static_slices_routed",
            test_all,
            routed_slice_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"description": "5 live Catalog-1010 vertical slices (routed to top-1 slice by BM25)"},
        )
    )
    all_arms.append(
        _evaluate_colloquial_arm(
            "static_slices_oracle",
            test_all,
            oracle_slice_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"description": "5 live Catalog-1010 vertical slices (oracle single-slice upper bound)"},
        )
    )

    for tag, texts in (
        (f"raw_bm25_top{top_k}", [d.raw_text for d in denoised_tools]),
        (f"denoised_bm25_top{top_k}", [d.routing_text for d in denoised_tools]),
    ):
        bm25 = BM25Scorer().fit(texts)
        t0 = time.perf_counter()
        s_bm = bm25.score_queries(test_queries)
        bm_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
        all_arms.append(
            _evaluate_colloquial_arm(
                tag,
                test_all,
                _run_topk_arm_from_scores(s_bm, tool_names, top_k, bm_ms),
                raw_tool_tokens,
                stage1_tool_tokens,
                full_catalog_raw_tokens,
                extra={"top_k": top_k},
            )
        )

    # ------------------------------------------------------------------
    # 2. Official Dense Bi-Encoder (default: BAAI/bge-m3, zero fine-tuning)
    # ------------------------------------------------------------------
    bge_label = bge_display_name or (Path(bge_model).name if Path(bge_model).exists() else bge_model)
    bge_enc = BgeM3Encoder(bge_model, batch_size=32, max_length=384)
    bge_track = _run_neural_encoder_track(
        "bge_m3",
        bge_label,
        bge_enc,
        denoised_tools,
        train_id_queries,
        train_id_target_idxs,
        cal_id_queries,
        cal_id_target_idxs,
        test_all,
        raw_tool_tokens,
        stage1_tool_tokens,
        full_catalog_raw_tokens,
        top_k=top_k,
        alpha=alpha_bge,
        alpha_oov=alpha_oov,
        score_mode=score_mode,
        oov_mode=oov_mode,
        stratify_by_spread=stratify_by_spread,
    )
    bge_device = bge_enc.device
    bge_enc.close()
    gc.collect()

    all_arms.extend(bge_track.arm_reports)
    crowding_by_model["bge_m3"] = {**bge_track.crowding_summary, "device": bge_device}
    all_alpha_sweeps.extend(bge_track.alpha_sweep)

    # ------------------------------------------------------------------
    # 2b. Compact Single-Task Conformal Arm on BGE-M3 (calibrated strictly on
    #     exchangeable single-tool ID cal split, reusing already-computed whitened scores)
    # ------------------------------------------------------------------
    cal_single_mask = [i for i, e in enumerate(cal_id) if e.scenario in ("confused_pairs", "unsliced_longtail")]
    cal_single_target_idxs = [cal_id_target_idxs[i] for i in cal_single_mask]
    s_cal_single = bge_track.cal_whitened_scores[cal_single_mask]
    s_test_single = bge_track.test_whitened_scores
    whi_single_ms = bge_track.whitened_score_ms

    pruner_single = ConformalPruner(
        alpha=alpha_bge,
        alpha_oov=alpha_oov,
        score_mode=score_mode,
        oov_mode=oov_mode,
        stratify_by_spread=False,
    ).fit_calibration(s_cal_single, cal_single_target_idxs)
    bge_compact_preds: list[ArmPrediction] = []
    for i in range(len(test_queries)):
        tq = time.perf_counter()
        dec = pruner_single.predict(s_test_single[i])
        bge_compact_preds.append(
            ArmPrediction(
                candidate_names=[tool_names[idx] for idx in dec.candidate_indices],
                abstained=dec.abstained,
                latency_ms=whi_single_ms + (time.perf_counter() - tq) * 1000.0,
            )
        )
    all_arms.append(
        _evaluate_colloquial_arm(
            "bge_m3_sieve_conformal_single_cal",
            test_all,
            bge_compact_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "model": bge_label,
                "calibration_scope": f"single_tool_id_cal (n={len(cal_single_mask)}, alpha={alpha_bge}, {score_mode})",
                "alpha": alpha_bge,
                "alpha_oov": alpha_oov,
                "score_mode": score_mode,
                "oov_mode": oov_mode,
                "ridge_lambda_selected_on_train": round(bge_track.ridge_lambda, 7),
                "q_prune": round(pruner_single.q_prune_, 4),
                "q_oov_max": round(pruner_single.q_oov_max_, 4),
                "q_oov_z": round(pruner_single.q_oov_z_, 4),
                "beta_coverage_lower_95": round(pruner_single.beta_lower_95_, 4),
            },
        )
    )

    # ------------------------------------------------------------------
    # 3. Official Qwen/Qwen3-4B (MLX static prefill, mean pooling, zero fine-tuning)
    # ------------------------------------------------------------------
    qwen3_enc = Qwen4BPrefillEncoder(
        qwen3_model_path,
        display_name=qwen3_display_name,
        pooling="mean",
        batch_size=8,
        max_length=256,
    )
    qwen3_track = _run_neural_encoder_track(
        "qwen3_4b",
        qwen3_display_name,
        qwen3_enc,
        denoised_tools,
        train_id_queries,
        train_id_target_idxs,
        cal_id_queries,
        cal_id_target_idxs,
        test_all,
        raw_tool_tokens,
        stage1_tool_tokens,
        full_catalog_raw_tokens,
        top_k=top_k,
        alpha=alpha_qwen,
        alpha_oov=alpha_oov,
        score_mode=score_mode,
        oov_mode=oov_mode,
        stratify_by_spread=stratify_by_spread,
    )
    qwen3_enc.close()
    gc.collect()

    all_arms.extend(qwen3_track.arm_reports)
    crowding_by_model["qwen3_4b"] = {**qwen3_track.crowding_summary, "device": "mlx_gpu"}
    all_alpha_sweeps.extend(qwen3_track.alpha_sweep)

    # ------------------------------------------------------------------
    # 4. Optional 4-bit MLX check: mlx-community/Qwen3.5-4B-MLX-4bit
    # ------------------------------------------------------------------
    if qwen35_4bit_path:
        qwen35_enc = Qwen4BPrefillEncoder(
            qwen35_4bit_path,
            display_name=qwen35_display_name,
            pooling="mean",
            batch_size=8,
            max_length=256,
        )
        qwen35_track = _run_neural_encoder_track(
            "qwen35_4b_4bit",
            qwen35_display_name,
            qwen35_enc,
            denoised_tools,
            train_id_queries,
            train_id_target_idxs,
            cal_id_queries,
            cal_id_target_idxs,
            test_all,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            top_k=top_k,
            alpha=alpha_qwen,
            alpha_oov=alpha_oov,
            score_mode=score_mode,
            oov_mode=oov_mode,
            stratify_by_spread=stratify_by_spread,
        )
        qwen35_enc.close()
        gc.collect()

        all_arms.extend(qwen35_track.arm_reports)
        crowding_by_model["qwen35_4b_4bit"] = {**qwen35_track.crowding_summary, "device": "mlx_gpu_4bit"}
        all_alpha_sweeps.extend(qwen35_track.alpha_sweep)

    # ------------------------------------------------------------------
    # 5. Mandatory End-to-End Real Tool Selection with Official Unmodified Qwen/Qwen3-4B (MLX)
    #    Comparing: 5 Static Slices vs Raw BGE-M3 Top-8 vs mcp-sifter BGE-M3 Conformal
    # ------------------------------------------------------------------
    # Pick a clean compact conformal arm for E2E (using bge_track.conformal_preds; optional cap if configured)
    sieve_e2e_preds = bge_track.conformal_preds
    if e2e_max_candidates_cap is not None:
        sieve_e2e_preds = [
            ArmPrediction(p.candidate_names[:e2e_max_candidates_cap], p.abstained, p.latency_ms)
            for p in sieve_e2e_preds
        ]

    raw_e2e_key = f"bge_m3_raw_top{top_k}"
    selector = Qwen4BToolSelector(qwen3_model_path, display_name=qwen3_display_name, max_tokens=20)
    e2e_report = _run_e2e_llm_selection(
        selector,
        test_all,
        {
            "static_slices_routed": (routed_slice_preds, False),
            raw_e2e_key: (bge_track.raw_top8_preds, False),
            "bge_m3_sieve_conformal": (sieve_e2e_preds, True),
            "bge_m3_sieve_conformal_compact": (bge_compact_preds, True),
        },
        raw_by_name,
        stage1_by_name,
        raw_baseline_key=raw_e2e_key,
    )
    selector.close()
    gc.collect()

    total_wall_s = time.perf_counter() - t_total
    rss_mib = peak_rss_mib()

    payload: dict[str, Any] = {
        "benchmark_version": "phase1b-neural-v1",
        "runtime": {
            "python_version": sys.version.split()[0],
            "bge_device": bge_device,
            "mlx_device": "gpu",
            "total_wall_seconds": round(total_wall_s, 2),
            "peak_rss_mib": round(rss_mib, 2),
        },
        "config": {
            "bge_model": bge_label,
            "qwen3_model": qwen3_display_name,
            "qwen35_4bit_model": qwen35_display_name if qwen35_4bit_path else None,
            "top_k": top_k,
            "alpha_bge": alpha_bge,
            "alpha_qwen": alpha_qwen,
            "alpha_oov": alpha_oov,
            "score_mode": score_mode,
            "oov_mode": oov_mode,
            "stratify_by_spread": stratify_by_spread,
            "seed": seed,
        },
        "dataset_manifest": suite.manifest,
        "stage0_audit_summary": {
            "tool_count": audit_report.tool_count,
            "raw_bytes": audit_report.raw_bytes,
            "stage1_bytes": audit_report.stage1_bytes,
            "bytes_reduction_pct": round(audit_report.bytes_reduction_pct, 2),
            "raw_estimated_tokens": audit_report.raw_estimated_tokens,
            "stage1_estimated_tokens": audit_report.stage1_estimated_tokens,
            "description_reduction_pct": round(audit_report.description_reduction_pct, 2),
        },
        "crowding_by_model": crowding_by_model,
        "arms": all_arms,
        "alpha_sweep": all_alpha_sweeps,
        "e2e_tool_selection": e2e_report,
    }

    if output_json_path is not None:
        out_p = Path(output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return payload
