"""Phase 1C (v0.2.1) De-Greenhoused 3-Stage Funnel, 5-Model MLX + DeepSeek Cloud API, & Multi-Server Runner.

Executes the complete de-greenhoused v0.2.1 evaluation matrix:
  1. Offline Zero-Leakage Index-Time Multi-View Enrichment (`mlx-community/Qwen3.5-4B-MLX-4bit`,
     strictly from `{name, clean_title, clean_description, inputSchema}`, zero query access).
  2. Catalog-1010 1,010-tool De-Greenhoused Retrieval & 3-Wall Step-by-Step Ablation (`test`, `n=214`,
     unified `max_length=512`, parameter-free MRR ridge selection on `train`, `Centering-Only` vs
     `Online Ridge Whitening`, Wall 1 Multi-View MaxSim, Wall 2 `BAAI/bge-reranker-v2-m3` Stage-1.5,
     Wall 3 `MultiClauseSplitter` + Boole Conformal & OOV Gate).
  3. 240-tool Multi-Server Open-Source MCP Generalization (`github` + `postgres` + `slack` +
     `stripe` + `filesystem` + `playwright` + `kubernetes`, `test` `n=180`).
  4. Full Untruncated MCP JSON End-to-End Tool-Call & `inputSchema` Argument Validation across
     all 214 `test` queries (`59` confused twins + `60` unsliced long-tail + `45` two-tool + `50` OOV)
     on 5 local MLX checkpoints (`4B/9B/14B` x `4-bit/8-bit/BF16`) + real cloud `deepseek-chat` API,
     reporting `id_only`, `oov_10pct_weighted` (90% ID / 10% OOV realistic production traffic), and
     `raw_test_mix` totals alongside official cloud API token & USD cost savings.
"""

from __future__ import annotations

import gc
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from ..catalog import compact_json_chars, estimate_tokens, load_catalog, sha256_canonical
from ..conformal import ConformalPruner
from ..denoiser import DenoisedTool, SchemaDenoiser
from ..encoders import BM25Scorer, BaseEncoder
from ..encoders_neural import (
    BgeM3Encoder,
    BgeRerankerV2M3,
    MLXToolCallEvaluator,
    OpenAICompatToolCallEvaluator,
    Qwen4BPrefillEncoder,
    validate_calls_against_schemas,
)
from ..enrichment import EnrichmentCache, MLXIndexEnricher, canonicalize_public_model_id
from ..splitter import MultiClauseSplitter
from ..whitening import OnlineRidgeWhitener, compute_crowding_metrics, symmetric_multi_target_mrr
from .dataset import BenchmarkExample, BenchmarkSuite
from .degreenhouse import _to_cap_clause, _to_lower_clause, build_degreenhoused_catalog1010_benchmark
from .degreenhouse_longtail_data import INDEPENDENT_LONGTAIL_QUERIES, INDEPENDENT_SLICED_CLAUSES
from .eval import ArmPrediction, _run_topk_arm_from_scores, peak_rss_mib
from .eval_phase1b import _evaluate_colloquial_arm
from .multiserver import build_multiserver_benchmark

_FORBIDDEN_JSON_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"/(?:Volumes)/"),
    re.compile(r"/(?:Users)/"),
    re.compile(r"\bsk-[A-Za-z0-9]{16,}\b"),
)


def assert_clean_public_artifact(serialized_json: str, *, api_key_env: str = "DEEPSEEK_API_KEY") -> None:
    """Refuse to write any artifact containing local filesystem paths or secret keys."""
    for pat in _FORBIDDEN_JSON_PATTERNS:
        m = pat.search(serialized_json)
        if m:
            raise RuntimeError(f"Hygiene violation: forbidden pattern {pat.pattern!r} matched in artifact JSON.")
    secret_val = os.environ.get(api_key_env, "").strip()
    if secret_val and len(secret_val) >= 8 and secret_val in serialized_json:
        raise RuntimeError("Hygiene violation: live API key value detected in artifact JSON.")


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", file=sys.stderr, flush=True)


def _clear_accel_memory() -> None:
    gc.collect()
    try:
        import torch

        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
    except Exception:
        pass
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


@dataclass(frozen=True)
class ModelSpec:
    """Specification for a local MLX or cloud OpenAI-compatible downstream E2E LLM."""

    slug: str
    public_model_id: str
    backend: str  # "mlx" or "openai_compat"
    local_path_or_repo: str = ""
    params_b: float = 4.0
    quantization: str = "4-bit"
    run_extra_baselines: bool = False  # True on mainline Qwen/Qwen3-4B (runs static slices + BM25 too)
    api_base_url: str = "https://api.deepseek.com"
    api_key_env: str = "DEEPSEEK_API_KEY"
    max_workers: int = 6


def _build_multi_view_texts(
    denoised_tools: Sequence[DenoisedTool],
    enrichment_cache: EnrichmentCache,
) -> tuple[list[str], np.ndarray, list[str]]:
    """Build flat `(V,)` multi-view texts, `(V,)` owner tool indices, and `(N,)` reranker texts."""
    all_views: list[str] = []
    owner_idxs: list[int] = []
    rerank_texts: list[str] = []
    for i, dt in enumerate(denoised_tools):
        base_txt = dt.routing_text
        all_views.append(base_txt)
        owner_idxs.append(i)
        phrases = enrichment_cache.phrases_for(dt, verify_hash=True)
        for ph in phrases:
            all_views.append(ph)
            owner_idxs.append(i)
        rerank_texts.append(
            f"{base_txt}\nUser intents: {' | '.join(phrases)}" if phrases else base_txt
        )
    return all_views, np.asarray(owner_idxs, dtype=np.int64), rerank_texts


def _select_hybrid_bm25_weight_on_train(
    dense_train_scores: np.ndarray,
    bm25_train_raw: np.ndarray,
    train_target_sets: Sequence[Sequence[int]],
    *,
    grid: Sequence[float] = (0.0, 0.05, 0.10, 0.15, 0.20),
) -> tuple[float, float]:
    """Select optional BM25 blend weight `w*` strictly on `train` via parameter-free MRR."""
    bm25_norm = bm25_train_raw / (bm25_train_raw + 10.0)
    best_w = 0.0
    best_mrr = -1.0
    for w in grid:
        blended = (1.0 - w) * dense_train_scores + w * bm25_norm if w > 0.0 else dense_train_scores
        mrr = symmetric_multi_target_mrr(blended, train_target_sets)
        if mrr > best_mrr + 1e-12:
            best_mrr = mrr
            best_w = float(w)
    return best_w, best_mrr


def _run_prefill_centering_vs_whitening_track(
    track_prefix: str,
    public_model_id: str,
    model_path_or_repo: str,
    denoised_tools: Sequence[DenoisedTool],
    train_id_queries: Sequence[str],
    train_id_target_idxs: Sequence[list[int]],
    test_all: Sequence[BenchmarkExample],
    raw_tool_tokens: Mapping[str, float],
    stage1_tool_tokens: Mapping[str, float],
    full_catalog_raw_tokens: float,
    *,
    top_k: int = 8,
    max_length: int = 512,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run unified `max_length=512` 4-step prefill ablation: Raw -> Denoised -> +Centering -> +Ridge Whitening."""
    _log(f"Running prefill ablation track: {public_model_id} (max_length={max_length})")
    encoder = Qwen4BPrefillEncoder(
        model_path_or_repo=model_path_or_repo,
        display_name=public_model_id,
        pooling="mean",
        max_length=max_length,
        batch_size=8,
    )
    try:
        tool_names = [d.name for d in denoised_tools]
        raw_texts = [d.raw_text for d in denoised_tools]
        den_texts = [d.routing_text for d in denoised_tools]
        test_queries = [e.query for e in test_all]

        t0 = time.perf_counter()
        doc_raw = encoder.encode_documents(raw_texts)
        t_raw = time.perf_counter() - t0

        t1 = time.perf_counter()
        doc_den = encoder.encode_documents(den_texts)
        t_den = time.perf_counter() - t1

        q_train = encoder.encode_queries(train_id_queries)
        tq0 = time.perf_counter()
        q_test = encoder.encode_queries(test_queries)
        q_ms = ((time.perf_counter() - tq0) * 1000.0) / max(len(test_queries), 1)

        centerer = OnlineRidgeWhitener(center=True, center_only=True).fit(doc_den)
        whitener = OnlineRidgeWhitener.fit_calibrated(
            doc_den,
            q_train,
            train_id_target_idxs,
            center=True,
        )

        crowding = {
            "model": public_model_id,
            "max_length": max_length,
            "embedding_dim": int(doc_den.shape[1]),
            "doc_raw_encode_s": round(t_raw, 2),
            "doc_denoised_encode_s": round(t_den, 2),
            "query_encode_ms_per_query": round(q_ms, 3),
            "calibrated_ridge_lambda_mrr": round(whitener.lambda_, 7),
            "raw": compute_crowding_metrics(doc_raw).__dict__,
            "denoised": compute_crowding_metrics(doc_den).__dict__,
            "denoised_centered_only": compute_crowding_metrics(centerer.transform(doc_den)).__dict__,
            "denoised_whitened": compute_crowding_metrics(whitener.transform(doc_den)).__dict__,
        }

        reports: list[dict[str, Any]] = []
        for arm_suffix, s_mat, extra in (
            ("raw", BaseEncoder.cosine_similarity(q_test, doc_raw), {"stage": "raw"}),
            ("denoised", BaseEncoder.cosine_similarity(q_test, doc_den), {"stage": "denoised"}),
            ("denoised_centered", centerer.score(q_test, doc_den), {"stage": "centering_only_P_eq_I"}),
            (
                "denoised_whitened",
                whitener.score(q_test, doc_den),
                {"stage": "online_ridge_whitened", "ridge_lambda_mrr": round(whitener.lambda_, 7)},
            ),
        ):
            preds = _run_topk_arm_from_scores(s_mat, tool_names, top_k, q_ms)
            reports.append(
                _evaluate_colloquial_arm(
                    f"{track_prefix}_{arm_suffix}_top{top_k}",
                    test_all,
                    preds,
                    raw_tool_tokens,
                    stage1_tool_tokens,
                    full_catalog_raw_tokens,
                    extra={"model": public_model_id, "top_k": top_k, "max_length": max_length, **extra},
                )
            )
        return reports, crowding
    finally:
        encoder.close()
        _clear_accel_memory()


def _run_3wall_funnel_evaluation(
    *,
    dataset_label: str,
    denoised_tools: Sequence[DenoisedTool],
    suite: BenchmarkSuite,
    enrichment_cache: EnrichmentCache,
    bge_encoder: BgeM3Encoder,
    reranker: BgeRerankerV2M3,
    raw_tool_tokens: Mapping[str, float],
    stage1_tool_tokens: Mapping[str, float],
    full_catalog_raw_tokens: float,
    top_k: int = 8,
    rerank_top_m: int = 20,
    alpha: float = 0.05,
    alpha_oov: float = 0.05,
) -> dict[str, Any]:
    """Run static slices + BM25 + full BGE-M3 3-Wall progression on a `BenchmarkSuite`."""
    tool_names = [d.name for d in denoised_tools]
    name_to_idx = {n: i for i, n in enumerate(tool_names)}
    raw_texts = [d.raw_text for d in denoised_tools]
    den_texts = [d.routing_text for d in denoised_tools]
    all_views, view_owner_idxs, rerank_texts = _build_multi_view_texts(denoised_tools, enrichment_cache)

    train_id = [e for e in suite.train if e.scenario != "oov_abstain"]
    cal_id_all = [e for e in suite.cal if e.scenario != "oov_abstain"]
    cal_id_atomic = [e for e in suite.cal if e.scenario != "oov_abstain" and len(e.target_tools) == 1]
    test_all = suite.test

    train_queries = [e.query for e in train_id]
    train_targets = [[name_to_idx[t] for t in e.target_tools] for e in train_id]
    cal_all_queries = [e.query for e in cal_id_all]
    cal_all_targets = [[name_to_idx[t] for t in e.target_tools] for e in cal_id_all]
    cal_atomic_queries = [e.query for e in cal_id_atomic]
    cal_atomic_targets = [[name_to_idx[t] for t in e.target_tools] for e in cal_id_atomic]
    test_queries = [e.query for e in test_all]

    arm_reports: list[dict[str, Any]] = []
    saved_predictions: dict[str, list[ArmPrediction]] = {}

    # ------------------------------------------------------------------
    # 1. Static Vertical Slices / Static Single-Server Baselines + BM25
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

    saved_predictions["static_slices_routed"] = routed_slice_preds
    arm_reports.append(
        _evaluate_colloquial_arm(
            "static_slices_routed",
            test_all,
            routed_slice_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"slice_count": len(slice_ids)},
        )
    )
    arm_reports.append(
        _evaluate_colloquial_arm(
            "static_slices_oracle",
            test_all,
            oracle_slice_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"slice_count": len(slice_ids)},
        )
    )

    for tag, corpus in (
        (f"raw_bm25_top{top_k}", raw_texts),
        (f"denoised_bm25_top{top_k}", den_texts),
    ):
        bm25 = BM25Scorer().fit(corpus)
        t0 = time.perf_counter()
        s_bm = bm25.score_queries(test_queries)
        bm_ms = ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
        preds_bm = _run_topk_arm_from_scores(s_bm, tool_names, top_k, bm_ms)
        saved_predictions[tag] = preds_bm
        arm_reports.append(
            _evaluate_colloquial_arm(
                tag,
                test_all,
                preds_bm,
                raw_tool_tokens,
                stage1_tool_tokens,
                full_catalog_raw_tokens,
                extra={"top_k": top_k},
            )
        )

    # ------------------------------------------------------------------
    # 2. BGE-M3 Unified max_length=512 Progression + Wall 1 / Wall 2 / Wall 3
    # ------------------------------------------------------------------
    _log(f"[{dataset_label}] Encoding raw ({len(raw_texts)}), denoised ({len(den_texts)}), and multi-view ({len(all_views)}) docs with BAAI/bge-m3...")
    t_enc = time.perf_counter()
    doc_raw = bge_encoder.encode_documents(raw_texts)
    t_doc_raw = time.perf_counter() - t_enc

    t_enc = time.perf_counter()
    view_vecs = bge_encoder.encode_documents(all_views)
    t_views = time.perf_counter() - t_enc
    primary_positions = [pos for pos, idx in enumerate(view_owner_idxs.tolist()) if pos == 0 or view_owner_idxs[pos - 1] != idx]
    doc_den = view_vecs[primary_positions]

    q_train = bge_encoder.encode_queries(train_queries)
    q_cal_all = bge_encoder.encode_queries(cal_all_queries)
    q_cal_atomic = bge_encoder.encode_queries(cal_atomic_queries)
    tq0 = time.perf_counter()
    q_test = bge_encoder.encode_queries(test_queries)
    q_encode_ms = ((time.perf_counter() - tq0) * 1000.0) / max(len(test_queries), 1)

    centerer = OnlineRidgeWhitener(center=True, center_only=True).fit(doc_den)
    whitener_single = OnlineRidgeWhitener.fit_calibrated(
        doc_den, q_train, train_targets, center=True
    )
    whitener_mv = OnlineRidgeWhitener.fit_calibrated(
        doc_den,
        q_train,
        train_targets,
        center=True,
        view_embeddings=view_vecs,
        view_tool_idxs=view_owner_idxs,
    )

    # Optional BM25 lexical blend weight selected strictly on `train` via MRR
    enriched_bm25_docs = [
        f"{dt.routing_text} {' '.join(enrichment_cache.phrases_for(dt, verify_hash=True))}"
        for dt in denoised_tools
    ]
    bm25_mv = BM25Scorer().fit(enriched_bm25_docs)
    s_mv_train_dense = whitener_mv.score_multi_view(q_train, view_vecs, view_owner_idxs, len(tool_names))
    bm25_train_raw = bm25_mv.score_queries(train_queries)
    best_bm25_w, best_train_mrr = _select_hybrid_bm25_weight_on_train(
        s_mv_train_dense, bm25_train_raw, train_targets
    )

    def _stage1_mv_scores(q_vecs: np.ndarray, q_strs: Sequence[str], *, use_hybrid_w: bool) -> np.ndarray:
        dense = whitener_mv.score_multi_view(q_vecs, view_vecs, view_owner_idxs, len(tool_names))
        if use_hybrid_w and best_bm25_w > 0.0:
            bm_raw = bm25_mv.score_queries(q_strs)
            bm_norm = bm_raw / (bm_raw + 10.0)
            return (1.0 - best_bm25_w) * dense + best_bm25_w * bm_norm
        return dense

    # Arm 5: Raw BGE-M3 Top-8
    t0 = time.perf_counter()
    s_raw_test = BaseEncoder.cosine_similarity(q_test, doc_raw)
    raw_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    raw_bge_preds = _run_topk_arm_from_scores(s_raw_test, tool_names, top_k, raw_ms)
    saved_predictions[f"bge_m3_raw_top{top_k}"] = raw_bge_preds
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"bge_m3_raw_top{top_k}",
            test_all,
            raw_bge_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"model": "BAAI/bge-m3", "top_k": top_k, "max_length": 512},
        )
    )

    # Arm 6: Stage-0 Denoised BGE-M3 Top-8
    t0 = time.perf_counter()
    s_den_test = BaseEncoder.cosine_similarity(q_test, doc_den)
    den_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"bge_m3_denoised_top{top_k}",
            test_all,
            _run_topk_arm_from_scores(s_den_test, tool_names, top_k, den_ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"model": "BAAI/bge-m3", "top_k": top_k, "max_length": 512},
        )
    )

    # Arm 7: Stage-0 Denoised + Centering-Only (P = I) Top-8
    t0 = time.perf_counter()
    s_cen_test = centerer.score(q_test, doc_den)
    cen_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"bge_m3_denoised_centered_top{top_k}",
            test_all,
            _run_topk_arm_from_scores(s_cen_test, tool_names, top_k, cen_ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={"model": "BAAI/bge-m3", "top_k": top_k, "stage": "centering_only_P_eq_I"},
        )
    )

    # Arm 8: Stage-0 Denoised + Online Ridge Whitening Top-8 (Without Multi-View Enrichment)
    t0 = time.perf_counter()
    s_whi_test = whitener_single.score(q_test, doc_den)
    whi_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"bge_m3_denoised_whitened_top{top_k}",
            test_all,
            _run_topk_arm_from_scores(s_whi_test, tool_names, top_k, whi_ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "model": "BAAI/bge-m3",
                "top_k": top_k,
                "enrichment": False,
                "ridge_lambda_mrr": round(whitener_single.lambda_, 7),
            },
        )
    )
    # Also compute Top-20 pool recall before vs after Wall 1 Enrichment!
    top20_before_enrich = _evaluate_colloquial_arm(
        "stage1_pool_top20_without_enrichment",
        test_all,
        _run_topk_arm_from_scores(s_whi_test, tool_names, rerank_top_m, whi_ms),
        raw_tool_tokens,
        stage1_tool_tokens,
        full_catalog_raw_tokens,
    )

    # Arm 9a: + Wall 1 Offline Multi-View Intent Enrichment (Pure Dense MaxSim, w_bm25=0) Top-8
    t0 = time.perf_counter()
    s_mv_pure_test = _stage1_mv_scores(q_test, test_queries, use_hybrid_w=False)
    mv_pure_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"bge_m3_wall1_multiview_dense_top{top_k}",
            test_all,
            _run_topk_arm_from_scores(s_mv_pure_test, tool_names, top_k, mv_pure_ms),
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "model": "BAAI/bge-m3",
                "enrichment_model": enrichment_cache.model_id,
                "total_views": int(view_vecs.shape[0]),
                "bm25_weight": 0.0,
                "ridge_lambda_mrr": round(whitener_mv.lambda_, 7),
            },
        )
    )

    # Arm 9b: Stage-1 Multi-View + Train-MRR Hybrid BM25 (if w* > 0, else equals 9a)
    t0 = time.perf_counter()
    s_stage1_test = _stage1_mv_scores(q_test, test_queries, use_hybrid_w=True)
    stage1_ms = q_encode_ms + ((time.perf_counter() - t0) * 1000.0) / max(len(test_queries), 1)
    if best_bm25_w > 0.0:
        arm_reports.append(
            _evaluate_colloquial_arm(
                f"bge_m3_wall1_multiview_hybrid_top{top_k}",
                test_all,
                _run_topk_arm_from_scores(s_stage1_test, tool_names, top_k, stage1_ms),
                raw_tool_tokens,
                stage1_tool_tokens,
                full_catalog_raw_tokens,
                extra={
                    "model": "BAAI/bge-m3",
                    "enrichment_model": enrichment_cache.model_id,
                    "bm25_weight_selected_on_train_mrr": best_bm25_w,
                    "train_mrr": round(best_train_mrr, 4),
                    "ridge_lambda_mrr": round(whitener_mv.lambda_, 7),
                },
            )
        )

    top20_after_enrich = _evaluate_colloquial_arm(
        "stage1_pool_top20_with_enrichment",
        test_all,
        _run_topk_arm_from_scores(s_stage1_test, tool_names, rerank_top_m, stage1_ms),
        raw_tool_tokens,
        stage1_tool_tokens,
        full_catalog_raw_tokens,
    )

    # ------------------------------------------------------------------
    # 3. Wall 2: Stage 1.5 Cross-Encoder Reranking (`BAAI/bge-reranker-v2-m3` on Top-20)
    # ------------------------------------------------------------------
    _log(f"[{dataset_label}] Reranking Stage-1 Top-{rerank_top_m} with BAAI/bge-reranker-v2-m3...")
    s_stage1_cal_all = _stage1_mv_scores(q_cal_all, cal_all_queries, use_hybrid_w=True)
    s_stage1_cal_atomic = _stage1_mv_scores(q_cal_atomic, cal_atomic_queries, use_hybrid_w=True)

    s_rerank_cal_all = reranker.rerank_stage1_matrix(
        cal_all_queries, s_stage1_cal_all, rerank_texts, pool_top_m=rerank_top_m
    )
    s_rerank_cal_atomic = reranker.rerank_stage1_matrix(
        cal_atomic_queries, s_stage1_cal_atomic, rerank_texts, pool_top_m=rerank_top_m
    )

    tr0 = time.perf_counter()
    s_rerank_test = reranker.rerank_stage1_matrix(
        test_queries, s_stage1_test, rerank_texts, pool_top_m=rerank_top_m
    )
    rerank_ms_per_q = stage1_ms + ((time.perf_counter() - tr0) * 1000.0) / max(len(test_queries), 1)

    # Arm 10: Wall 2 Stage-1.5 Reranker Top-8 (Fixed Top-8, before Conformal & Splitter)
    rerank_top8_preds = _run_topk_arm_from_scores(s_rerank_test, tool_names, top_k, rerank_ms_per_q)
    arm_reports.append(
        _evaluate_colloquial_arm(
            f"bge_m3_wall2_reranker_top{top_k}",
            test_all,
            rerank_top8_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "stage1_model": "BAAI/bge-m3",
                "reranker_model": "BAAI/bge-reranker-v2-m3",
                "rerank_pool_top_m": rerank_top_m,
                "top_k": top_k,
            },
        )
    )

    # Arm 11: Wall 2 + Conformal Gate WITHOUT Multi-Clause Splitter (exposes multi-tool dilation!)
    pruner_nosplit = ConformalPruner(
        alpha=alpha,
        alpha_oov=alpha_oov,
        score_mode="margin",
        oov_mode="max_score",
        stratify_by_spread=False,
    ).fit_calibration(s_rerank_cal_all, cal_all_targets)

    nosplit_preds: list[ArmPrediction] = []
    for i in range(len(test_queries)):
        tp0 = time.perf_counter()
        dec = pruner_nosplit.predict(s_rerank_test[i])
        p_ms = rerank_ms_per_q + (time.perf_counter() - tp0) * 1000.0
        nosplit_preds.append(
            ArmPrediction([tool_names[idx] for idx in dec.candidate_indices], dec.abstained, p_ms)
        )
    arm_reports.append(
        _evaluate_colloquial_arm(
            "bge_m3_wall2_conformal_no_splitter",
            test_all,
            nosplit_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "alpha": alpha,
                "alpha_oov": alpha_oov,
                "calibrated_on": f"all_id_cal_including_multi (n={len(cal_id_all)})",
                "q_prune": round(pruner_nosplit.q_prune_, 4),
                "q_oov": round(pruner_nosplit.q_oov_, 4),
            },
        )
    )

    # ------------------------------------------------------------------
    # 4. Wall 3: MultiClauseSplitter + Atomic Conformal & Boole Union (`mcp_sieve_v2_funnel`)
    # ------------------------------------------------------------------
    pruner_atomic = ConformalPruner(
        alpha=alpha,
        alpha_oov=alpha_oov,
        score_mode="margin",
        oov_mode="max_score",
        stratify_by_spread=False,
    ).fit_calibration(s_rerank_cal_atomic, cal_atomic_targets)

    splitter = MultiClauseSplitter()
    test_clause_lists: list[list[str]] = []
    multi_clause_flat: list[str] = []
    multi_q_offsets: dict[int, tuple[int, int]] = {}

    for qi, q_str in enumerate(test_queries):
        clauses = splitter.split(q_str)
        if not clauses:
            clauses = [q_str]
        test_clause_lists.append(clauses)
        if len(clauses) > 1:
            start_off = len(multi_clause_flat)
            multi_clause_flat.extend(clauses)
            multi_q_offsets[qi] = (start_off, len(multi_clause_flat))

    # Batch-score decomposed sub-clauses through identical Stage-1 + Stage-1.5 pipeline
    if multi_clause_flat:
        ts0 = time.perf_counter()
        q_sub_vecs = bge_encoder.encode_queries(multi_clause_flat)
        s1_sub = _stage1_mv_scores(q_sub_vecs, multi_clause_flat, use_hybrid_w=True)
        sr_sub = reranker.rerank_stage1_matrix(
            multi_clause_flat, s1_sub, rerank_texts, pool_top_m=rerank_top_m
        )
        sub_ms_per_clause = ((time.perf_counter() - ts0) * 1000.0) / len(multi_clause_flat)
    else:
        sr_sub = np.empty((0, len(tool_names)), dtype=np.float64)
        sub_ms_per_clause = rerank_ms_per_q

    funnel_preds: list[ArmPrediction] = []
    split_query_count = 0
    for qi in range(len(test_queries)):
        tp0 = time.perf_counter()
        if qi in multi_q_offsets:
            split_query_count += 1
            a_off, b_off = multi_q_offsets[qi]
            clause_mat = sr_sub[a_off:b_off]
            dec = pruner_atomic.predict_multi_clause(clause_mat)
            lat = sub_ms_per_clause * (b_off - a_off) + (time.perf_counter() - tp0) * 1000.0
        else:
            dec = pruner_atomic.predict(s_rerank_test[qi])
            lat = rerank_ms_per_q + (time.perf_counter() - tp0) * 1000.0
        funnel_preds.append(
            ArmPrediction([tool_names[idx] for idx in dec.candidate_indices], dec.abstained, lat)
        )

    saved_predictions["mcp_sieve_v2_funnel"] = funnel_preds
    arm_reports.append(
        _evaluate_colloquial_arm(
            "mcp_sieve_v2_funnel",
            test_all,
            funnel_preds,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
            extra={
                "stage1_model": "BAAI/bge-m3",
                "enrichment_model": enrichment_cache.model_id,
                "reranker_model": "BAAI/bge-reranker-v2-m3",
                "rerank_pool_top_m": rerank_top_m,
                "bm25_weight_selected_on_train_mrr": best_bm25_w,
                "alpha": alpha,
                "alpha_oov": alpha_oov,
                "score_mode": "margin",
                "oov_mode": "max_score",
                "calibrated_on": f"atomic_single_tool_id_cal (n={len(cal_id_atomic)})",
                "beta_coverage_lower_95": round(pruner_atomic.beta_lower_95_, 4),
                "q_prune_single": round(pruner_atomic.q_prune_, 4),
                "q_oov": round(pruner_atomic.q_oov_, 4),
                "test_queries_split_into_multi_clause": split_query_count,
            },
        )
    )

    # Alpha sweep on the full 3-stage funnel (0.02, 0.05, 0.10, 0.15)
    alpha_sweep: list[dict[str, Any]] = []
    for a_val in (0.02, 0.05, 0.10, 0.15):
        pr_a = ConformalPruner(
            alpha=a_val,
            alpha_oov=alpha_oov,
            score_mode="margin",
            oov_mode="max_score",
            stratify_by_spread=False,
        ).fit_calibration(s_rerank_cal_atomic, cal_atomic_targets)
        preds_a: list[ArmPrediction] = []
        for qi in range(len(test_queries)):
            if qi in multi_q_offsets:
                a_off, b_off = multi_q_offsets[qi]
                dec_a = pr_a.predict_multi_clause(sr_sub[a_off:b_off])
            else:
                dec_a = pr_a.predict(s_rerank_test[qi])
            preds_a.append(
                ArmPrediction([tool_names[idx] for idx in dec_a.candidate_indices], dec_a.abstained, rerank_ms_per_q)
            )
        ev_a = _evaluate_colloquial_arm(
            f"mcp_sieve_v2_funnel@a={a_val:.2f}",
            test_all,
            preds_a,
            raw_tool_tokens,
            stage1_tool_tokens,
            full_catalog_raw_tokens,
        )
        alpha_sweep.append(
            {
                "alpha": a_val,
                "beta_coverage_lower_95": round(pr_a.beta_lower_95_, 4),
                "id_zero_miss_recall": ev_a["id_zero_miss_recall"],
                "confused_pairs_top1_hit_rate": ev_a["confused_pairs_top1_hit_rate"],
                "confused_pairs_recall": ev_a["confused_pairs_recall"],
                "unsliced_longtail_recall": ev_a["unsliced_longtail_recall"],
                "cross_slice_multi_zero_miss_recall": ev_a["cross_slice_multi_zero_miss_recall"],
                "oov_abstention_rate": ev_a["oov_abstention_rate"],
                "oov_abstention_hard_near_domain": ev_a["oov_abstention_hard_near_domain"],
                "id_false_abstention_rate": ev_a["id_false_abstention_rate"],
                "mean_candidates_id": ev_a["mean_candidates_id"],
                "median_candidates_id": ev_a["median_candidates_id"],
                "p95_candidates_id": ev_a["p95_candidates_id"],
                "token_compression_pct_id_stage1_schema": ev_a["token_compression_pct_id_stage1_schema"],
            }
        )

    crowding_bge = {
        "model": "BAAI/bge-m3",
        "max_length": 512,
        "embedding_dim": int(doc_den.shape[1]),
        "doc_raw_encode_s": round(t_doc_raw, 2),
        "multi_view_encode_s": round(t_views, 2),
        "total_views": int(view_vecs.shape[0]),
        "query_encode_ms_per_query": round(q_encode_ms, 3),
        "rerank_top20_plus_stage1_ms_per_query": round(rerank_ms_per_q, 3),
        "calibrated_ridge_lambda_single_mrr": round(whitener_single.lambda_, 7),
        "calibrated_ridge_lambda_multiview_mrr": round(whitener_mv.lambda_, 7),
        "bm25_weight_selected_on_train_mrr": best_bm25_w,
        "raw": compute_crowding_metrics(doc_raw).__dict__,
        "denoised": compute_crowding_metrics(doc_den).__dict__,
        "denoised_centered_only": compute_crowding_metrics(centerer.transform(doc_den)).__dict__,
        "denoised_whitened": compute_crowding_metrics(whitener_single.transform(doc_den)).__dict__,
    }

    wall1_top20_ablation = {
        "pool_top_m": rerank_top_m,
        "without_enrichment": {
            "id_zero_miss_recall": top20_before_enrich["id_zero_miss_recall"],
            "unsliced_longtail_recall": top20_before_enrich["unsliced_longtail_recall"],
            "confused_pairs_recall": top20_before_enrich["confused_pairs_recall"],
            "cross_slice_multi_zero_miss_recall": top20_before_enrich["cross_slice_multi_zero_miss_recall"],
        },
        "with_offline_multiview_enrichment": {
            "id_zero_miss_recall": top20_after_enrich["id_zero_miss_recall"],
            "unsliced_longtail_recall": top20_after_enrich["unsliced_longtail_recall"],
            "confused_pairs_recall": top20_after_enrich["confused_pairs_recall"],
            "cross_slice_multi_zero_miss_recall": top20_after_enrich["cross_slice_multi_zero_miss_recall"],
        },
    }

    return {
        "arm_reports": arm_reports,
        "saved_predictions": saved_predictions,
        "crowding_bge": crowding_bge,
        "wall1_top20_pool_ablation": wall1_top20_ablation,
        "alpha_sweep": alpha_sweep,
    }


def _summarize_full_json_e2e_arm(
    test_examples: Sequence[BenchmarkExample],
    preds: Sequence[ArmPrediction],
    eval_outputs: Sequence[Mapping[str, Any]],
    schema_map: Mapping[str, Mapping[str, Any]],
    *,
    is_cloud_api: bool = False,
    input_price_per_mtok_usd: float = 0.27,
    cache_hit_input_price_per_mtok_usd: float = 0.07,
    output_price_per_mtok_usd: float = 1.10,
) -> dict[str, Any]:
    """Compute rigorous full-JSON E2E metrics across all 214 test queries (ID, 10%-OOV, raw mix)."""
    focus_clusters = ("vat", "iban", "dns", "sanctions")

    id_strict_hits: list[float] = []
    id_all_targets_hits: list[float] = []
    id_strict_schema_valid_hits: list[float] = []
    id_all_targets_schema_valid_hits: list[float] = []
    id_schema_valid: list[float] = []

    single_strict_hits: list[float] = []
    single_primary_covered: list[float] = []
    confused_strict_hits: list[float] = []
    focus_strict_hits: list[float] = []
    unsliced_strict_hits: list[float] = []

    multi_strict_hits: list[float] = []
    multi_all_targets_hits: list[float] = []
    multi_f1_scores: list[float] = []

    oov_correct_abstain: list[float] = []
    oov_hard_abstain: list[float] = []
    oov_general_abstain: list[float] = []
    oov_stage1_short_circuit: list[float] = []
    oov_schema_valid: list[float] = []

    prompt_tok_id: list[int] = []
    prompt_tok_oov: list[int] = []
    prompt_tok_all: list[int] = []
    comp_tok_id: list[int] = []
    comp_tok_oov: list[int] = []
    comp_tok_all: list[int] = []
    hit_tok_all: list[int] = []
    miss_tok_all: list[int] = []

    uncached_usd_id: list[float] = []
    uncached_usd_oov: list[float] = []
    actual_usd_id: list[float] = []
    actual_usd_oov: list[float] = []

    e2e_lat_id: list[float] = []
    e2e_lat_oov: list[float] = []
    e2e_lat_all: list[float] = []

    cluster_hits: dict[str, list[float]] = {}
    sample_failures: list[dict[str, Any]] = []

    for ex, pred, out in zip(test_examples, preds, eval_outputs):
        stage1_abstained = bool(pred.abstained or not pred.candidate_names)
        calls = list(out.get("calls") or [])
        sel_names = [str(c.get("name", "")) for c in calls if str(c.get("name", ""))]
        sel_set = set(sel_names)
        cand_set = set(pred.candidate_names)

        if stage1_abstained:
            schema_ok = True
            schema_errs: list[str] = []
        else:
            schema_ok, schema_errs = validate_calls_against_schemas(calls, schema_map, cand_set)
        schema_ok_f = 1.0 if schema_ok else 0.0

        p_tok = int(out.get("prompt_tokens", 0))
        c_tok = int(out.get("completion_tokens", 0))
        h_tok = int(out.get("prompt_cache_hit_tokens", 0))
        m_tok = int(out.get("prompt_cache_miss_tokens", p_tok))
        llm_ms = float(out.get("llm_latency_ms", 0.0))
        total_ms = float(pred.latency_ms) + llm_ms

        q_uncached_usd = (p_tok * input_price_per_mtok_usd + c_tok * output_price_per_mtok_usd) / 1_000_000.0
        q_actual_usd = (
            h_tok * cache_hit_input_price_per_mtok_usd
            + m_tok * input_price_per_mtok_usd
            + c_tok * output_price_per_mtok_usd
        ) / 1_000_000.0

        prompt_tok_all.append(p_tok)
        comp_tok_all.append(c_tok)
        hit_tok_all.append(h_tok)
        miss_tok_all.append(m_tok)
        e2e_lat_all.append(total_ms)

        if ex.scenario == "oov_abstain":
            ok_none = 1.0 if len(sel_names) == 0 else 0.0
            oov_correct_abstain.append(ok_none)
            oov_stage1_short_circuit.append(1.0 if stage1_abstained else 0.0)
            oov_schema_valid.append(schema_ok_f)
            prompt_tok_oov.append(p_tok)
            comp_tok_oov.append(c_tok)
            e2e_lat_oov.append(total_ms)
            uncached_usd_oov.append(q_uncached_usd)
            actual_usd_oov.append(q_actual_usd)
            if ex.metadata.get("is_hard_near_domain"):
                oov_hard_abstain.append(ok_none)
            else:
                oov_general_abstain.append(ok_none)
            if not ok_none and len(sample_failures) < 12:
                sample_failures.append(
                    {
                        "query_id": ex.query_id,
                        "scenario": ex.scenario,
                        "is_hard_near_domain": bool(ex.metadata.get("is_hard_near_domain")),
                        "expected": [],
                        "selected": sel_names,
                        "schema_valid": schema_ok,
                        "candidate_count": len(pred.candidate_names),
                    }
                )
            continue

        gold_set = set(ex.target_tools)
        strict_hit = 1.0 if sel_set == gold_set else 0.0
        all_cov_hit = 1.0 if gold_set.issubset(sel_set) else 0.0

        id_strict_hits.append(strict_hit)
        id_all_targets_hits.append(all_cov_hit)
        id_schema_valid.append(schema_ok_f)
        id_strict_schema_valid_hits.append(1.0 if (strict_hit and schema_ok) else 0.0)
        id_all_targets_schema_valid_hits.append(1.0 if (all_cov_hit and schema_ok) else 0.0)

        prompt_tok_id.append(p_tok)
        comp_tok_id.append(c_tok)
        e2e_lat_id.append(total_ms)
        uncached_usd_id.append(q_uncached_usd)
        actual_usd_id.append(q_actual_usd)

        if ex.scenario in ("confused_pairs", "unsliced_longtail"):
            single_strict_hits.append(strict_hit)
            single_primary_covered.append(all_cov_hit)
            if ex.scenario == "confused_pairs":
                confused_strict_hits.append(strict_hit)
                cid = str(ex.metadata.get("cluster_id", "other"))
                cluster_hits.setdefault(cid, []).append(strict_hit)
                if cid in focus_clusters:
                    focus_strict_hits.append(strict_hit)
            else:
                unsliced_strict_hits.append(strict_hit)
        elif ex.scenario == "cross_slice_multi":
            multi_strict_hits.append(strict_hit)
            multi_all_targets_hits.append(all_cov_hit)
            denom = len(sel_set) + len(gold_set)
            f1 = (2.0 * len(sel_set & gold_set) / denom) if denom > 0 else 0.0
            multi_f1_scores.append(f1)

        if (not all_cov_hit or not schema_ok) and len(sample_failures) < 12:
            sample_failures.append(
                {
                    "query_id": ex.query_id,
                    "scenario": ex.scenario,
                    "expected": list(ex.target_tools),
                    "selected": sel_names,
                    "all_targets_in_candidates": gold_set.issubset(cand_set),
                    "schema_valid": schema_ok,
                    "schema_errors": schema_errs[:3],
                    "candidate_count": len(pred.candidate_names),
                }
            )

    def _m(xs: Sequence[float]) -> float:
        return float(np.mean(xs)) if xs else 0.0

    id_strict = _m(id_strict_hits)
    id_all_cov = _m(id_all_targets_hits)
    id_strict_sv = _m(id_strict_schema_valid_hits)
    id_all_cov_sv = _m(id_all_targets_schema_valid_hits)
    oov_ok = _m(oov_correct_abstain)

    mean_ptok_id = _m(prompt_tok_id)
    mean_ptok_oov = _m(prompt_tok_oov)
    mean_ptok_all = _m(prompt_tok_all)
    mean_lat_id = _m(e2e_lat_id)
    mean_lat_oov = _m(e2e_lat_oov)

    out_summary: dict[str, Any] = {
        "evaluated_queries_total": len(test_examples),
        "evaluated_queries_id": len(id_strict_hits),
        "evaluated_queries_single_id": len(single_strict_hits),
        "evaluated_queries_multi_id": len(multi_strict_hits),
        "evaluated_queries_oov": len(oov_correct_abstain),
        # Accuracy: ID, single vs multi, OOV, 10%-OOV realistic traffic weighted, and raw test mix
        "id_strict_exact_accuracy": round(id_strict, 4),
        "id_all_targets_called_recall": round(id_all_cov, 4),
        "id_strict_and_schema_valid_accuracy": round(id_strict_sv, 4),
        "id_all_targets_and_schema_valid_accuracy": round(id_all_cov_sv, 4),
        "single_tool_id_strict_accuracy": round(_m(single_strict_hits), 4),
        "single_tool_id_target_covered_rate": round(_m(single_primary_covered), 4),
        "confused_pairs_strict_accuracy": round(_m(confused_strict_hits), 4),
        "focus_4_clusters_strict_accuracy": round(_m(focus_strict_hits), 4),
        "unsliced_longtail_strict_accuracy": round(_m(unsliced_strict_hits), 4),
        "cross_slice_multi_strict_exact_accuracy": round(_m(multi_strict_hits), 4),
        "cross_slice_multi_both_targets_called_rate": round(_m(multi_all_targets_hits), 4),
        "cross_slice_multi_f1": round(_m(multi_f1_scores), 4),
        "oov_correct_abstention_rate": round(oov_ok, 4),
        "oov_hard_near_domain_abstention_rate": round(_m(oov_hard_abstain), 4),
        "oov_general_abstention_rate": round(_m(oov_general_abstain), 4),
        "oov_stage1_short_circuit_rate": round(_m(oov_stage1_short_circuit), 4),
        # Dual overall totals requested by spec: OOV=10% realistic traffic + raw 214-query test mix
        "overall_strict_accuracy_oov_10pct_weighted": round(0.90 * id_strict + 0.10 * oov_ok, 4),
        "overall_target_coverage_accuracy_oov_10pct_weighted": round(0.90 * id_all_cov + 0.10 * oov_ok, 4),
        "overall_strict_schema_valid_oov_10pct_weighted": round(0.90 * id_strict_sv + 0.10 * oov_ok, 4),
        "overall_strict_accuracy_raw_test_mix": round(_m([*id_strict_hits, *oov_correct_abstain]), 4),
        "overall_target_coverage_accuracy_raw_test_mix": round(_m([*id_all_targets_hits, *oov_correct_abstain]), 4),
        "overall_strict_schema_valid_raw_test_mix": round(_m([*id_strict_schema_valid_hits, *oov_correct_abstain]), 4),
        # Schema compliance
        "schema_valid_rate_id": round(_m(id_schema_valid), 4),
        "schema_valid_rate_all": round(_m([*id_schema_valid, *oov_schema_valid]), 4),
        # Tokens & latency across all 3 weightings
        "mean_prompt_tokens_id": round(mean_ptok_id, 1),
        "mean_prompt_tokens_oov_10pct_weighted": round(0.90 * mean_ptok_id + 0.10 * mean_ptok_oov, 1),
        "mean_prompt_tokens_raw_test_mix": round(mean_ptok_all, 1),
        "total_prompt_tokens_raw_test_mix": int(sum(prompt_tok_all)),
        "total_completion_tokens_raw_test_mix": int(sum(comp_tok_all)),
        "mean_completion_tokens_raw_test_mix": round(_m(comp_tok_all), 1),
        "e2e_latency_p50_ms": round(float(np.percentile(e2e_lat_all, 50)) if e2e_lat_all else 0.0, 2),
        "e2e_latency_p95_ms": round(float(np.percentile(e2e_lat_all, 95)) if e2e_lat_all else 0.0, 2),
        "e2e_latency_mean_ms_raw_test_mix": round(_m(e2e_lat_all), 2),
        "e2e_latency_mean_ms_oov_10pct_weighted": round(0.90 * mean_lat_id + 0.10 * mean_lat_oov, 2),
        "confused_by_cluster_strict_accuracy": {
            cid: {"count": len(vals), "strict_accuracy": round(_m(vals), 4)}
            for cid, vals in sorted(cluster_hits.items())
        },
        "sample_failures": sample_failures,
    }

    if is_cloud_api:
        uncached_id_m = _m(uncached_usd_id)
        uncached_oov_m = _m(uncached_usd_oov)
        actual_id_m = _m(actual_usd_id)
        actual_oov_m = _m(actual_usd_oov)
        out_summary["cloud_api_billing"] = {
            "pricing_basis": {
                "input_cache_miss_usd_per_1m_tokens": input_price_per_mtok_usd,
                "input_cache_hit_usd_per_1m_tokens": cache_hit_input_price_per_mtok_usd,
                "output_usd_per_1m_tokens": output_price_per_mtok_usd,
                "rate_tier": "official_deepseek_v4_peak_standard_usd (off_peak_is_50pct_lower)",
            },
            "total_prompt_cache_hit_tokens": int(sum(hit_tok_all)),
            "total_prompt_cache_miss_tokens": int(sum(miss_tok_all)),
            "uncached_list_usd_total_214_queries": round(float(sum(uncached_usd_id) + sum(uncached_usd_oov)), 6),
            "actual_billed_usd_total_214_queries": round(float(sum(actual_usd_id) + sum(actual_usd_oov)), 6),
            "uncached_list_usd_per_1k_queries_oov_10pct_weighted": round(
                1000.0 * (0.90 * uncached_id_m + 0.10 * uncached_oov_m), 4
            ),
            "actual_billed_usd_per_1k_queries_oov_10pct_weighted": round(
                1000.0 * (0.90 * actual_id_m + 0.10 * actual_oov_m), 4
            ),
            "uncached_list_usd_per_1k_queries_raw_test_mix": round(
                1000.0 * _m([*uncached_usd_id, *uncached_usd_oov]), 4
            ),
            "actual_billed_usd_per_1k_queries_raw_test_mix": round(
                1000.0 * _m([*actual_usd_id, *actual_usd_oov]), 4
            ),
        }

    return out_summary


def _evaluate_mlx_arm_resilient(
    *,
    spec: ModelSpec,
    arm_label: str,
    arm_fingerprint: str,
    test_examples: Sequence[BenchmarkExample],
    preds: Sequence[ArmPrediction],
    schema_map: Mapping[str, Mapping[str, Any]],
    checkpoint_dir: Path | None,
    flush_every: int = 16,
    max_attempts: int = 8,
) -> list[dict[str, Any]]:
    """Evaluate one local MLX arm in an isolated worker subprocess with 16-query atomic checkpoints.

    Prevents any transient macOS `WindowServer` Metal command-buffer preemption
    (`kIOGPUCommandBufferCallbackErrorImpactingInteractivity`) from aborting a multi-hour
    benchmark run or corrupting the parent process's Metal queue.
    """
    items: list[dict[str, Any]] = []
    for ex, pred in zip(test_examples, preds):
        if pred.abstained or not pred.candidate_names:
            cands: list[Mapping[str, Any]] = []
        else:
            cands = [schema_map[n] for n in pred.candidate_names if n in schema_map]
        items.append({"query": ex.query, "candidates": list(cands)})

    if checkpoint_dir is None:
        mlx_eval = MLXToolCallEvaluator(
            model_path_or_repo=spec.local_path_or_repo or spec.public_model_id,
            display_name=spec.public_model_id,
            max_tokens=192,
        )
        try:
            return [mlx_eval.evaluate_query(it["query"], it["candidates"]) for it in items]
        finally:
            mlx_eval.close()
            _clear_accel_memory()

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    partial_path = checkpoint_dir / f"partial_{spec.slug}_{arm_label}_{arm_fingerprint}.json"
    job_path = checkpoint_dir / f"job_{spec.slug}_{arm_label}_{arm_fingerprint}.json"

    if partial_path.exists():
        existing = json.loads(partial_path.read_text(encoding="utf-8"))
        if isinstance(existing, list) and len(existing) == len(items):
            _log(f"[E2E:{spec.public_model_id}] Loaded completed arm checkpoint for {arm_label} ({len(existing)}/{len(items)})")
            return existing

    job_payload = {
        "model_path_or_repo": spec.local_path_or_repo or spec.public_model_id,
        "public_model_id": spec.public_model_id,
        "arm_label": arm_label,
        "partial_path": str(partial_path),
        "flush_every": flush_every,
        "items": items,
    }
    job_path.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")

    try:
        for attempt in range(1, max_attempts + 1):
            proc = subprocess.run(
                [sys.executable, "-m", "mcp_sifter.benchmark.eval_phase1c", "--mlx-worker", str(job_path)],
                check=False,
            )
            done_list: list[dict[str, Any]] = []
            if partial_path.exists():
                loaded_p = json.loads(partial_path.read_text(encoding="utf-8"))
                if isinstance(loaded_p, list):
                    done_list = loaded_p
            if proc.returncode == 0 and len(done_list) == len(items):
                return done_list
            _log(
                f"[E2E:{spec.public_model_id}] Worker attempt {attempt}/{max_attempts} on {arm_label} "
                f"exited rc={proc.returncode} at {len(done_list)}/{len(items)}; cooling Metal 3s and resuming..."
            )
            time.sleep(3.0)
        raise RuntimeError(
            f"MLX worker failed to complete {spec.public_model_id}/{arm_label} after {max_attempts} attempts."
        )
    finally:
        if job_path.exists():
            try:
                job_path.unlink()
            except OSError:
                pass


def _mlx_worker_main(job_file: str) -> int:
    job = json.loads(Path(job_file).read_text(encoding="utf-8"))
    partial_path = Path(job["partial_path"])
    items: list[dict[str, Any]] = list(job["items"])
    flush_every = max(1, int(job.get("flush_every", 16)))
    pub_id = str(job["public_model_id"])
    arm_label = str(job["arm_label"])

    outputs: list[dict[str, Any]] = []
    if partial_path.exists():
        prev = json.loads(partial_path.read_text(encoding="utf-8"))
        if isinstance(prev, list):
            outputs = prev

    start_idx = len(outputs)
    if start_idx >= len(items):
        return 0

    def _flush() -> None:
        tmp_p = partial_path.with_suffix(".json.tmp")
        tmp_p.write_text(json.dumps(outputs, ensure_ascii=False), encoding="utf-8")
        tmp_p.replace(partial_path)

    mlx_eval = MLXToolCallEvaluator(
        model_path_or_repo=str(job["model_path_or_repo"]),
        display_name=pub_id,
        max_tokens=192,
        prefill_step_size=384,
        inter_query_yield_s=0.008,
    )
    t_a = time.perf_counter()
    try:
        for idx in range(start_idx, len(items)):
            it = items[idx]
            outputs.append(mlx_eval.evaluate_query(str(it["query"]), list(it["candidates"])))
            done_n = idx + 1
            if done_n % flush_every == 0 or done_n == len(items):
                _flush()
            if done_n % 64 == 0 or done_n == len(items):
                _log(f"[E2E:{pub_id}] {arm_label}: {done_n}/{len(items)} (+{time.perf_counter() - t_a:.1f}s)")
    finally:
        if len(outputs) > start_idx:
            _flush()
        mlx_eval.close()
        _clear_accel_memory()
    return 0


def _run_model_e2e_arms(
    spec: ModelSpec,
    test_examples: Sequence[BenchmarkExample],
    arm_specs: Sequence[tuple[str, Sequence[ArmPrediction], bool]],
    raw_by_name: Mapping[str, dict[str, Any]],
    stage1_by_name: Mapping[str, dict[str, Any]],
    suite_sha256: str,
    *,
    checkpoint_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full-JSON E2E evaluation for one model across its assigned arms (with clean checkpointing)."""
    ckpt_file: Path | None = None
    arm_fingerprint = hashlib.sha256(
        json.dumps(
            {
                "model": spec.public_model_id,
                "suite_sha256": suite_sha256,
                "arms": [
                    (label, strip, [(p.candidate_names, p.abstained) for p in preds])
                    for label, preds, strip in arm_specs
                ],
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]

    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        ckpt_file = checkpoint_dir / f"e2e_{spec.slug}_{arm_fingerprint}.json"
        if ckpt_file.exists():
            cached = json.loads(ckpt_file.read_text(encoding="utf-8"))
            _log(f"[E2E:{spec.public_model_id}] Loaded verified checkpoint ({ckpt_file.name})")
            return _augment_ceiling_metrics(cached, arm_specs, test_examples)

    _log(f"[E2E:{spec.public_model_id}] Starting full-JSON E2E across {len(arm_specs)} arms (n={len(test_examples)} queries/arm)...")
    t_model = time.perf_counter()
    arms_out: dict[str, Any] = {}

    if spec.backend == "openai_compat":
        evaluator = OpenAICompatToolCallEvaluator(
            base_url=spec.api_base_url,
            model=spec.public_model_id,
            api_key_env=spec.api_key_env,
            display_name=spec.public_model_id,
            max_tokens=360,
        )
        try:
            for arm_label, preds, use_stage1_schema in arm_specs:
                schema_map = stage1_by_name if use_stage1_schema else raw_by_name
                batch_items: list[tuple[str, list[dict[str, Any]]]] = []
                for ex, pred in zip(test_examples, preds):
                    if pred.abstained or not pred.candidate_names:
                        batch_items.append((ex.query, []))
                    else:
                        cands = [schema_map[n] for n in pred.candidate_names if n in schema_map]
                        batch_items.append((ex.query, cands))
                t_a = time.perf_counter()
                eval_outputs = evaluator.evaluate_batch_concurrent(
                    batch_items, max_workers=spec.max_workers
                )
                _log(
                    f"[E2E:{spec.public_model_id}] Finished arm {arm_label} in {time.perf_counter() - t_a:.1f}s"
                )
                arms_out[arm_label] = _summarize_full_json_e2e_arm(
                    test_examples,
                    preds,
                    eval_outputs,
                    schema_map,
                    is_cloud_api=True,
                    input_price_per_mtok_usd=evaluator.input_price_per_mtok_usd,
                    cache_hit_input_price_per_mtok_usd=evaluator.cache_hit_input_price_per_mtok_usd,
                    output_price_per_mtok_usd=evaluator.output_price_per_mtok_usd,
                )
                arms_out[arm_label]["schema_representation"] = (
                    "stage1_denoised_mcp_json" if use_stage1_schema else "verbatim_upstream_full_mcp_json"
                )
        finally:
            evaluator.close()
    else:
        for arm_label, preds, use_stage1_schema in arm_specs:
            schema_map = stage1_by_name if use_stage1_schema else raw_by_name
            eval_outputs = _evaluate_mlx_arm_resilient(
                spec=spec,
                arm_label=arm_label,
                arm_fingerprint=arm_fingerprint,
                test_examples=test_examples,
                preds=preds,
                schema_map=schema_map,
                checkpoint_dir=checkpoint_dir,
            )
            arms_out[arm_label] = _summarize_full_json_e2e_arm(
                test_examples,
                preds,
                eval_outputs,
                schema_map,
                is_cloud_api=False,
            )
            arms_out[arm_label]["schema_representation"] = (
                "stage1_denoised_mcp_json" if use_stage1_schema else "verbatim_upstream_full_mcp_json"
            )

    # Compute token & cloud cost deltas vs bge_m3_raw_top8 (and static_slices_routed if present)
    raw_ref = arms_out.get("bge_m3_raw_top8", {})
    slice_ref = arms_out.get("static_slices_routed", {})
    for arm_label, st in arms_out.items():
        if raw_ref:
            for key_tok, out_key in (
                ("mean_prompt_tokens_oov_10pct_weighted", "prompt_token_savings_vs_raw_top8_oov_10pct_pct"),
                ("mean_prompt_tokens_raw_test_mix", "prompt_token_savings_vs_raw_top8_raw_mix_pct"),
                ("mean_prompt_tokens_id", "prompt_token_savings_vs_raw_top8_id_pct"),
            ):
                base_v = float(raw_ref.get(key_tok, 0.0))
                st[out_key] = round(100.0 * (1.0 - float(st[key_tok]) / base_v), 2) if base_v > 0 else 0.0

            if "cloud_api_billing" in st and "cloud_api_billing" in raw_ref:
                cb = st["cloud_api_billing"]
                rb = raw_ref["cloud_api_billing"]
                for cost_k, sav_k in (
                    ("uncached_list_usd_per_1k_queries_oov_10pct_weighted", "uncached_usd_savings_vs_raw_top8_oov_10pct_pct"),
                    ("actual_billed_usd_per_1k_queries_oov_10pct_weighted", "actual_billed_usd_savings_vs_raw_top8_oov_10pct_pct"),
                    ("uncached_list_usd_per_1k_queries_raw_test_mix", "uncached_usd_savings_vs_raw_top8_raw_mix_pct"),
                    ("actual_billed_usd_per_1k_queries_raw_test_mix", "actual_billed_usd_savings_vs_raw_top8_raw_mix_pct"),
                ):
                    bv = float(rb.get(cost_k, 0.0))
                    cb[sav_k] = round(100.0 * (1.0 - float(cb[cost_k]) / bv), 2) if bv > 0 else 0.0

        if slice_ref:
            base_sv = float(slice_ref.get("mean_prompt_tokens_oov_10pct_weighted", 0.0))
            st["prompt_token_savings_vs_static_slices_oov_10pct_pct"] = (
                round(100.0 * (1.0 - float(st["mean_prompt_tokens_oov_10pct_weighted"]) / base_sv), 2)
                if base_sv > 0
                else 0.0
            )

    model_payload = {
        "downstream_llm": spec.public_model_id,
        "backend": spec.backend,
        "params_b": spec.params_b,
        "quantization": spec.quantization,
        "decoding": "greedy_temp_0.0_full_mcp_json",
        "wall_seconds": round(time.perf_counter() - t_model, 2),
        "arms": arms_out,
    }
    if ckpt_file is not None:
        ser = json.dumps(model_payload, indent=2, ensure_ascii=False)
        assert_clean_public_artifact(ser, api_key_env=spec.api_key_env)
        ckpt_file.write_text(ser + "\n", encoding="utf-8")
    return _augment_ceiling_metrics(model_payload, arm_specs, test_examples)


def _augment_ceiling_metrics(
    model_payload: dict[str, Any],
    arm_specs: Sequence[tuple[str, Sequence[ArmPrediction], bool]],
    test_examples: Sequence[BenchmarkExample],
) -> dict[str, Any]:
    """Attach explicit retrieval recall ceilings & conditional LLM selection rate `P(Exact | Y <= C)`."""
    id_examples = [
        (i, ex) for i, ex in enumerate(test_examples) if ex.scenario != "oov_abstain"
    ]
    for arm_label, preds, _ in arm_specs:
        st = model_payload.get("arms", {}).get(arm_label)
        if not isinstance(st, dict):
            continue
        retrieved_hits = [
            1.0
            if (not preds[i].abstained and set(ex.target_tools).issubset(set(preds[i].candidate_names)))
            else 0.0
            for i, ex in id_examples
        ]
        ceil_id = float(np.mean(retrieved_hits)) if retrieved_hits else 0.0
        id_exact = float(st.get("id_strict_exact_accuracy", 0.0))
        st["retrieval_ceiling_id"] = round(ceil_id, 4)
        st["retrieval_ceiling_oov_10pct_weighted"] = round(0.90 * ceil_id + 0.10 * 1.0, 4)
        st["conditional_id_exact_given_retrieved"] = (
            round(min(id_exact / ceil_id, 1.0), 4) if ceil_id > 0 else 0.0
        )
    return model_payload


def _run_plain_and_multi_clause_stress_test(
    *,
    sip_denoised: Sequence[DenoisedTool],
    sip_suite: BenchmarkSuite,
    sip_enrich_cache: EnrichmentCache,
    bge_model: str,
    reranker_model: str,
    top_k: int,
    rerank_top_m: int,
    alpha: float,
    alpha_oov: float,
    run_cloud_e2e: bool,
    deepseek_base_url: str,
    deepseek_api_key_env: str,
    deepseek_workers: int,
    checkpoint_dir: Path | None,
) -> dict[str, Any]:
    """Evaluate 100% de-templated plain-'and' 2-tool queries (`{a} and {b}`) to audit splitter generalization."""
    multi_test = [e for e in sip_suite.test if e.scenario == "cross_slice_multi"]
    single_test = [e for e in sip_suite.test if len(e.target_tools) == 1]
    oov_test = [e for e in sip_suite.test if e.scenario == "oov_abstain"]

    plain_examples: list[BenchmarkExample] = []
    for j, ex in enumerate(multi_test):
        ta, tb = ex.target_tools
        ca = (
            INDEPENDENT_SLICED_CLAUSES[ta]
            if ta in INDEPENDENT_SLICED_CLAUSES
            else _to_lower_clause(INDEPENDENT_LONGTAIL_QUERIES[ta])
        )
        cb = (
            INDEPENDENT_SLICED_CLAUSES[tb]
            if tb in INDEPENDENT_SLICED_CLAUSES
            else _to_lower_clause(INDEPENDENT_LONGTAIL_QUERIES[tb])
        )
        sep = " and " if j % 2 == 0 else ", and "
        q_plain = f"{_to_cap_clause(ca)}{sep}{_to_lower_clause(cb)}."
        plain_examples.append(
            BenchmarkExample(
                query_id=f"plain_and_multi_test_{j:03d}",
                split="test",
                scenario="cross_slice_multi",
                query=q_plain,
                target_tools=[ta, tb],
                metadata=dict(ex.metadata),
            )
        )

    splitter = MultiClauseSplitter()
    plain_split_cnt = sum(1 for e in plain_examples if len(splitter.split(e.query)) >= 2)
    single_split_cnt = sum(1 for e in single_test if len(splitter.split(e.query)) >= 2)
    oov_split_cnt = sum(1 for e in oov_test if len(splitter.split(e.query)) >= 2)

    stress_fp = hashlib.sha256(
        json.dumps([e.to_dict() for e in plain_examples], sort_keys=True).encode("utf-8")
    ).hexdigest()[:16]
    stress_ckpt = (checkpoint_dir / f"plain_and_stress_{stress_fp}.json") if checkpoint_dir else None
    if stress_ckpt is not None and stress_ckpt.exists():
        cached_st = json.loads(stress_ckpt.read_text(encoding="utf-8"))
        if (not run_cloud_e2e) or ("deepseek_flash_e2e" in cached_st):
            _log(f"Loaded verified plain-'and' stress test checkpoint ({stress_ckpt.name})")
            return cached_st

    _log("Running 45-query 100% plain-'and' de-templated multi-tool generalization stress test...")
    tool_names = [d.name for d in sip_denoised]
    name_to_idx = {n: i for i, n in enumerate(tool_names)}
    raw_texts = [d.raw_text for d in sip_denoised]
    all_views, view_owner_idxs, rerank_texts = _build_multi_view_texts(sip_denoised, sip_enrich_cache)

    train_id = [e for e in sip_suite.train if e.scenario != "oov_abstain"]
    cal_all = [e for e in sip_suite.cal if e.scenario != "oov_abstain"]
    cal_atomic = [e for e in sip_suite.cal if e.scenario != "oov_abstain" and len(e.target_tools) == 1]

    bge_enc = BgeM3Encoder(model_name=bge_model, max_length=512, batch_size=32)
    reranker = BgeRerankerV2M3(model_name=reranker_model, max_length=512, batch_size=64, pool_top_m=rerank_top_m)
    try:
        doc_raw = bge_enc.encode_documents(raw_texts)
        view_vecs = bge_enc.encode_documents(all_views)
        prim_pos = [pos for pos, idx in enumerate(view_owner_idxs.tolist()) if pos == 0 or view_owner_idxs[pos - 1] != idx]
        doc_den = view_vecs[prim_pos]

        q_tr = bge_enc.encode_queries([e.query for e in train_id])
        t_tr = [[name_to_idx[t] for t in e.target_tools] for e in train_id]
        whi_mv = OnlineRidgeWhitener.fit_calibrated(
            doc_den, q_tr, t_tr, center=True, view_embeddings=view_vecs, view_tool_idxs=view_owner_idxs
        )
        bm25_mv = BM25Scorer().fit(
            [f"{dt.routing_text} {' '.join(sip_enrich_cache.phrases_for(dt, verify_hash=True))}" for dt in sip_denoised]
        )
        best_w, _ = _select_hybrid_bm25_weight_on_train(
            whi_mv.score_multi_view(q_tr, view_vecs, view_owner_idxs, len(tool_names)),
            bm25_mv.score_queries([e.query for e in train_id]),
            t_tr,
        )

        def _s1_mv(qv: np.ndarray, qs: Sequence[str]) -> np.ndarray:
            d_s = whitener_scores = whi_mv.score_multi_view(qv, view_vecs, view_owner_idxs, len(tool_names))
            del whitener_scores
            if best_w > 0.0:
                bm = bm25_mv.score_queries(qs)
                return (1.0 - best_w) * d_s + best_w * (bm / (bm + 10.0))
            return d_s

        cal_all_q = [e.query for e in cal_all]
        cal_all_t = [[name_to_idx[t] for t in e.target_tools] for e in cal_all]
        cal_at_q = [e.query for e in cal_atomic]
        cal_at_t = [[name_to_idx[t] for t in e.target_tools] for e in cal_atomic]

        sr_cal_all = reranker.rerank_stage1_matrix(
            cal_all_q, _s1_mv(bge_enc.encode_queries(cal_all_q), cal_all_q), rerank_texts, pool_top_m=rerank_top_m
        )
        sr_cal_at = reranker.rerank_stage1_matrix(
            cal_at_q, _s1_mv(bge_enc.encode_queries(cal_at_q), cal_at_q), rerank_texts, pool_top_m=rerank_top_m
        )
        pr_nosplit = ConformalPruner(alpha=alpha, alpha_oov=alpha_oov, score_mode="margin", oov_mode="max_score").fit_calibration(sr_cal_all, cal_all_t)
        pr_atomic = ConformalPruner(alpha=alpha, alpha_oov=alpha_oov, score_mode="margin", oov_mode="max_score").fit_calibration(sr_cal_at, cal_at_t)

        plain_qs = [e.query for e in plain_examples]
        qp_vecs = bge_enc.encode_queries(plain_qs)
        s_raw = BaseEncoder.cosine_similarity(qp_vecs, doc_raw)
        sr_plain = reranker.rerank_stage1_matrix(plain_qs, _s1_mv(qp_vecs, plain_qs), rerank_texts, pool_top_m=rerank_top_m)

        raw_preds = _run_topk_arm_from_scores(s_raw, tool_names, top_k, 1.0)
        nosplit_preds = [
            ArmPrediction([tool_names[idx] for idx in dec.candidate_indices], dec.abstained, 1.0)
            for dec in (pr_nosplit.predict(sr_plain[i]) for i in range(len(plain_qs)))
        ]

        # Upgraded plain-'and' MultiClauseSplitter funnel
        sub_flat: list[str] = []
        offsets: dict[int, tuple[int, int]] = {}
        for qi, qs in enumerate(plain_qs):
            cls_list = splitter.split(qs)
            if len(cls_list) > 1:
                a0 = len(sub_flat)
                sub_flat.extend(cls_list)
                offsets[qi] = (a0, len(sub_flat))
        sr_sub = (
            reranker.rerank_stage1_matrix(sub_flat, _s1_mv(bge_enc.encode_queries(sub_flat), sub_flat), rerank_texts, pool_top_m=rerank_top_m)
            if sub_flat
            else np.empty((0, len(tool_names)))
        )
        funnel_preds: list[ArmPrediction] = []
        for qi in range(len(plain_qs)):
            dec = pr_atomic.predict_multi_clause(sr_sub[offsets[qi][0] : offsets[qi][1]]) if qi in offsets else pr_atomic.predict(sr_plain[qi])
            funnel_preds.append(ArmPrediction([tool_names[idx] for idx in dec.candidate_indices], dec.abstained, 1.0))
    finally:
        reranker.close()
        bge_enc.close()
        _clear_accel_memory()

    def _ret_stats(preds: Sequence[ArmPrediction]) -> dict[str, Any]:
        hits = [
            1.0 if (not p.abstained and set(ex.target_tools).issubset(set(p.candidate_names))) else 0.0
            for ex, p in zip(plain_examples, preds)
        ]
        c_lens = [len(p.candidate_names) for p in preds]
        return {
            "both_targets_recall": round(float(np.mean(hits)), 4),
            "mean_candidates": round(float(np.mean(c_lens)), 2),
        }

    stress_out: dict[str, Any] = {
        "description": "45 held-out 2-tool test queries joined strictly with plain 'and' / ', and' (zero discourse-template markers)",
        "query_count": len(plain_examples),
        "splitter_audit": {
            "plain_and_multi_split_rate": round(plain_split_cnt / max(len(plain_examples), 1), 4),
            "single_tool_test_split_rate": round(single_split_cnt / max(len(single_test), 1), 4),
            "oov_test_split_rate": round(oov_split_cnt / max(len(oov_test), 1), 4),
        },
        "retrieval": {
            f"bge_m3_raw_top{top_k}": _ret_stats(raw_preds),
            "bge_m3_wall2_conformal_no_splitter": _ret_stats(nosplit_preds),
            "mcp_sieve_v2_funnel_plain_and_splitter": _ret_stats(funnel_preds),
        },
    }

    if run_cloud_e2e:
        raw_by_name = {d.name: d.raw_tool for d in sip_denoised}
        s1_by_name = {d.name: d.stage1_schema for d in sip_denoised}
        ds_eval = OpenAICompatToolCallEvaluator(
            base_url=deepseek_base_url,
            model="deepseek-flash",
            api_key_env=deepseek_api_key_env,
            display_name="deepseek-flash",
        )
        e2e_res: dict[str, Any] = {}
        for albl, p_list, use_s1 in (
            (f"bge_m3_raw_top{top_k}", raw_preds, False),
            ("mcp_sieve_v2_funnel_plain_and_splitter", funnel_preds, True),
        ):
            smap = s1_by_name if use_s1 else raw_by_name
            batch = [
                (ex.query, [] if (p.abstained or not p.candidate_names) else [smap[n] for n in p.candidate_names if n in smap])
                for ex, p in zip(plain_examples, p_list)
            ]
            outs = ds_eval.evaluate_batch_concurrent(batch, max_workers=deepseek_workers)
            sm = _summarize_full_json_e2e_arm(plain_examples, p_list, outs, smap, is_cloud_api=True)
            e2e_res[albl] = {
                "strict_exact_accuracy": sm["cross_slice_multi_strict_exact_accuracy"],
                "both_targets_called_rate": sm["cross_slice_multi_both_targets_called_rate"],
                "f1": sm["cross_slice_multi_f1"],
                "schema_valid_rate": sm["schema_valid_rate_id"],
                "mean_prompt_tokens": sm["mean_prompt_tokens_id"],
            }
        stress_out["deepseek_flash_e2e"] = e2e_res

    if stress_ckpt is not None:
        ser = json.dumps(stress_out, indent=2, ensure_ascii=False)
        assert_clean_public_artifact(ser, api_key_env=deepseek_api_key_env)
        stress_ckpt.write_text(ser + "\n", encoding="utf-8")
    return stress_out


def run_phase1c_full_suite(
    catalog_path: str | Path,
    slices_manifest_path: str | Path,
    *,
    enrichment_model_path: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    enrichment_public_id: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    catalog1010_enrichment_cache_path: str | Path | None = None,
    multiserver_enrichment_cache_path: str | Path | None = None,
    bge_model: str = "BAAI/bge-m3",
    reranker_model: str = "BAAI/bge-reranker-v2-m3",
    qwen3_4b_bf16_path: str = "Qwen/Qwen3-4B",
    qwen35_4b_4bit_path: str = "mlx-community/Qwen3.5-4B-MLX-4bit",
    qwen35_9b_4bit_path: str | None = None,
    qwen35_9b_8bit_path: str | None = None,
    qwen3_14b_4bit_path: str | None = None,
    run_deepseek_cloud: bool = False,
    deepseek_base_url: str = "https://api.deepseek.com",
    deepseek_model: str = "deepseek-flash",
    deepseek_models: Sequence[str] | None = None,
    deepseek_api_key_env: str = "DEEPSEEK_API_KEY",
    deepseek_workers: int = 6,
    top_k: int = 8,
    rerank_top_m: int = 20,
    alpha: float = 0.05,
    alpha_oov: float = 0.05,
    seed: int = 20261230,
    catalog1010_output_json_path: str | Path | None = None,
    multiserver_output_json_path: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run the complete Phase 1C (v0.2.1) benchmark suite across Catalog-1010 & Multi-Server OSS."""
    t_start = time.perf_counter()

    # ------------------------------------------------------------------
    # Stage 0: Load & Audit Both Catalogs + Build De-Greenhoused Suites
    # ------------------------------------------------------------------
    loaded_sip = load_catalog(catalog_path)
    sip_denoiser = SchemaDenoiser()
    sip_audit, sip_denoised = sip_denoiser.audit(loaded_sip.tools, compute_crowding=True)
    sip_suite = build_degreenhoused_catalog1010_benchmark(
        catalog_path=catalog_path,
        slices_manifest_path=slices_manifest_path,
        seed=seed,
    )

    ms_tools, ms_suite = build_multiserver_benchmark(seed=seed)
    ms_denoiser = SchemaDenoiser()
    ms_audit, ms_denoised = ms_denoiser.audit(ms_tools, compute_crowding=True)

    # ------------------------------------------------------------------
    # Stage A: Offline Zero-Leakage Multi-View Intent Enrichment (Wall 1)
    # ------------------------------------------------------------------
    sip_existing = (
        EnrichmentCache.load(catalog1010_enrichment_cache_path)
        if catalog1010_enrichment_cache_path and Path(catalog1010_enrichment_cache_path).exists()
        else None
    )
    ms_existing = (
        EnrichmentCache.load(multiserver_enrichment_cache_path)
        if multiserver_enrichment_cache_path and Path(multiserver_enrichment_cache_path).exists()
        else None
    )

    pub_enrich_id = canonicalize_public_model_id(enrichment_model_path, enrichment_public_id)
    enricher = MLXIndexEnricher(
        enrichment_model_path,
        public_model_id=pub_enrich_id,
        phrases_per_tool=4,
        batch_size=16,
    )
    try:
        _log(f"Enriching Catalog-1010 1,010-tool catalog via {pub_enrich_id} (offline index-time, zero query contact)...")
        sip_enrich_cache = enricher.enrich_catalog(
            sip_denoised,
            catalog_sha256=loaded_sip.source_sha256 or "",
            existing_cache=sip_existing,
            cache_out_path=catalog1010_enrichment_cache_path,
            progress_callback=lambda done, tot: _log(f"  Catalog-1010 enrichment: {done}/{tot}") if (done % 160 == 0 or done == tot) else None,
        )
        _log(f"Enriching Multi-Server 240-tool catalog via {pub_enrich_id}...")
        ms_enrich_cache = enricher.enrich_catalog(
            ms_denoised,
            catalog_sha256=sha256_canonical(ms_tools),
            existing_cache=ms_existing,
            cache_out_path=multiserver_enrichment_cache_path,
            progress_callback=lambda done, tot: _log(f"  Multi-Server enrichment: {done}/{tot}") if (done % 120 == 0 or done == tot) else None,
        )
    finally:
        enricher.close()
        _clear_accel_memory()

    # Verify clean hygiene on saved enrichment caches
    for c_path in (catalog1010_enrichment_cache_path, multiserver_enrichment_cache_path):
        if c_path and Path(c_path).exists():
            assert_clean_public_artifact(Path(c_path).read_text(encoding="utf-8"), api_key_env=deepseek_api_key_env)

    # ------------------------------------------------------------------
    # Stage B & C: Load BGE-M3 + BGE-Reranker-v2-m3 Once -> Run Both Suites -> Free Memory
    # ------------------------------------------------------------------
    sip_raw_tok = {d.name: float(estimate_tokens(compact_json_chars(d.raw_tool))) for d in sip_denoised}
    sip_s1_tok = {d.name: float(estimate_tokens(compact_json_chars(d.stage1_schema))) for d in sip_denoised}
    ms_raw_tok = {d.name: float(estimate_tokens(compact_json_chars(d.raw_tool))) for d in ms_denoised}
    ms_s1_tok = {d.name: float(estimate_tokens(compact_json_chars(d.stage1_schema))) for d in ms_denoised}

    ckpt_path = Path(checkpoint_dir) if checkpoint_dir else None
    suite_sha = str(sip_suite.manifest["hashes"]["suite_sha256"])
    stage_b_fp = hashlib.sha256(
        json.dumps(
            {
                "suite_sha": suite_sha,
                "sip_enrich_sha": sha256_canonical(sip_enrich_cache.to_dict()),
                "top_k": top_k,
                "rerank_top_m": rerank_top_m,
                "alpha": alpha,
                "alpha_oov": alpha_oov,
            },
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:16]
    stage_b_ckpt = (ckpt_path / f"stage_b_sip_{stage_b_fp}.json") if ckpt_path else None

    need_ms = True
    multiserver_result: dict[str, Any] | None = None
    if multiserver_output_json_path and Path(multiserver_output_json_path).exists():
        try:
            existing_ms = json.loads(Path(multiserver_output_json_path).read_text(encoding="utf-8"))
            if (
                existing_ms.get("dataset_manifest", {}).get("hashes", {}).get("suite_sha256")
                == ms_suite.manifest["hashes"]["suite_sha256"]
                and existing_ms.get("offline_enrichment_summary", {}).get("cache_sha256")
                == sha256_canonical(ms_enrich_cache.to_dict())
            ):
                multiserver_result = existing_ms
                need_ms = False
                _log(f"Loaded verified Multi-Server 240-tool results from {multiserver_output_json_path}")
        except Exception:
            need_ms = True

    if stage_b_ckpt is not None and stage_b_ckpt.exists() and not need_ms:
        _log(f"Loaded verified Stage-B Catalog-1010 retrieval & prefill checkpoint ({stage_b_ckpt.name})")
        sb = json.loads(stage_b_ckpt.read_text(encoding="utf-8"))
        sip_funnel = {
            "arm_reports": sb["arm_reports"],
            "saved_predictions": {
                k: [ArmPrediction(**row) for row in rows]
                for k, rows in sb["saved_predictions"].items()
            },
            "crowding_bge": sb["crowding_bge"],
            "wall1_top20_pool_ablation": sb["wall1_top20_pool_ablation"],
            "alpha_sweep": sb["alpha_sweep"],
        }
        q3_arms = sb["q3_arms"]
        q3_crowding = sb["q3_crowding"]
        q35_arms = sb["q35_arms"]
        q35_crowding = sb["q35_crowding"]
    else:
        bge_enc = BgeM3Encoder(model_name=bge_model, max_length=512, batch_size=32)
        reranker = BgeRerankerV2M3(model_name=reranker_model, max_length=512, batch_size=64, pool_top_m=rerank_top_m)
        try:
            sip_funnel = _run_3wall_funnel_evaluation(
                dataset_label="Catalog-1010-1010",
                denoised_tools=sip_denoised,
                suite=sip_suite,
                enrichment_cache=sip_enrich_cache,
                bge_encoder=bge_enc,
                reranker=reranker,
                raw_tool_tokens=sip_raw_tok,
                stage1_tool_tokens=sip_s1_tok,
                full_catalog_raw_tokens=float(sip_audit.raw_estimated_tokens),
                top_k=top_k,
                rerank_top_m=rerank_top_m,
                alpha=alpha,
                alpha_oov=alpha_oov,
            )
            if need_ms:
                ms_funnel = _run_3wall_funnel_evaluation(
                    dataset_label="MultiServer-240",
                    denoised_tools=ms_denoised,
                    suite=ms_suite,
                    enrichment_cache=ms_enrich_cache,
                    bge_encoder=bge_enc,
                    reranker=reranker,
                    raw_tool_tokens=ms_raw_tok,
                    stage1_tool_tokens=ms_s1_tok,
                    full_catalog_raw_tokens=float(ms_audit.raw_estimated_tokens),
                    top_k=top_k,
                    rerank_top_m=rerank_top_m,
                    alpha=alpha,
                    alpha_oov=alpha_oov,
                )
                multiserver_result = {
                    "phase": "1C-v0.2.1-multiserver-oss-generalization",
                    "dataset_manifest": ms_suite.manifest,
                    "stage0_audit": ms_audit.to_dict(),
                    "offline_enrichment_summary": {
                        "model_id": ms_enrich_cache.model_id,
                        "tool_count": len(ms_enrich_cache.entries),
                        "phrases_per_tool_target": ms_enrich_cache.phrases_per_tool,
                        "mean_phrases_per_tool": ms_enrich_cache.to_dict()["mean_phrases_per_tool"],
                        "generation_seconds": round(ms_enrich_cache.generation_seconds, 2),
                        "cache_sha256": sha256_canonical(ms_enrich_cache.to_dict()),
                        "zero_query_leakage": True,
                    },
                    "wall1_top20_pool_ablation": ms_funnel["wall1_top20_pool_ablation"],
                    "crowding_bge_m3": ms_funnel["crowding_bge"],
                    "arms": ms_funnel["arm_reports"],
                    "alpha_sensitivity_sweep": ms_funnel["alpha_sweep"],
                }
        finally:
            reranker.close()
            bge_enc.close()
            _clear_accel_memory()

        if need_ms and multiserver_result is not None and multiserver_output_json_path:
            ser_ms = json.dumps(multiserver_result, indent=2, ensure_ascii=False)
            assert_clean_public_artifact(ser_ms, api_key_env=deepseek_api_key_env)
            out_ms = Path(multiserver_output_json_path)
            out_ms.parent.mkdir(parents=True, exist_ok=True)
            out_ms.write_text(ser_ms + "\n", encoding="utf-8")
            _log(f"Saved Multi-Server 240-tool generalization results -> {out_ms}")

        # ------------------------------------------------------------------
        # Stage B2: Qwen3-4B (BF16) & Qwen3.5-4B (4-bit) Unified max_length=512 Prefill Tracks
        # ------------------------------------------------------------------
        sip_name_to_idx = {d.name: i for i, d in enumerate(sip_denoised)}
        sip_train_id = [e for e in sip_suite.train if e.scenario != "oov_abstain"]
        sip_train_q = [e.query for e in sip_train_id]
        sip_train_t = [[sip_name_to_idx[t] for t in e.target_tools] for e in sip_train_id]

        q3_arms, q3_crowding = _run_prefill_centering_vs_whitening_track(
            "qwen3_4b_bf16",
            "Qwen/Qwen3-4B",
            qwen3_4b_bf16_path,
            sip_denoised,
            sip_train_q,
            sip_train_t,
            sip_suite.test,
            sip_raw_tok,
            sip_s1_tok,
            float(sip_audit.raw_estimated_tokens),
            top_k=top_k,
            max_length=512,
        )
        q35_arms, q35_crowding = _run_prefill_centering_vs_whitening_track(
            "qwen35_4b_4bit",
            "mlx-community/Qwen3.5-4B-MLX-4bit",
            qwen35_4b_4bit_path,
            sip_denoised,
            sip_train_q,
            sip_train_t,
            sip_suite.test,
            sip_raw_tok,
            sip_s1_tok,
            float(sip_audit.raw_estimated_tokens),
            top_k=top_k,
            max_length=512,
        )
        if stage_b_ckpt is not None:
            stage_b_ckpt.parent.mkdir(parents=True, exist_ok=True)
            sb_payload = {
                "arm_reports": sip_funnel["arm_reports"],
                "saved_predictions": {
                    k: [asdict(p) for p in rows]
                    for k, rows in sip_funnel["saved_predictions"].items()
                },
                "crowding_bge": sip_funnel["crowding_bge"],
                "wall1_top20_pool_ablation": sip_funnel["wall1_top20_pool_ablation"],
                "alpha_sweep": sip_funnel["alpha_sweep"],
                "q3_arms": q3_arms,
                "q3_crowding": q3_crowding,
                "q35_arms": q35_arms,
                "q35_crowding": q35_crowding,
            }
            stage_b_ckpt.write_text(json.dumps(sb_payload, ensure_ascii=False), encoding="utf-8")

    assert multiserver_result is not None

    # ------------------------------------------------------------------
    # Stage D: Full Untruncated MCP JSON E2E Matrix (5 Local Models + Cloud DeepSeek API)
    # ------------------------------------------------------------------
    sip_raw_by_name = {d.name: d.raw_tool for d in sip_denoised}
    sip_s1_by_name = {d.name: d.stage1_schema for d in sip_denoised}
    preds_map = sip_funnel["saved_predictions"]

    model_specs: list[ModelSpec] = [
        ModelSpec(
            slug="qwen35_4b_4bit",
            public_model_id="mlx-community/Qwen3.5-4B-MLX-4bit",
            backend="mlx",
            local_path_or_repo=qwen35_4b_4bit_path,
            params_b=4.0,
            quantization="4-bit",
            run_extra_baselines=False,
        ),
        ModelSpec(
            slug="qwen3_4b_bf16",
            public_model_id="Qwen/Qwen3-4B",
            backend="mlx",
            local_path_or_repo=qwen3_4b_bf16_path,
            params_b=4.0,
            quantization="BF16",
            run_extra_baselines=True,
        ),
    ]
    if qwen35_9b_4bit_path:
        model_specs.append(
            ModelSpec(
                slug="qwen35_9b_4bit",
                public_model_id="mlx-community/Qwen3.5-9B-MLX-4bit",
                backend="mlx",
                local_path_or_repo=qwen35_9b_4bit_path,
                params_b=9.0,
                quantization="4-bit",
            )
        )
    if qwen35_9b_8bit_path:
        model_specs.append(
            ModelSpec(
                slug="qwen35_9b_8bit",
                public_model_id="mlx-community/Qwen3.5-9B-MLX-8bit",
                backend="mlx",
                local_path_or_repo=qwen35_9b_8bit_path,
                params_b=9.0,
                quantization="8-bit",
            )
        )
    if qwen3_14b_4bit_path:
        model_specs.append(
            ModelSpec(
                slug="qwen3_14b_4bit",
                public_model_id="mlx-community/Qwen3-14B-4bit",
                backend="mlx",
                local_path_or_repo=qwen3_14b_4bit_path,
                params_b=14.0,
                quantization="4-bit",
            )
        )
    if run_deepseek_cloud:
        cloud_list = list(deepseek_models) if deepseek_models else [deepseek_model]
        for cm in cloud_list:
            slug_cm = re.sub(r"[^a-zA-Z0-9]+", "_", cm).strip("_").lower()
            model_specs.append(
                ModelSpec(
                    slug=f"{slug_cm}_v4_cloud",
                    public_model_id=cm,
                    backend="openai_compat",
                    params_b=671.0,
                    quantization="Cloud-API-V4-NonThinking",
                    api_base_url=deepseek_base_url,
                    api_key_env=deepseek_api_key_env,
                    max_workers=deepseek_workers,
                )
            )

    ckpt_path = Path(checkpoint_dir) if checkpoint_dir else None
    suite_sha = str(sip_suite.manifest["hashes"]["suite_sha256"])
    # Execute fast cloud API + smaller models first for early checkpoint visibility,
    # then reorder back to canonical `model_specs` order for output JSON determinism.
    exec_order = sorted(
        range(len(model_specs)),
        key=lambda i: (0 if model_specs[i].backend == "openai_compat" else 1, i),
    )
    e2e_by_idx: dict[int, dict[str, Any]] = {}
    for idx in exec_order:
        mspec = model_specs[idx]
        if mspec.run_extra_baselines:
            arm_list: list[tuple[str, Sequence[ArmPrediction], bool]] = [
                ("static_slices_routed", preds_map["static_slices_routed"], False),
                (f"denoised_bm25_top{top_k}", preds_map[f"denoised_bm25_top{top_k}"], True),
                (f"bge_m3_raw_top{top_k}", preds_map[f"bge_m3_raw_top{top_k}"], False),
                ("mcp_sieve_v2_funnel", preds_map["mcp_sieve_v2_funnel"], True),
            ]
        else:
            arm_list = [
                (f"bge_m3_raw_top{top_k}", preds_map[f"bge_m3_raw_top{top_k}"], False),
                ("mcp_sieve_v2_funnel", preds_map["mcp_sieve_v2_funnel"], True),
            ]
        e2e_by_idx[idx] = _run_model_e2e_arms(
            mspec,
            sip_suite.test,
            arm_list,
            sip_raw_by_name,
            sip_s1_by_name,
            suite_sha,
            checkpoint_dir=ckpt_path,
        )
    e2e_matrix = [e2e_by_idx[i] for i in range(len(model_specs))]

    plain_and_stress = _run_plain_and_multi_clause_stress_test(
        sip_denoised=sip_denoised,
        sip_suite=sip_suite,
        sip_enrich_cache=sip_enrich_cache,
        bge_model=bge_model,
        reranker_model=reranker_model,
        top_k=top_k,
        rerank_top_m=rerank_top_m,
        alpha=alpha,
        alpha_oov=alpha_oov,
        run_cloud_e2e=run_deepseek_cloud,
        deepseek_base_url=deepseek_base_url,
        deepseek_api_key_env=deepseek_api_key_env,
        deepseek_workers=deepseek_workers,
        checkpoint_dir=ckpt_path,
    )

    total_wall_s = time.perf_counter() - t_start

    catalog1010_result: dict[str, Any] = {
        "phase": "1C-v0.2.1-degreenhoused",
        "dataset_manifest": sip_suite.manifest,
        "stage0_audit": sip_audit.to_dict(),
        "offline_enrichment_summary": {
            "model_id": sip_enrich_cache.model_id,
            "tool_count": len(sip_enrich_cache.entries),
            "phrases_per_tool_target": sip_enrich_cache.phrases_per_tool,
            "mean_phrases_per_tool": sip_enrich_cache.to_dict()["mean_phrases_per_tool"],
            "generation_seconds": round(sip_enrich_cache.generation_seconds, 2),
            "cache_sha256": sha256_canonical(sip_enrich_cache.to_dict()),
            "zero_query_leakage": True,
        },
        "config": {
            "unified_encoder_max_length": 512,
            "whitening_calibration_metric": "symmetric_multi_target_mrr_on_train",
            "top_k": top_k,
            "rerank_pool_top_m": rerank_top_m,
            "alpha": alpha,
            "alpha_oov": alpha_oov,
            "stage1_model": "BAAI/bge-m3",
            "stage15_reranker_model": "BAAI/bge-reranker-v2-m3",
            "prefill_ablation_models": ["Qwen/Qwen3-4B", "mlx-community/Qwen3.5-4B-MLX-4bit"],
            "e2e_models": [m["downstream_llm"] for m in e2e_matrix],
            "seed": seed,
        },
        "wall1_top20_pool_ablation": sip_funnel["wall1_top20_pool_ablation"],
        "crowding_and_whitening_by_model": {
            "BAAI/bge-m3": sip_funnel["crowding_bge"],
            "Qwen/Qwen3-4B": q3_crowding,
            "mlx-community/Qwen3.5-4B-MLX-4bit": q35_crowding,
        },
        "arms": [
            *sip_funnel["arm_reports"],
            *q3_arms,
            *q35_arms,
        ],
        "alpha_sensitivity_sweep": sip_funnel["alpha_sweep"],
        "plain_and_multi_clause_stress_test": plain_and_stress,
        "e2e_full_json_matrix": e2e_matrix,
        "runtime": {
            "total_wall_seconds": round(total_wall_s, 2),
            "peak_rss_mib": round(peak_rss_mib(), 2),
        },
    }

    if catalog1010_output_json_path:
        ser_sip = json.dumps(catalog1010_result, indent=2, ensure_ascii=False)
        assert_clean_public_artifact(ser_sip, api_key_env=deepseek_api_key_env)
        out_p = Path(catalog1010_output_json_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(ser_sip + "\n", encoding="utf-8")

    return catalog1010_result, multiserver_result


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--mlx-worker":
        raise SystemExit(_mlx_worker_main(sys.argv[2]))
    raise SystemExit("Use `mcp-sifter benchmark-v2` CLI entrypoint.")
