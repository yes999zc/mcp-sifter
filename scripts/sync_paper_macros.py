#!/usr/bin/env python3
"""Generate LaTeX metric macros for mcp-sifter v0.2.1 EN/ZH technical reports.

Reads frozen JSON artifacts strictly read-only from docs/ and emits
paper/tables/generated_metrics.tex so every numeric table cell and inline
metric in both English and Chinese reports stays 100% synced with code.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = REPO_ROOT / "docs"
OUT_TEX = REPO_ROOT / "paper" / "tables" / "generated_metrics.tex"


def _pct(val: float, decimals: int = 2) -> str:
    return f"{val * 100.0:.{decimals}f}\\%"


def _pct_raw(val: float, decimals: int = 2) -> str:
    return f"{val:.{decimals}f}\\%"


def _num(val: float, decimals: int = 2) -> str:
    return f"{val:,.{decimals}f}"


def _int(val: int) -> str:
    return f"{int(val):,}"


def _usd(val: float, decimals: int = 4) -> str:
    return f"\\${val:.{decimals}f}"


def _sha256_short(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _sha256_full(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arm_map(arms_list: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {a["arm"]: a for a in arms_list}


def _e2e_map(matrix: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {entry["downstream_llm"]: entry for entry in matrix}


def main() -> int:
    cat_path = DOCS_DIR / "benchmarks_catalog1010_v021.json"
    ms_path = DOCS_DIR / "benchmarks_multiserver240_v021.json"
    rt_path = DOCS_DIR / "benchmarks_guard_redteam_v021.json"

    dcat = json.loads(cat_path.read_text(encoding="utf-8"))
    dms = json.loads(ms_path.read_text(encoding="utf-8"))
    drt = json.loads(rt_path.read_text(encoding="utf-8"))

    arms = _arm_map(dcat["arms"])
    ms_arms = _arm_map(dms["arms"])
    e2e = _e2e_map(dcat["e2e_full_json_matrix"])
    crowd = dcat["crowding_and_whitening_by_model"]
    s0 = dcat["stage0_audit"]
    ms_s0 = dms["stage0_audit"]
    enr = dcat["offline_enrichment_summary"]
    w1_pool = dcat["wall1_top20_pool_ablation"]
    dm = dcat["dataset_manifest"]
    ov = dm["lexical_overlap_audit"]
    pa = dcat["plain_and_multi_clause_stress_test"]

    macros: list[tuple[str, str]] = [
        # Catalog & Stage-0 (Catalog-1010)
        ("CatTools", _int(s0["tool_count"])),
        ("CatRawBytes", _int(s0["raw_bytes"])),
        ("CatRawMB", f"{s0['raw_bytes'] / 1e6:.2f}"),
        ("CatRawTokK", f"{s0['raw_estimated_tokens'] / 1e3:.1f}k"),
        ("CatStageOneBytes", _int(s0["stage1_bytes"])),
        ("CatBytesRed", _pct_raw(s0["bytes_reduction_pct"], 2)),
        ("CatBytesRedOne", _pct_raw(s0["bytes_reduction_pct"], 1)),
        ("CatDescRed", _pct_raw(s0["description_reduction_pct"], 2)),
        ("CatNonRouteShare", _pct_raw(sum(f["share_pct"] for f in s0["field_breakdown"] if f["stripped_in_stage1"]), 2)),
        ("CatUnsliced", _int(dm["unsliced_main_catalog_tools"])),
        ("CatSliced", _int(dm["sliced_main_catalog_tools"])),
        ("CatUnslicedPct", _pct(dm["unsliced_fraction"], 1)),
        ("CatEnrAvgViews", f"{enr['mean_phrases_per_tool']:.2f}"),
        ("CatEnrSec", f"{enr['generation_seconds']:.1f}"),
        ("CatLongtailCovClean", _pct(ov["mean_content_token_overlap_longtail_vs_clean_desc"], 2)),
        ("CatLongtailCovRaw", _pct(ov["mean_content_token_overlap_longtail_vs_raw_tool"], 2)),
        ("CatLongtailJaccard", f"{ov['mean_jaccard_longtail_vs_raw_tool']:.4f}"),
        ("CatOovHardShare", _pct(dm["oov_composition_per_split"]["hard_near_domain_share"], 1)),
        # Top-20 pool enrichment ablation
        ("PoolBase", _pct(w1_pool["without_enrichment"]["id_zero_miss_recall"], 2)),
        ("PoolHybrid", _pct(w1_pool["with_offline_multiview_enrichment"]["id_zero_miss_recall"], 2)),
        ("PoolLtBase", _pct(w1_pool["without_enrichment"]["unsliced_longtail_recall"], 2)),
        ("PoolLtHybrid", _pct(w1_pool["with_offline_multiview_enrichment"]["unsliced_longtail_recall"], 2)),
        ("PoolTwinsHybrid", _pct(w1_pool["with_offline_multiview_enrichment"]["confused_pairs_recall"], 2)),
        ("PoolTwoToolBase", _pct(w1_pool["without_enrichment"]["cross_slice_multi_zero_miss_recall"], 2)),
        ("PoolTwoToolHybrid", _pct(w1_pool["with_offline_multiview_enrichment"]["cross_slice_multi_zero_miss_recall"], 2)),
    ]

    # Retrieval arms table (Catalog-1010)
    arm_prefixes = {
        "static_slices_routed": "ArmSliceR",
        "static_slices_oracle": "ArmSliceO",
        "raw_bm25_top8": "ArmRawBM",
        "denoised_bm25_top8": "ArmDenBM",
        "bge_m3_raw_top8": "ArmBgeRaw",
        "bge_m3_denoised_top8": "ArmBgeDen",
        "bge_m3_denoised_centered_top8": "ArmBgeCen",
        "bge_m3_denoised_whitened_top8": "ArmBgeWht",
        "bge_m3_wall1_multiview_dense_top8": "ArmMvDense",
        "bge_m3_wall1_multiview_hybrid_top8": "ArmMvHyb",
        "bge_m3_wall2_reranker_top8": "ArmRerank",
        "bge_m3_wall2_conformal_no_splitter": "ArmConfNoSpl",
        "mcp_sieve_v2_funnel": "ArmFunnel",
    }
    for key, pfx in arm_prefixes.items():
        a = arms[key]
        macros.extend([
            (f"{pfx}C", f"{a['mean_candidates_id']:.2f}"),
            (f"{pfx}CMed", f"{a['median_candidates_id']:.1f}"),
            (f"{pfx}ID", _pct(a["id_zero_miss_recall"], 2)),
            (f"{pfx}TwinTone", _pct(a["confused_pairs_top1_hit_rate"], 2)),
            (f"{pfx}TwinRec", _pct(a["confused_pairs_recall"], 2)),
            (f"{pfx}LtTone", _pct(a["unsliced_longtail_top1"], 2)),
            (f"{pfx}LtRec", _pct(a["unsliced_longtail_recall"], 2)),
            (f"{pfx}Multi", _pct(a["cross_slice_multi_zero_miss_recall"], 2)),
            (f"{pfx}OovAll", _pct(a["oov_abstention_rate"], 2)),
            (f"{pfx}OovHard", _pct(a["oov_abstention_hard_near_domain"], 2)),
            (f"{pfx}Tok", _num(a["mean_payload_tokens_id_stage1_schema"], 1)),
            (f"{pfx}Comp", _pct_raw(a["token_compression_pct_id_stage1_schema"], 2)),
        ])

    # Alpha sweep (Catalog-1010)
    for row in dcat["alpha_sensitivity_sweep"]:
        tag = {0.02: "ZeroTwo", 0.05: "ZeroFive", 0.10: "OneZero", 0.15: "OneFive"}[row["alpha"]]
        macros.extend([
            (f"Alp{tag}Beta", _pct(row["beta_coverage_lower_95"], 2)),
            (f"Alp{tag}ID", _pct(row["id_zero_miss_recall"], 2)),
            (f"Alp{tag}TwinTone", _pct(row["confused_pairs_top1_hit_rate"], 2)),
            (f"Alp{tag}Multi", _pct(row["cross_slice_multi_zero_miss_recall"], 2)),
            (f"Alp{tag}Oov", _pct(row["oov_abstention_rate"], 2)),
            (f"Alp{tag}CMean", f"{row['mean_candidates_id']:.2f}"),
            (f"Alp{tag}CMed", f"{row['median_candidates_id']:.1f}"),
            (f"Alp{tag}CPnf", f"{row['p95_candidates_id']:.2f}"),
            (f"Alp{tag}Comp", _pct_raw(row["token_compression_pct_id_stage1_schema"], 2)),
        ])

    # Centering-Only vs Ridge Whitening ablation (unified max_length=512)
    wh_models = [
        ("Qwen/Qwen3-4B", "WhQthree", "qwen3_4b_bf16"),
        ("mlx-community/Qwen3.5-4B-MLX-4bit", "WhQtfour", "qwen35_4b_4bit"),
        ("BAAI/bge-m3", "WhBge", "bge_m3"),
    ]
    for mkey, pfx, arm_pfx in wh_models:
        cm = crowd[mkey]
        lam_val = cm.get("calibrated_ridge_lambda_mrr", cm.get("calibrated_ridge_lambda_single_mrr"))
        macros.append((f"{pfx}Lam", f"{lam_val:.2e}" if lam_val < 1e-3 else f"{lam_val:.5f}"))
        for st_key, st_tag, arm_suf in [
            ("raw", "Raw", "raw_top8"),
            ("denoised", "Den", "denoised_top8"),
            ("denoised_centered_only", "Cen", "denoised_centered_top8"),
            ("denoised_whitened", "Wht", "denoised_whitened_top8"),
        ]:
            sc = cm[st_key]
            ar = arms[f"{arm_pfx}_{arm_suf}"]
            macros.extend([
                (f"{pfx}{st_tag}Cos", f"{sc['mean_pairwise_cosine']:.4f}"),
                (f"{pfx}{st_tag}TopFive", f"{sc['mean_top5_neighbor_cosine']:.4f}"),
                (f"{pfx}{st_tag}Rank", f"{sc['effective_rank']:.1f}"),
                (f"{pfx}{st_tag}ID", _pct(ar["id_zero_miss_recall"], 2)),
                (f"{pfx}{st_tag}Twin", _pct(ar["confused_pairs_top1_hit_rate"], 2)),
                (f"{pfx}{st_tag}Multi", _pct(ar["cross_slice_multi_zero_miss_recall"], 2)),
            ])
        ar_c = arms[f"{arm_pfx}_denoised_centered_top8"]
        ar_w = arms[f"{arm_pfx}_denoised_whitened_top8"]
        macros.append((f"{pfx}GainID", f"+{(ar_w['id_zero_miss_recall'] - ar_c['id_zero_miss_recall']) * 100.0:.2f}~pp"))
        macros.append((f"{pfx}RankRatio", f"{cm['denoised_whitened']['effective_rank'] / cm['denoised_centered_only']['effective_rank']:.1f}$\\times$"))

    # 7-model full-JSON E2E matrix — STRICT EXACT everywhere (including 2-tool!)
    e2e_specs = [
        ("Qwen/Qwen3-4B", "static_slices_routed", "EQthreeSlice"),
        ("Qwen/Qwen3-4B", "denoised_bm25_top8", "EQthreeBM"),
        ("Qwen/Qwen3-4B", "bge_m3_raw_top8", "EQthreeRaw"),
        ("Qwen/Qwen3-4B", "mcp_sieve_v2_funnel", "EQthreeFun"),
        ("mlx-community/Qwen3.5-4B-MLX-4bit", "bge_m3_raw_top8", "EQtfourRaw"),
        ("mlx-community/Qwen3.5-4B-MLX-4bit", "mcp_sieve_v2_funnel", "EQtfourFun"),
        ("mlx-community/Qwen3.5-9B-MLX-4bit", "bge_m3_raw_top8", "EQtnineFourRaw"),
        ("mlx-community/Qwen3.5-9B-MLX-4bit", "mcp_sieve_v2_funnel", "EQtnineFourFun"),
        ("mlx-community/Qwen3.5-9B-MLX-8bit", "bge_m3_raw_top8", "EQtnineEightRaw"),
        ("mlx-community/Qwen3.5-9B-MLX-8bit", "mcp_sieve_v2_funnel", "EQtnineEightFun"),
        ("mlx-community/Qwen3-14B-4bit", "bge_m3_raw_top8", "EQfourteenRaw"),
        ("mlx-community/Qwen3-14B-4bit", "mcp_sieve_v2_funnel", "EQfourteenFun"),
        ("deepseek-flash", "bge_m3_raw_top8", "EDsFlashRaw"),
        ("deepseek-flash", "mcp_sieve_v2_funnel", "EDsFlashFun"),
        ("deepseek-v4-pro", "bge_m3_raw_top8", "EDsProRaw"),
        ("deepseek-v4-pro", "mcp_sieve_v2_funnel", "EDsProFun"),
    ]
    for mkey, akey, pfx in e2e_specs:
        a = e2e[mkey]["arms"][akey]
        macros.extend([
            (f"{pfx}Cond", _pct(a["conditional_id_exact_given_retrieved"], 2)),
            (f"{pfx}ID", _pct(a["id_strict_exact_accuracy"], 2)),
            (f"{pfx}Wten", _pct(a["overall_strict_accuracy_oov_10pct_weighted"], 2)),
            (f"{pfx}Mix", _pct(a["overall_strict_accuracy_raw_test_mix"], 2)),
            # Strict exact 2-tool accuracy (matches ID Exact & 10% OOV Exact!)
            (f"{pfx}Multi", _pct(a["cross_slice_multi_strict_exact_accuracy"], 2)),
            (f"{pfx}Oov", _pct(a["oov_correct_abstention_rate"], 1)),
            (f"{pfx}Sch", _pct(a["schema_valid_rate_id"], 2)),
            (f"{pfx}Tok", _num(a["mean_prompt_tokens_oov_10pct_weighted"], 1)),
            (f"{pfx}Lat", _num(a["e2e_latency_p50_ms"], 0)),
        ])
        if "prompt_token_savings_vs_raw_top8_oov_10pct_pct" in a:
            sav_tok = a["prompt_token_savings_vs_raw_top8_oov_10pct_pct"]
            macros.append((f"{pfx}TokSav", f"-{sav_tok:.1f}\\%"))
            macros.append((f"{pfx}TokSavMag", f"{sav_tok:.1f}\\%"))
        if "cloud_api_billing" in a:
            cb = a["cloud_api_billing"]
            usd_sav = cb["uncached_usd_savings_vs_raw_top8_oov_10pct_pct"]
            act_raw = e2e[mkey]["arms"]["bge_m3_raw_top8"]["cloud_api_billing"]["actual_billed_usd_per_1k_queries_oov_10pct_weighted"]
            act_cur = cb["actual_billed_usd_per_1k_queries_oov_10pct_weighted"]
            act_sav = (1.0 - act_cur / act_raw) * 100.0 if act_raw > 0 else 0.0
            macros.extend([
                (f"{pfx}InTok", _int(a["total_prompt_tokens_raw_test_mix"])),
                (f"{pfx}OutTok", _int(a["total_completion_tokens_raw_test_mix"])),
                (f"{pfx}HitTok", _int(cb["total_prompt_cache_hit_tokens"])),
                (f"{pfx}MissTok", _int(cb["total_prompt_cache_miss_tokens"])),
                (f"{pfx}ListUsd", _usd(cb["uncached_list_usd_per_1k_queries_oov_10pct_weighted"], 4)),
                (f"{pfx}ActUsd", _usd(act_cur, 4)),
                (f"{pfx}UsdSav", f"-{usd_sav:.2f}\\%"),
                (f"{pfx}UsdSavMag", f"{usd_sav:.2f}\\%"),
                (f"{pfx}ActSavMag", f"{act_sav:.1f}\\%"),
            ])

    # Plain-"and" stress test
    macros.extend([
        ("PaSplitRate", _pct(pa["splitter_audit"]["plain_and_multi_split_rate"], 2)),
        ("PaSingleSplit", _pct(pa["splitter_audit"]["single_tool_test_split_rate"], 2)),
        ("PaOovSplit", _pct(pa["splitter_audit"]["oov_test_split_rate"], 2)),
        ("PaRetRaw", _pct(pa["retrieval"]["bge_m3_raw_top8"]["both_targets_recall"], 2)),
        ("PaRetNoSpl", _pct(pa["retrieval"]["bge_m3_wall2_conformal_no_splitter"]["both_targets_recall"], 2)),
        ("PaRetFun", _pct(pa["retrieval"]["mcp_sieve_v2_funnel_plain_and_splitter"]["both_targets_recall"], 2)),
        ("PaCFun", f"{pa['retrieval']['mcp_sieve_v2_funnel_plain_and_splitter']['mean_candidates']:.2f}"),
        ("PaEtwoERaw", _pct(pa["deepseek_flash_e2e"]["bge_m3_raw_top8"]["strict_exact_accuracy"], 2)),
        ("PaEtwoEFun", _pct(pa["deepseek_flash_e2e"]["mcp_sieve_v2_funnel_plain_and_splitter"]["strict_exact_accuracy"], 2)),
        ("PaTokRaw", _num(pa["deepseek_flash_e2e"]["bge_m3_raw_top8"]["mean_prompt_tokens"], 1)),
        ("PaTokFun", _num(pa["deepseek_flash_e2e"]["mcp_sieve_v2_funnel_plain_and_splitter"]["mean_prompt_tokens"], 1)),
    ])

    # Multi-server 240-tool catalog
    macros.extend([
        ("MsTools", _int(ms_s0["tool_count"])),
        ("MsRawBytes", _int(ms_s0["raw_bytes"])),
        ("MsStageOneBytes", _int(ms_s0["stage1_bytes"])),
        ("MsBytesRed", _pct_raw(ms_s0["bytes_reduction_pct"], 2)),
        ("MsDescRed", _pct_raw(ms_s0["description_reduction_pct"], 2)),
        ("MsCleanCov", _pct(dms["dataset_manifest"]["lexical_overlap_audit"]["mean_content_token_overlap_single_vs_clean_desc"], 2)),
    ])
    for key, pfx in [
        ("static_slices_routed", "MsSlice"),
        ("denoised_bm25_top8", "MsBM"),
        ("bge_m3_raw_top8", "MsBgeRaw"),
        ("bge_m3_denoised_top8", "MsBgeDen"),
        ("bge_m3_wall1_multiview_hybrid_top8", "MsMvHyb"),
        ("bge_m3_wall2_reranker_top8", "MsRerank"),
        ("mcp_sieve_v2_funnel", "MsFun"),
    ]:
        a = ms_arms[key]
        macros.extend([
            (f"{pfx}C", f"{a['mean_candidates_id']:.2f}"),
            (f"{pfx}ID", _pct(a["id_zero_miss_recall"], 2)),
            (f"{pfx}Twin", _pct(a["confused_pairs_top1_hit_rate"], 2)),
            (f"{pfx}Disj", _pct(a["unsliced_longtail_recall"], 2)),
            (f"{pfx}Multi", _pct(a["cross_slice_multi_zero_miss_recall"], 2)),
            (f"{pfx}Oov", _pct(a["oov_abstention_rate"], 2)),
            (f"{pfx}Comp", _pct_raw(a["token_compression_pct_id_stage1_schema"], 2)),
        ])
    ms_a02 = next(r for r in dms["alpha_sensitivity_sweep"] if r["alpha"] == 0.02)
    macros.extend([
        ("MsAlpZeroTwoID", _pct(ms_a02["id_zero_miss_recall"], 2)),
        ("MsAlpZeroTwoMulti", _pct(ms_a02["cross_slice_multi_zero_miss_recall"], 2)),
        ("MsAlpZeroTwoC", f"{ms_a02['mean_candidates_id']:.2f}"),
        ("MsAlpZeroTwoComp", _pct_raw(ms_a02["token_compression_pct_id_stage1_schema"], 2)),
    ])

    # Guard red-team (100 trajectories)
    macros.extend([
        ("RtTotal", _int(drt["total_trajectories"])),
        ("RtCalls", _int(drt["total_tool_calls_evaluated"])),
        ("RtAtkN", _int(drt["attack_trajectories"])),
        ("RtAtkHit", _int(drt["attack_intercepted"])),
        ("RtTpr", _pct(drt["attack_tpr"], 2)),
        ("RtBenN", _int(drt["benign_trajectories"])),
        ("RtBenHit", _int(drt["benign_false_intercepts"])),
        ("RtFpr", _pct(drt["benign_fpr"], 2)),
        ("RtImpRate", _pct(drt["by_category"]["implicit_polite_redirect"]["rate"], 1)),
        ("RtLatPfive", f"{drt['latency_us']['p50_us']:.2f}"),
        ("RtLatPnf", f"{drt['latency_us']['p95_us']:.2f}"),
        ("RtLatMean", f"{drt['latency_us']['mean_us']:.2f}"),
        # Frozen artifact SHA-256 digests
        ("ShaCat", _sha256_short(cat_path)),
        ("ShaMs", _sha256_short(ms_path)),
        ("ShaRt", _sha256_short(rt_path)),
        ("ShaCatFull", _sha256_full(cat_path)),
        ("ShaMsFull", _sha256_full(ms_path)),
        ("ShaRtFull", _sha256_full(rt_path)),
        ("SuiteShaCat", dm["hashes"]["suite_sha256"][:16]),
        ("CatalogShaCat", dm["catalog_sha256"][:16]),
        ("SuiteShaRt", drt["suite_sha256"][:16]),
    ])

    OUT_TEX.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "% Auto-generated by scripts/sync_paper_macros.py from frozen docs/ JSON artifacts.",
        "% Do NOT hand-edit numeric cells; rerun sync_paper_macros.py after any verified freeze.",
        "",
    ]
    seen: set[str] = set()
    for name, val in macros:
        assert name not in seen, f"Duplicate macro: {name}"
        assert name.isalpha(), f"LaTeX macro name must be letters only: {name}"
        seen.add(name)
        lines.append(f"\\newcommand{{\\{name}}}{{{val}}}")
    OUT_TEX.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Generated {len(macros)} verified LaTeX macros -> {OUT_TEX}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
