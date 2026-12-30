"""Command-line interface for `mcp-sifter` (`audit`, `denoise`, `index`, `benchmark`, `benchmark-neural`, `benchmark-v2`, `proxy`)."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Sequence

from . import __version__
from .benchmark.dataset import build_catalog1010_benchmark
from .benchmark.eval import run_phase1a_benchmark
from .benchmark.eval_phase1b import run_phase1b_neural_benchmark
from .benchmark.eval_phase1c import run_phase1c_full_suite
from .catalog import load_catalog
from .denoiser import SchemaDenoiser
from .enrichment import (
    EnrichedToolViews,
    EnrichmentCache,
    MLXIndexEnricher,
    canonicalize_public_model_id,
    heuristic_schema_phrases,
    tool_enrichment_fingerprint,
)
from .guards import LoopGuard, TaintGuard
from .proxy import (
    HttpJsonRpcUpstream,
    SifterMCPProxy,
    StaticCatalogUpstream,
    StdioSubprocessUpstream,
    UpstreamTransport,
)
from .router import SifterRouter


def _cmd_audit(args: argparse.Namespace) -> int:
    loaded = load_catalog(args.catalog)
    denoiser = SchemaDenoiser()
    report, _ = denoiser.audit(
        loaded.tools,
        compute_crowding=not args.no_crowding,
        svd_dim=args.svd_dim,
    )
    out_dict: dict[str, Any] = {
        "source_path": loaded.source_path,
        "source_format": loaded.source_format,
        "source_sha256": loaded.source_sha256,
        "audit": report.to_dict(),
    }
    if args.out:
        out_path = Path(args.out).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_dict, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(out_dict, indent=2, ensure_ascii=False))
    else:
        print(report.format_text())
        if loaded.source_sha256:
            print(f"\nSource SHA-256: {loaded.source_sha256}")
    return 0


def _cmd_denoise(args: argparse.Namespace) -> int:
    loaded = load_catalog(args.catalog)
    denoiser = SchemaDenoiser()
    report, denoised = denoiser.audit(loaded.tools, compute_crowding=False)

    if args.format == "routing":
        payload: dict[str, Any] = {
            "tool_count": len(denoised),
            "source_sha256": loaded.source_sha256,
            "tools": [
                {
                    "name": d.name,
                    "routing_name": d.routing_name,
                    "clean_title": d.clean_title,
                    "clean_description": d.clean_description,
                    "routing_text": d.routing_text,
                    "inputSchema": d.input_schema,
                }
                for d in denoised
            ],
        }
    else:
        payload = {
            "tool_count": len(denoised),
            "source_sha256": loaded.source_sha256,
            "tools": [d.stage1_schema for d in denoised],
        }

    rendered = json.dumps(
        payload,
        indent=2 if args.pretty else None,
        separators=None if args.pretty else (",", ":"),
        ensure_ascii=False,
    )
    if args.output:
        out_path = Path(args.output).expanduser()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
        print(
            f"Wrote {len(denoised)} denoised tools to {out_path} "
            f"(payload -{report.bytes_reduction_pct:.1f}%, descriptions -{report.description_reduction_pct:.1f}%).",
            file=sys.stderr,
        )
    else:
        print(rendered)
    return 0


def _cmd_index(args: argparse.Namespace) -> int:
    loaded = load_catalog(args.catalog)
    denoiser = SchemaDenoiser()
    report, denoised = denoiser.audit(loaded.tools, compute_crowding=False)

    out_path = Path(args.output).expanduser() if args.output else None

    if not args.enrich:
        summary = {
            "tool_count": len(denoised),
            "catalog_sha256": loaded.source_sha256,
            "stage1_bytes": report.stage1_bytes,
            "bytes_reduction_pct": round(report.bytes_reduction_pct, 2),
            "enriched": False,
        }
        if out_path is not None:
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0

    existing: EnrichmentCache | None = None
    if out_path is not None and out_path.exists() and not args.force:
        try:
            existing = EnrichmentCache.load(out_path)
        except Exception:
            existing = None

    if args.heuristic_only:
        t0 = time.perf_counter()
        entries: dict[str, EnrichedToolViews] = {}
        for dt in denoised:
            digest, _ = tool_enrichment_fingerprint(dt)
            entries[dt.name] = EnrichedToolViews(
                dt.name,
                digest,
                heuristic_schema_phrases(dt, max_phrases=args.phrases_per_tool),
            )
        cache = EnrichmentCache(
            entries,
            model_id="heuristic-cpu",
            catalog_sha256=loaded.source_sha256 or "",
            phrases_per_tool=args.phrases_per_tool,
            generation_seconds=time.perf_counter() - t0,
        )
        if out_path is not None:
            cache.save(out_path)
    else:
        pub_id = canonicalize_public_model_id(args.enrich_model, args.enrich_label)
        enricher = MLXIndexEnricher(
            args.enrich_model,
            public_model_id=pub_id,
            phrases_per_tool=args.phrases_per_tool,
            batch_size=args.batch_size,
        )
        try:
            cache = enricher.enrich_catalog(
                denoised,
                catalog_sha256=loaded.source_sha256 or "",
                existing_cache=existing,
                cache_out_path=out_path,
            )
        except ImportError as exc:
            print(
                f"Error: Offline LLM enrichment requires Apple Silicon MLX (`pip install \"mcp-sifter[neural] @ ...\"`). "
                f"On Linux, Windows, or pure-CPU setups, pass `--heuristic-only` ({exc}).",
                file=sys.stderr,
            )
            return 2
        finally:
            enricher.close()

    if args.json or not args.output:
        print(json.dumps(cache.to_dict(), indent=2, ensure_ascii=False))
    else:
        meta = cache.to_dict()
        print(
            f"Indexed & enriched {meta['tool_count']} tools via {meta['model_id']} "
            f"(mean {meta['mean_phrases_per_tool']:.2f} views/tool, {meta['generation_seconds']:.2f}s) -> {args.output}",
            file=sys.stderr,
        )
    return 0


def _format_benchmark_table(result: dict[str, Any]) -> str:
    arms = result["arms"]
    manifest = result["dataset_manifest"]
    rt = result["runtime"]
    lines = [
        "mcp-sifter Pure-CPU Comparative Benchmark Summary",
        "=" * 108,
        f"Catalog: {manifest['catalog_tool_count']:,} tools (SHA-256: {manifest['catalog_sha256'][:16]}...) | "
        f"Suite SHA-256: {manifest['hashes']['suite_sha256'][:16]}...",
        f"Splits : train={manifest['splits']['train']['total']} | cal={manifest['splits']['cal']['total']} | "
        f"test={manifest['splits']['test']['total']} (leakage checks passed: {manifest['leakage_checks']['all_passed']})",
        f"Runtime: {rt['total_wall_seconds']:.2f}s wall | peak RSS={rt['peak_rss_mib']:.1f} MiB (<1GiB: {rt['under_1gib_rss']})",
        "",
        f"{'Arm':<24s} {'ID Recall':>9s} {'CrossRec':>9s} {'ConfTop1':>9s} {'OOV Rej':>8s} {'Avg|C|':>7s} {'TokComp%':>9s} {'p50 ms':>7s}",
        "-" * 108,
    ]
    for a in arms:
        lines.append(
            f"{a['arm']:<24s} "
            f"{a['id_zero_miss_recall'] * 100:8.1f}% "
            f"{a['cross_slice_unsliced_zero_miss_recall'] * 100:8.1f}% "
            f"{a['confused_pairs_top1_hit_rate'] * 100:8.1f}% "
            f"{a['oov_abstention_rate'] * 100:7.1f}% "
            f"{a['mean_candidates_id']:7.2f} "
            f"{a['token_compression_pct_id_stage1_schema']:8.2f}% "
            f"{a['latency_p50_ms']:7.3f}"
        )
    return "\n".join(lines)


def _cmd_benchmark(args: argparse.Namespace) -> int:
    if args.export_dataset:
        suite = build_catalog1010_benchmark(
            catalog_path=args.catalog,
            slices_manifest_path=args.slices,
            seed=args.seed,
        )
        ds_path = Path(args.export_dataset)
        ds_path.parent.mkdir(parents=True, exist_ok=True)
        ds_path.write_text(json.dumps(suite.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    result = run_phase1a_benchmark(
        catalog_path=args.catalog,
        slices_manifest_path=args.slices,
        svd_dim=args.svd_dim,
        top_k=args.top_k,
        alpha=args.alpha,
        alpha_oov=args.alpha_oov,
        score_mode=args.score_mode,
        oov_mode=args.oov_mode,
        seed=args.seed,
        output_json_path=args.out,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(_format_benchmark_table(result))
    return 0


def _format_phase1b_table(result: dict[str, Any]) -> str:
    arms = result["arms"]
    manifest = result["dataset_manifest"]
    rt = result["runtime"]
    lines = [
        "mcp-sifter Neural & Colloquial Retrieval Benchmark Summary",
        "=" * 116,
        f"Suite SHA-256: {manifest['hashes']['suite_sha256'][:16]}... | "
        f"Jaccard(conf/lt): {manifest['lexical_overlap_audit']['mean_jaccard_confused_vs_raw_tool']:.3f}/"
        f"{manifest['lexical_overlap_audit']['mean_jaccard_longtail_vs_raw_tool']:.3f} | "
        f"Wall: {rt['total_wall_seconds']:.1f}s",
        "",
        f"{'Arm':<34s} {'ID Rec':>7s} {'ConfT1':>7s} {'ConfRec':>8s} {'MultiRec':>9s} {'OOV Rej':>8s} {'Avg|C|':>7s} {'TokComp%':>9s}",
        "-" * 116,
    ]
    for a in arms:
        lines.append(
            f"{a['arm']:<34s} "
            f"{a['id_zero_miss_recall'] * 100:6.1f}% "
            f"{a['confused_pairs_top1_hit_rate'] * 100:6.1f}% "
            f"{a['confused_pairs_recall'] * 100:7.1f}% "
            f"{a['cross_slice_multi_zero_miss_recall'] * 100:8.1f}% "
            f"{a['oov_abstention_rate'] * 100:7.1f}% "
            f"{a['mean_candidates_id']:7.2f} "
            f"{a['token_compression_pct_id_stage1_schema']:8.2f}%"
        )
    e2e = result.get("e2e_tool_selection")
    if e2e:
        lines.append("")
        lines.append(f"End-to-End Tool Selection ({e2e['downstream_llm']}, n={e2e['evaluated_test_queries']}):")
        lines.append(
            f"{'Arm':<26s} {'ID Top1':>8s} {'Conf T1':>8s} {'4-Clust':>8s} {'OOV OK':>8s} {'PromptTok':>10s} {'p50 ms':>8s}"
        )
        lines.append("-" * 86)
        for name, st in e2e["arms"].items():
            lines.append(
                f"{name:<26s} "
                f"{st['id_e2e_top1_hit_rate'] * 100:7.1f}% "
                f"{st['confused_pairs_e2e_top1_hit_rate'] * 100:7.1f}% "
                f"{st['focus_4_clusters_e2e_top1_hit_rate'] * 100:7.1f}% "
                f"{st['oov_e2e_correct_abstention_rate'] * 100:7.1f}% "
                f"{st['mean_prompt_tokens_all']:10.1f} "
                f"{st['e2e_latency_p50_ms']:8.1f}"
            )
    return "\n".join(lines)


def _cmd_benchmark_neural(args: argparse.Namespace) -> int:
    result = run_phase1b_neural_benchmark(
        catalog_path=args.catalog,
        slices_manifest_path=args.slices,
        bge_model=args.bge_model,
        qwen3_model_path=args.qwen3_model,
        qwen3_display_name=args.qwen3_label or args.qwen3_model,
        qwen35_4bit_path=args.qwen35_model,
        qwen35_display_name=args.qwen35_label or (args.qwen35_model or ""),
        top_k=args.top_k,
        alpha_bge=args.alpha_bge,
        alpha_qwen=args.alpha_qwen,
        alpha_oov=args.alpha_oov,
        score_mode=args.score_mode,
        oov_mode=args.oov_mode,
        stratify_by_spread=not args.no_mondrian,
        seed=args.seed,
        output_json_path=args.out,
    )
    if args.json:
        print(json.dumps(result, indent=2, ensure_ascii=False))
    else:
        print(_format_phase1b_table(result))
    return 0


def _format_phase1c_table(sip: dict[str, Any], ms: dict[str, Any]) -> str:
    lines = [
        "mcp-sifter v0.2.1 3-Stage Funnel & Full-JSON Multi-Model Summary",
        "=" * 118,
        f"Catalog-1010 Suite SHA-256 : {sip['dataset_manifest']['hashes']['suite_sha256'][:16]}... | "
        f"Long-tail content overlap: {sip['dataset_manifest']['lexical_overlap_audit']['mean_content_token_overlap_longtail_vs_clean_desc']:.3f} (<0.30) | "
        f"Hard OOV: {sip['dataset_manifest']['oov_composition_per_split']['hard_near_domain_share']*100:.0f}%",
        "",
        f"{'Arm':<36s} {'ID Rec':>7s} {'ConfT1':>7s} {'LT Rec':>7s} {'MultiR':>7s} {'OOVRej':>7s} {'HardOOV':>8s} {'Avg|C|':>7s} {'TokComp%':>9s}",
        "-" * 118,
    ]
    for a in sip["arms"]:
        lines.append(
            f"{a['arm']:<36s} "
            f"{a['id_zero_miss_recall']*100:6.1f}% "
            f"{a['confused_pairs_top1_hit_rate']*100:6.1f}% "
            f"{a['unsliced_longtail_recall']*100:6.1f}% "
            f"{a['cross_slice_multi_zero_miss_recall']*100:6.1f}% "
            f"{a['oov_abstention_rate']*100:6.1f}% "
            f"{a['oov_abstention_hard_near_domain']*100:7.1f}% "
            f"{a['mean_candidates_id']:7.2f} "
            f"{a['token_compression_pct_id_stage1_schema']:8.2f}%"
        )
    lines.append("")
    lines.append("Full-JSON End-to-End Matrix (n=214 queries incl. all 45 2-tool queries + inputSchema validation):")
    lines.append(
        f"{'Model':<34s} {'Arm':<22s} {'ID Exact':>9s} {'10%OOV':>8s} {'RawMix':>8s} {'Multi2':>8s} {'SchOK':>7s} {'Tok(10%)':>9s} {'p50 ms':>8s}"
    )
    lines.append("-" * 118)
    for m in sip["e2e_full_json_matrix"]:
        mname = m["downstream_llm"]
        for alabel, st in m["arms"].items():
            lines.append(
                f"{mname:<34s} {alabel:<22s} "
                f"{st['id_strict_exact_accuracy']*100:8.1f}% "
                f"{st['overall_strict_accuracy_oov_10pct_weighted']*100:7.1f}% "
                f"{st['overall_strict_accuracy_raw_test_mix']*100:7.1f}% "
                f"{st['cross_slice_multi_strict_exact_accuracy']*100:7.1f}% "
                f"{st['schema_valid_rate_id']*100:6.1f}% "
                f"{st['mean_prompt_tokens_oov_10pct_weighted']:9.1f} "
                f"{st['e2e_latency_p50_ms']:8.1f}"
            )
    lines.append("")
    lines.append(f"Multi-Server 240-Tool OSS Generalization (Suite SHA-256: {ms['dataset_manifest']['hashes']['suite_sha256'][:16]}...):")
    for a in ms["arms"]:
        if a["arm"] in ("static_slices_routed", "denoised_bm25_top8", "bge_m3_raw_top8", "bge_m3_denoised_whitened_top8", "mcp_sieve_v2_funnel"):
            lines.append(
                f"  {a['arm']:<34s} ID={a['id_zero_miss_recall']*100:5.1f}% | ConfT1={a['confused_pairs_top1_hit_rate']*100:5.1f}% | "
                f"Multi={a['cross_slice_multi_zero_miss_recall']*100:5.1f}% | OOV={a['oov_abstention_rate']*100:5.1f}% | Avg|C|={a['mean_candidates_id']:5.2f}"
            )
    return "\n".join(lines)


def _cmd_benchmark_v2(args: argparse.Namespace) -> int:
    sip_res, ms_res = run_phase1c_full_suite(
        catalog_path=args.catalog,
        slices_manifest_path=args.slices,
        enrichment_model_path=args.enrich_model,
        enrichment_public_id=args.enrich_label or "mlx-community/Qwen3.5-4B-MLX-4bit",
        catalog1010_enrichment_cache_path=args.enrich_cache_out,
        multiserver_enrichment_cache_path=args.multiserver_enrich_cache_out,
        bge_model=args.bge_model,
        reranker_model=args.reranker_model,
        qwen3_4b_bf16_path=args.qwen3_4b_model,
        qwen35_4b_4bit_path=args.qwen35_4b_model,
        qwen35_9b_4bit_path=args.qwen35_9b_4bit_model,
        qwen35_9b_8bit_path=args.qwen35_9b_8bit_model,
        qwen3_14b_4bit_path=args.qwen3_14b_4bit_model,
        run_deepseek_cloud=args.deepseek_cloud,
        deepseek_base_url=args.deepseek_base_url,
        deepseek_model=args.deepseek_model,
        deepseek_models=args.deepseek_models,
        deepseek_api_key_env=args.deepseek_key_env,
        deepseek_workers=args.deepseek_workers,
        top_k=args.top_k,
        rerank_top_m=args.rerank_top_m,
        alpha=args.alpha,
        alpha_oov=args.alpha_oov,
        seed=args.seed,
        catalog1010_output_json_path=args.out,
        multiserver_output_json_path=args.multiserver_out,
        checkpoint_dir=args.checkpoint_dir,
    )
    if args.json:
        print(json.dumps({"catalog1010": sip_res, "multiserver": ms_res}, indent=2, ensure_ascii=False))
    else:
        print(_format_phase1c_table(sip_res, ms_res))
    return 0


def _build_proxy_runtime(
    args: argparse.Namespace,
) -> tuple[SifterMCPProxy, Any, Any]:
    """Construct `SifterMCPProxy` + optional neural encoder/reranker from parsed CLI `proxy` args."""
    sources = sum(bool(x) for x in (args.catalog, args.upstream_url, args.upstream_cmd))
    if sources != 1:
        raise ValueError("specify exactly one of --catalog, --upstream-url, or --upstream-cmd.")

    upstream: UpstreamTransport
    if args.catalog:
        loaded = load_catalog(args.catalog)
        upstream = StaticCatalogUpstream(loaded.tools)
    elif args.upstream_url:
        upstream = HttpJsonRpcUpstream(args.upstream_url, timeout_s=args.timeout)
    else:
        cmd = shlex.split(args.upstream_cmd)
        upstream = StdioSubprocessUpstream(cmd)

    encoder = None
    enc_spec = (getattr(args, "encoder_model", None) or "tfidf-svd").strip()
    if enc_spec.lower() not in ("", "tfidf-svd", "tfidf_svd", "cpu"):
        if "qwen" in enc_spec.lower():
            from .encoders_neural import Qwen4BPrefillEncoder

            encoder = Qwen4BPrefillEncoder(enc_spec)
        else:
            from .encoders_neural import BgeM3Encoder

            encoder = BgeM3Encoder(enc_spec)

    enrich_cache = EnrichmentCache.load(args.enrich_cache) if args.enrich_cache else None
    reranker = None
    if args.reranker_model:
        from .encoders_neural import BgeRerankerV2M3

        reranker = BgeRerankerV2M3(args.reranker_model, pool_top_m=args.rerank_top_m)

    eff_alpha = args.alpha if getattr(args, "alpha", None) is not None else 0.05
    eff_alpha_oov = args.alpha_oov if getattr(args, "alpha_oov", None) is not None else 0.05

    router = SifterRouter(
        encoder=encoder,
        svd_dim=args.svd_dim,
        use_denoiser=not args.no_denoiser,
        use_whitening=not args.no_whitening,
        bm25_weight=args.bm25_weight,
        enrichment_cache=enrich_cache,
        reranker=reranker,
        rerank_top_m=args.rerank_top_m,
        split_multi_clause=args.split_clauses,
        alpha=eff_alpha,
        alpha_oov=eff_alpha_oov,
        default_top_k=args.top_k,
        strip_non_routing_on_output=args.strip_non_routing,
    )
    if getattr(args, "calibration_json", None):
        router.load_calibration(
            args.calibration_json,
            alpha=getattr(args, "alpha", None),
            alpha_oov=getattr(args, "alpha_oov", None),
        )

    loop_guard = (
        LoopGuard(window_w=args.loop_window, enable_brent_anchor=not args.no_brent_anchor)
        if args.loop_guard
        else None
    )
    valid_privileges = {"READ_ONLY", "WRITE", "DESTRUCTIVE", "PAID"}
    if args.taint_policy and not args.taint_guard:
        raise ValueError("--taint-policy requires --taint-guard.")
    taint_guard = None
    if args.taint_guard:
        overrides: dict[str, str] = {}
        for spec in args.taint_policy or []:
            if "=" not in spec:
                raise ValueError(f"invalid --taint-policy {spec!r}; expected TOOL_NAME=PRIVILEGE.")
            k, v = spec.split("=", 1)
            priv = v.strip().upper()
            if priv not in valid_privileges:
                raise ValueError(
                    f"invalid privilege {priv!r} in --taint-policy; expected one of {sorted(valid_privileges)}."
                )
            overrides[k.strip()] = priv
        taint_guard = TaintGuard(policy_overrides=overrides)

    proxy = SifterMCPProxy(
        upstream,
        router=router,
        default_query=args.default_query,
        loop_guard=loop_guard,
        taint_guard=taint_guard,
    )
    return proxy, encoder, reranker


def _cmd_proxy(args: argparse.Namespace) -> int:
    try:
        proxy, encoder, reranker = _build_proxy_runtime(args)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    try:
        proxy.serve_stdio()
    finally:
        proxy.close()
        if reranker is not None and hasattr(reranker, "close"):
            reranker.close()
        if encoder is not None and hasattr(encoder, "close"):
            encoder.close()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mcp-sifter",
        description="Zero-training MCP tool catalog denoiser, 3-stage whitened conformal router, and transparent safety proxy.",
    )
    parser.add_argument("--version", action="version", version=f"mcp-sifter {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    # audit
    p_audit = sub.add_parser("audit", help="Audit an MCP tools/list JSON catalog for bloat, boilerplate, and crowding.")
    p_audit.add_argument("catalog", help="Path to MCP tools JSON (JSON-RPC tools/list, {'tools': [...]}, or list).")
    p_audit.add_argument("--json", action="store_true", help="Print structured JSON output.")
    p_audit.add_argument("--no-crowding", action="store_true", help="Skip CPU TF-IDF+SVD cosine crowding diagnostics.")
    p_audit.add_argument("--svd-dim", type=int, default=128, help="SVD dimension for crowding audit (default: 128).")
    p_audit.add_argument("--out", help="Optional path to save audit JSON report.")
    p_audit.set_defaults(func=_cmd_audit)

    # denoise
    p_den = sub.add_parser("denoise", help="Strip non-routing fields and boilerplate while preserving name & inputSchema.")
    p_den.add_argument("catalog", help="Path to MCP tools JSON.")
    p_den.add_argument("-o", "--output", help="Output JSON path (prints to stdout if omitted).")
    p_den.add_argument(
        "--format",
        choices=("stage1", "routing"),
        default="stage1",
        help="stage1: cleaned MCP tool objects; routing: normalized routing text + verbatim inputSchema.",
    )
    p_den.add_argument("--pretty", action="store_true", help="Pretty-print JSON output.")
    p_den.set_defaults(func=_cmd_denoise)

    # index (offline index & multi-view intent enrichment)
    p_idx = sub.add_parser(
        "index",
        help="Build offline Stage-0 index and optional zero-leakage multi-view intent enrichment cache.",
    )
    p_idx.add_argument("catalog", help="Path to MCP tools JSON.")
    p_idx.add_argument("--enrich", action="store_true", help="Generate offline multi-view everyday user intent phrases per tool.")
    p_idx.add_argument(
        "--enrich-model",
        default="mlx-community/Qwen3.5-4B-MLX-4bit",
        help="Local MLX model repo or path for offline enrichment (default: mlx-community/Qwen3.5-4B-MLX-4bit).",
    )
    p_idx.add_argument("--enrich-label", help="Canonical public model ID recorded in cache JSON.")
    p_idx.add_argument("--phrases-per-tool", type=int, default=4, help="Everyday intent phrases per tool (default: 4).")
    p_idx.add_argument("--batch-size", type=int, default=16, help="Offline batch size for MLX generation (default: 16).")
    p_idx.add_argument(
        "--heuristic-only",
        action="store_true",
        help="Use deterministic pure-CPU schema phrases without loading a local LLM.",
    )
    p_idx.add_argument("--force", action="store_true", help="Re-generate even if output cache already has matching SHA-256 entries.")
    p_idx.add_argument("-o", "--output", help="Output JSON path for enrichment cache.")
    p_idx.add_argument("--json", action="store_true", help="Print full enrichment JSON to stdout.")
    p_idx.set_defaults(func=_cmd_index)

    # benchmark
    p_bench = sub.add_parser("benchmark", help="Run the pure-CPU comparative benchmark on a Catalog-1010 snapshot.")
    p_bench.add_argument("catalog", help="Path to full_catalog_tools_pretty.json or full_mcp_tools_list_raw.json.")
    p_bench.add_argument("--slices", required=True, help="Path to slices_manifest.json.")
    p_bench.add_argument("--out", help="Path to write frozen JSON benchmark results.")
    p_bench.add_argument("--export-dataset", help="Optional path to write generated train/cal/test dataset + SHA-256 manifest.")
    p_bench.add_argument("--svd-dim", type=int, default=256, help="TF-IDF+SVD embedding dimension (default: 256).")
    p_bench.add_argument("--top-k", type=int, default=8, help="Fixed Top-K for non-conformal baselines (default: 8).")
    p_bench.add_argument("--alpha", type=float, default=0.05, help="Conformal target miscoverage rate (default: 0.05).")
    p_bench.add_argument("--alpha-oov", type=float, default=0.05, help="ID false-abstention control level (default: 0.05).")
    p_bench.add_argument(
        "--score-mode",
        choices=("neg_z", "z_margin", "margin", "similarity", "aps"),
        default="neg_z",
        help="Conformal nonconformity score function (default: neg_z).",
    )
    p_bench.add_argument(
        "--oov-mode",
        choices=("hybrid_z_max", "max_score", "top1_zscore"),
        default="hybrid_z_max",
        help="ID-calibrated OOV abstention gate statistic (default: hybrid_z_max).",
    )
    p_bench.add_argument("--seed", type=int, default=20261228, help="Deterministic seed (default: 20261228).")
    p_bench.add_argument("--json", action="store_true", help="Print full benchmark JSON to stdout.")
    p_bench.set_defaults(func=_cmd_benchmark)

    # benchmark-neural
    p_b1b = sub.add_parser(
        "benchmark-neural",
        help="Run colloquial zero-acronym neural retrieval & end-to-end Qwen-4B benchmark.",
    )
    p_b1b.add_argument("catalog", help="Path to full_catalog_tools_pretty.json.")
    p_b1b.add_argument("--slices", required=True, help="Path to slices_manifest.json.")
    p_b1b.add_argument("--out", help="Path to write frozen neural benchmark JSON results.")
    p_b1b.add_argument("--bge-model", default="BAAI/bge-m3", help="Dense embedding model repo or path.")
    p_b1b.add_argument("--qwen3-model", default="Qwen/Qwen3-4B", help="Qwen-4B MLX model repo or path.")
    p_b1b.add_argument("--qwen3-label", help="Public display name for Qwen-4B in report JSON.")
    p_b1b.add_argument("--qwen35-model", help="Optional 4-bit MLX Qwen3.5-4B model repo or path.")
    p_b1b.add_argument("--qwen35-label", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="Public display name for Qwen3.5-4B.")
    p_b1b.add_argument("--top-k", type=int, default=8, help="Fixed Top-K for non-conformal baselines (default: 8).")
    p_b1b.add_argument("--alpha-bge", type=float, default=0.05, help="Conformal alpha for BGE-M3 track (default: 0.05).")
    p_b1b.add_argument("--alpha-qwen", type=float, default=0.05, help="Conformal alpha for Qwen-4B track (default: 0.05).")
    p_b1b.add_argument("--alpha-oov", type=float, default=0.05, help="ID false-abstention control level (default: 0.05).")
    p_b1b.add_argument("--score-mode", choices=("neg_z", "z_margin", "margin", "similarity", "aps"), default="neg_z")
    p_b1b.add_argument("--oov-mode", choices=("hybrid_z_max", "max_score", "top1_zscore"), default="hybrid_z_max")
    p_b1b.add_argument("--no-mondrian", action="store_true", help="Disable observable spread Mondrian stratification.")
    p_b1b.add_argument("--seed", type=int, default=20261229, help="Deterministic seed (default: 20261229).")
    p_b1b.add_argument("--json", action="store_true", help="Print full JSON to stdout.")
    p_b1b.set_defaults(func=_cmd_benchmark_neural)

    # benchmark-v2 (v0.2.1 full-JSON 3-stage funnel + local MLX + DeepSeek cloud + Multi-Server)
    p_bv2 = sub.add_parser(
        "benchmark-v2",
        help="Run full-JSON 3-stage funnel, 7-model local MLX + DeepSeek E2E, and 7-server OSS benchmark.",
    )
    p_bv2.add_argument("catalog", help="Path to full_catalog_tools_pretty.json.")
    p_bv2.add_argument("--slices", required=True, help="Path to slices_manifest.json.")
    p_bv2.add_argument("--out", help="Path to write frozen Catalog-1010 full-JSON results.")
    p_bv2.add_argument("--multiserver-out", help="Path to write frozen 240-tool Multi-Server JSON results.")
    p_bv2.add_argument("--enrich-model", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="Offline enrichment MLX model.")
    p_bv2.add_argument("--enrich-label", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="Public HF ID for enrichment model.")
    p_bv2.add_argument("--enrich-cache-out", help="Optional path to save/reuse Catalog-1010 enrichment JSON cache.")
    p_bv2.add_argument("--multiserver-enrich-cache-out", help="Optional path to save/reuse Multi-Server enrichment JSON cache.")
    p_bv2.add_argument("--bge-model", default="BAAI/bge-m3", help="Stage-1 dense embedding model.")
    p_bv2.add_argument("--reranker-model", default="BAAI/bge-reranker-v2-m3", help="Stage-1.5 cross-encoder reranker model.")
    p_bv2.add_argument("--qwen3-4b-model", default="Qwen/Qwen3-4B", help="Qwen3-4B BF16 model repo or path.")
    p_bv2.add_argument("--qwen35-4b-model", default="mlx-community/Qwen3.5-4B-MLX-4bit", help="Qwen3.5-4B 4-bit model repo or path.")
    p_bv2.add_argument("--qwen35-9b-4bit-model", help="Optional Qwen3.5-9B 4-bit MLX path or repo.")
    p_bv2.add_argument("--qwen35-9b-8bit-model", help="Optional Qwen3.5-9B 8-bit MLX path or repo.")
    p_bv2.add_argument("--qwen3-14b-4bit-model", help="Optional Qwen3-14B 4-bit MLX path or repo.")
    p_bv2.add_argument("--deepseek-cloud", action="store_true", help="Include cloud DeepSeek V4 API arm(s) in E2E matrix.")
    p_bv2.add_argument("--deepseek-base-url", default="https://api.deepseek.com", help="OpenAI-compatible base URL.")
    p_bv2.add_argument("--deepseek-model", default="deepseek-flash", help="Primary cloud model ID (default: deepseek-flash).")
    p_bv2.add_argument("--deepseek-models", nargs="+", help="One or more cloud model IDs (e.g. deepseek-flash deepseek-v4-pro).")
    p_bv2.add_argument("--deepseek-key-env", default="DEEPSEEK_API_KEY", help="Environment variable holding API key.")
    p_bv2.add_argument("--deepseek-workers", type=int, default=6, help="Concurrent HTTP workers for cloud E2E (default: 6).")
    p_bv2.add_argument("--top-k", type=int, default=8, help="Fixed Top-K for non-conformal baselines (default: 8).")
    p_bv2.add_argument("--rerank-top-m", type=int, default=20, help="Stage-1 Top-M candidate pool for Stage-1.5 reranker (default: 20).")
    p_bv2.add_argument("--alpha", type=float, default=0.05, help="Conformal miscoverage alpha (default: 0.05).")
    p_bv2.add_argument("--alpha-oov", type=float, default=0.05, help="OOV false-abstention alpha_oov (default: 0.05).")
    p_bv2.add_argument("--seed", type=int, default=20261230, help="Deterministic seed (default: 20261230).")
    p_bv2.add_argument("--checkpoint-dir", help="Optional scratch directory for incremental per-model E2E checkpoints.")
    p_bv2.add_argument("--json", action="store_true", help="Print full JSON to stdout.")
    p_bv2.set_defaults(func=_cmd_benchmark_v2)

    # proxy
    p_proxy = sub.add_parser("proxy", help="Run transparent MCP JSON-RPC 2.0 stdio router proxy.")
    p_proxy.add_argument("--catalog", help="Local MCP tools JSON catalog (offline static upstream mode).")
    p_proxy.add_argument("--upstream-url", help="Remote Streamable HTTP / JSON-RPC MCP upstream URL.")
    p_proxy.add_argument("--upstream-cmd", help="Command string to spawn an upstream MCP stdio server.")
    p_proxy.add_argument("--top-k", type=int, default=8, help="Default Top-K when uncalibrated (default: 8).")
    p_proxy.add_argument(
        "--encoder-model",
        default="tfidf-svd",
        help="Stage-1 encoder: 'tfidf-svd' (default pure-CPU) or HuggingFace repo/path (e.g. BAAI/bge-m3).",
    )
    p_proxy.add_argument("--svd-dim", type=int, default=256, help="TF-IDF+SVD embedding dimension (default: 256).")
    p_proxy.add_argument("--bm25-weight", type=float, default=0.0, help="Optional lexical BM25 blend weight (default: 0.0).")
    p_proxy.add_argument("--enrich-cache", help="Optional path to offline multi-view intent enrichment JSON cache.")
    p_proxy.add_argument("--reranker-model", help="Optional Stage-1.5 cross-encoder reranker repo (e.g. BAAI/bge-reranker-v2-m3).")
    p_proxy.add_argument("--rerank-top-m", type=int, default=20, help="Stage-1 candidate pool size for Stage-1.5 reranker (default: 20).")
    p_proxy.add_argument("--split-clauses", action="store_true", help="Enable deterministic Multi-Clause Query Splitter for compound intents.")
    p_proxy.add_argument(
        "--calibration-json",
        help="Optional path to saved ConformalPruner calibration JSON (enables variable-size conformal sets & OOV gate).",
    )
    p_proxy.add_argument("--alpha", type=float, default=None, help="Conformal miscoverage alpha (overrides --calibration-json if set; default: 0.05).")
    p_proxy.add_argument("--alpha-oov", type=float, default=None, help="ID false-abstention alpha_oov (overrides --calibration-json if set; default: 0.05).")
    p_proxy.add_argument("--no-denoiser", action="store_true", help="Disable Stage-0 schema denoising.")
    p_proxy.add_argument("--no-whitening", action="store_true", help="Disable online ridge whitening.")
    p_proxy.add_argument(
        "--strip-non-routing",
        action="store_true",
        help="Strip outputSchema/_meta/annotations from pruned tools/list output (preserves name & inputSchema).",
    )
    p_proxy.add_argument("--default-query", help="Optional initial active query context.")
    p_proxy.add_argument("--timeout", type=float, default=30.0, help="HTTP upstream timeout in seconds (default: 30).")
    p_proxy.add_argument(
        "--loop-guard",
        action="store_true",
        help="Enable LoopGuard (W=8 sliding window + O(1) Brent anchor + schema-agnostic progress potential) on tools/call.",
    )
    p_proxy.add_argument(
        "--loop-window",
        type=int,
        default=8,
        help="Sliding window size W for LoopGuard (default: 8).",
    )
    p_proxy.add_argument(
        "--no-brent-anchor",
        action="store_true",
        help="Disable O(1) Brent anchor inside LoopGuard (window-only mode).",
    )
    p_proxy.add_argument(
        "--taint-guard",
        action="store_true",
        help="Enable TaintGuard high-entropy/sink taint isolation and write confirmation interlock.",
    )
    p_proxy.add_argument(
        "--taint-policy",
        action="append",
        help="Override tool privilege level as TOOL_NAME=READ_ONLY|WRITE|DESTRUCTIVE|PAID (repeatable).",
    )
    p_proxy.set_defaults(func=_cmd_proxy)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
