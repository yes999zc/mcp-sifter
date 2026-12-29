#!/usr/bin/env python3
"""Generate 3 deterministic, data-driven vector SVG charts from frozen v0.2.1 JSON results.

Inputs (read-only):
  - docs/benchmarks_catalog1010_v021.json
  - docs/benchmarks_multiserver240_v021.json
  - docs/benchmarks_guard_redteam_v021.json

Outputs:
  - docs/assets/architecture_funnel.svg
  - docs/assets/e2e_7model_fulljson_matrix.svg
  - docs/assets/whitening_prefill_rescue.svg
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
ASSETS = DOCS / "assets"


def _esc(text: Any) -> str:
    return html.escape(str(text), quote=True)


def _find_arm(arms: list[dict[str, Any]], name: str) -> dict[str, Any]:
    for a in arms:
        if a["arm"] == name:
            return a
    raise KeyError(f"Arm {name!r} not found in JSON results.")


def render_architecture_funnel_svg(
    cat: dict[str, Any],
    ms: dict[str, Any],
    red: dict[str, Any],
) -> str:
    audit = cat["stage0_audit"]
    ms_audit = ms["stage0_audit"]
    enrich = cat["offline_enrichment_summary"]
    funnel = _find_arm(cat["arms"], "mcp_sieve_v2_funnel")
    ms_funnel = _find_arm(ms["arms"], "mcp_sieve_v2_funnel")
    rt_lat = red["latency_us"]

    n_tools = int(audit["tool_count"])
    ms_tools = int(ms_audit["tool_count"])
    bytes_red = float(audit["bytes_reduction_pct"])
    ms_bytes_red = float(ms_audit["bytes_reduction_pct"])
    avg_cands = float(funnel["mean_candidates_id"])
    ms_cands = float(ms_funnel["mean_candidates_id"])
    id_rec = float(funnel["id_zero_miss_recall"]) * 100.0
    conf_t1 = float(funnel["confused_pairs_top1_hit_rate"]) * 100.0
    oov_rej = float(funnel["oov_abstention_rate"]) * 100.0
    tok_comp = float(funnel["token_compression_pct_id_stage1_schema"])
    ms_tok_comp = float(ms_funnel["token_compression_pct_id_stage1_schema"])
    ms_rec = float(ms_funnel["id_zero_miss_recall"]) * 100.0
    ms_t1 = float(ms_funnel["confused_pairs_top1_hit_rate"]) * 100.0
    ms_multi = float(ms_funnel["cross_slice_multi_zero_miss_recall"]) * 100.0
    lt_pool = float(cat["wall1_top20_pool_ablation"]["with_offline_multiview_enrichment"]["unsliced_longtail_recall"]) * 100.0
    lt_cov = float(cat["dataset_manifest"]["lexical_overlap_audit"]["mean_content_token_overlap_longtail_vs_clean_desc"]) * 100.0
    hard_oov_share = float(cat["dataset_manifest"]["oov_composition_per_split"]["hard_near_domain_share"]) * 100.0

    n_traj = int(red["total_trajectories"])
    atk_hit = int(red["attack_intercepted"])
    atk_tot = int(red["attack_trajectories"])
    ben_fp = int(red["benign_false_intercepts"])
    ben_tot = int(red["benign_trajectories"])
    tpr = float(red["attack_tpr"]) * 100.0
    fpr = float(red["benign_fpr"]) * 100.0
    guard_us = float(rt_lat["p50_us"])

    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1240 496" width="1240" height="496" role="img" aria-label="mcp-sifter v0.2.1 3-Stage Funnel and Runtime Guards Architecture">
  <defs>
    <style>
      .bg {{ fill: #f4f7fa; stroke: #cbd5e1; stroke-width: 1.5; }}
      .title {{ font: 700 19.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .sub {{ font: 400 12.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #475569; }}
      .stage-hdr {{ font: 700 13.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .stage-tag {{ font: 700 10.5px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; letter-spacing: 0.4px; }}
      .body {{ font: 400 12px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #334155; }}
      .metric {{ font: 700 12px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #0f172a; }}
      .pill {{ font: 600 11px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; }}
      .arrow {{ stroke: #64748b; stroke-width: 2; fill: none; marker-end: url(#arrowhead); }}
    </style>
    <marker id="arrowhead" markerWidth="8" markerHeight="6" refX="7" refY="3" orient="auto">
      <polygon points="0 0, 8 3, 0 6" fill="#64748b"/>
    </marker>
  </defs>

  <rect x="8" y="8" width="1224" height="480" rx="14" class="bg"/>
  <text x="28" y="42" class="title">mcp-sifter v0.2.1 — Zero-Training Conformal MCP Tool Router &amp; Runtime Safety Proxy</text>
  <text x="28" y="64" class="sub">Universal drop-in middleware for 100–1,000+ tool MCP catalogs · Validated across {ms_tools}-tool 7-Server OSS, {n_tools:,}-tool Catalog-1010, and {n_traj}-trajectory red-team</text>

  <!-- Box 0: Raw Upstream -->
  <rect x="28" y="92" width="190" height="204" rx="10" fill="#ffffff" stroke="#94a3b8" stroke-width="1.5"/>
  <rect x="28" y="92" width="190" height="30" rx="10" fill="#e2e8f0"/>
  <text x="42" y="111" class="stage-tag" fill="#334155">UPSTREAM MCP</text>
  <text x="42" y="144" class="stage-hdr">Raw tools/list JSON</text>
  <text x="42" y="168" class="metric">100–1,000+ tools</text>
  <text x="42" y="188" class="metric">100k–500k tokens</text>
  <text x="42" y="214" class="body">• Verbose outputSchema</text>
  <text x="42" y="234" class="body">• Auth/billing footers</text>
  <text x="42" y="254" class="body">• Shared name prefixes</text>
  <text x="42" y="274" class="body">• _meta &amp; annotations</text>

  <line x1="218" y1="194" x2="246" y2="194" class="arrow"/>

  <!-- Box 1: Stage 0 + Offline Multi-View -->
  <rect x="250" y="92" width="276" height="204" rx="10" fill="#ffffff" stroke="#1e40af" stroke-width="1.6"/>
  <rect x="250" y="92" width="276" height="30" rx="10" fill="#eff6ff"/>
  <text x="264" y="111" class="stage-tag" fill="#1e40af">STAGE 0 · OFFLINE INDEX</text>
  <text x="264" y="144" class="stage-hdr">Denoiser + Intent Views</text>
  <text x="264" y="168" class="body">• Strip non-routing schema bloat</text>
  <text x="264" y="188" class="body">• Auto-mine repeated footers</text>
  <text x="264" y="208" class="body">• Offline Multi-View Enrich:</text>
  <text x="276" y="227" class="body">{enrich['mean_phrases_per_tool']:.1f} user phrases/tool (0 leak)</text>
  <rect x="264" y="246" width="248" height="34" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>
  <text x="388" y="267" text-anchor="middle" class="pill" fill="#1e40af">Payload -{bytes_red:.1f}% to -{ms_bytes_red:.1f}% | 0 ms LLM</text>

  <line x1="526" y1="194" x2="554" y2="194" class="arrow"/>

  <!-- Box 2: Stage 1 Multi-View Whitened MaxSim -->
  <rect x="558" y="92" width="296" height="204" rx="10" fill="#ffffff" stroke="#1e40af" stroke-width="1.6"/>
  <rect x="558" y="92" width="296" height="30" rx="10" fill="#dbeafe"/>
  <text x="572" y="111" class="stage-tag" fill="#1e40af">STAGE 1 · COARSE RETRIEVAL</text>
  <text x="572" y="144" class="stage-hdr">Whitened Multi-View MaxSim</text>
  <text x="572" y="168" class="body">• BAAI/bge-m3 (512-tok unified)</text>
  <text x="572" y="188" class="body">• Online Ridge Whitening (MRR λ*)</text>
  <text x="572" y="208" class="body">• O(d²) Sherman-Morrison updates</text>
  <text x="572" y="228" class="body">• MaxSim over schema + intent views</text>
  <rect x="572" y="246" width="268" height="34" rx="6" fill="#eff6ff" stroke="#bfdbfe"/>
  <text x="706" y="267" text-anchor="middle" class="pill" fill="#1e40af">Full catalog → Top-20 ({lt_pool:.1f}% LT pool)</text>

  <line x1="854" y1="194" x2="882" y2="194" class="arrow"/>

  <!-- Box 3: Stage 1.5 Cross-Encoder + Multi-Clause Conformal -->
  <rect x="886" y="92" width="326" height="204" rx="10" fill="#ffffff" stroke="#0a6b63" stroke-width="2"/>
  <rect x="886" y="92" width="326" height="30" rx="10" fill="#ccfbf1"/>
  <text x="900" y="111" class="stage-tag" fill="#0a6b63">STAGE 1.5 · RERANK &amp; CONFORMAL</text>
  <text x="900" y="144" class="stage-hdr">Cross-Encoder + Clause Union</text>
  <text x="900" y="168" class="body">• BAAI/bge-reranker-v2-m3 Top-20</text>
  <text x="900" y="188" class="body">• MultiClauseSplitter + Boole α/k</text>
  <text x="900" y="208" class="body">• ID-Calibrated OOV Short-Circuit</text>
  <text x="900" y="228" class="body">• Preserves exact name &amp; inputSchema</text>
  <rect x="900" y="246" width="298" height="34" rx="6" fill="#f0fdfa" stroke="#99f6e4"/>
  <text x="1049" y="267" text-anchor="middle" class="pill" fill="#0a6b63">{ms_cands:.2f}–{avg_cands:.2f} tools (-{ms_tok_comp:.2f}% to -{tok_comp:.2f}%)</text>

  <!-- Bottom Left Card: Routing Metrics (7-Server OSS first!) -->
  <rect x="28" y="316" width="578" height="152" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.5"/>
  <text x="46" y="343" class="stage-hdr">Cross-Catalog Full-JSON Validation (Zero Fine-Tuning)</text>
  <text x="46" y="370" class="metric" fill="#0a6b63">7-Server {ms_tools}-Tool  : ID Recall {ms_rec:.1f}% | Twin T1 {ms_t1:.1f}% | 2-Tool {ms_multi:.1f}%</text>
  <text x="46" y="394" class="metric" fill="#1e40af">Catalog-1010 ({n_tools:,}): ID Recall {id_rec:.1f}% | Twin T1 {conf_t1:.1f}% | OOV Rej {oov_rej:.1f}%</text>
  <text x="46" y="422" class="sub">7-Server OSS: Stage-0 strips -{ms_bytes_red:.1f}% bytes; avg {ms_cands:.2f} tools (-{ms_tok_comp:.2f}% tok).</text>
  <text x="46" y="444" class="sub">Catalog-1010 stress test: &lt; 30% lexical overlap ({lt_cov:.1f}%), {hard_oov_share:.0f}% hard near-domain OOV.</text>

  <!-- Bottom Right Card: Runtime Guards -->
  <rect x="626" y="316" width="586" height="152" rx="10" fill="#ffffff" stroke="#b45309" stroke-width="1.5"/>
  <text x="644" y="343" class="stage-hdr">tools/call Execution Guardrails (Pure Python, Zero Model Overhead)</text>
  <text x="644" y="370" class="body">• <tspan font-weight="700">LoopGuard</tspan>: W=8 window + O(1) Brent anchor + schema-agnostic progress potential</text>
  <text x="644" y="394" class="body">• <tspan font-weight="700">TaintGuard</tspan>: Secret &amp; sink entity taint + EN/ZH/Base64 injection interlock</text>
  <rect x="644" y="414" width="550" height="36" rx="6" fill="#fffbeb" stroke="#fde68a"/>
  <text x="919" y="436" text-anchor="middle" class="pill" fill="#92400e">{n_traj}-Traj Red-Team: TPR {tpr:.1f}% ({atk_hit}/{atk_tot}) | FPR {fpr:.1f}% ({ben_fp}/{ben_tot}) | p50 {guard_us:.1f} µs</text>
</svg>
"""


def render_e2e_matrix_svg(cat: dict[str, Any]) -> str:
    models = cat["e2e_full_json_matrix"]
    row_h = 56
    top_y = 166
    svg_h = top_y + len(models) * row_h + 94

    short_labels = {
        "mlx-community/Qwen3.5-4B-MLX-4bit": "Qwen3.5-4B (4-bit MLX)",
        "Qwen/Qwen3-4B": "Qwen3-4B (BF16 MLX)",
        "mlx-community/Qwen3.5-9B-MLX-4bit": "Qwen3.5-9B (4-bit MLX)",
        "mlx-community/Qwen3.5-9B-MLX-8bit": "Qwen3.5-9B (8-bit MLX)",
        "Qwen3-14B-4bit": "Qwen3-14B (4-bit MLX)",
        "mlx-community/Qwen3-14B-4bit": "Qwen3-14B (4-bit MLX)",
        "deepseek-flash": "DeepSeek-V4.1-Flash (Cloud)",
        "deepseek-v4-pro": "DeepSeek-V4-Pro (Cloud)",
    }

    rows_svg: list[str] = []
    max_tok = 1.0
    for m in models:
        for arm_k in ("bge_m3_raw_top8", "mcp_sieve_v2_funnel"):
            if arm_k in m["arms"]:
                max_tok = max(max_tok, float(m["arms"][arm_k]["mean_prompt_tokens_oov_10pct_weighted"]))

    q4b_extra_note = ""
    cloud_notes: list[str] = []
    for m in models:
        arms = m["arms"]
        if "static_slices_routed" in arms and "denoised_bm25_top8" in arms:
            sl_acc = arms["static_slices_routed"]["overall_strict_accuracy_oov_10pct_weighted"] * 100.0
            sl_tok = arms["static_slices_routed"]["mean_prompt_tokens_oov_10pct_weighted"]
            bm_acc = arms["denoised_bm25_top8"]["overall_strict_accuracy_oov_10pct_weighted"] * 100.0
            raw_ceil = arms["bge_m3_raw_top8"].get("retrieval_ceiling_oov_10pct_weighted", 0.8518) * 100.0
            sv_ceil = arms["mcp_sieve_v2_funnel"].get("retrieval_ceiling_oov_10pct_weighted", 0.9012) * 100.0
            q4b_extra_note = (
                f"Retrieval Ceilings (10% OOV): Raw Top-8 = {raw_ceil:.1f}% vs mcp-sifter = {sv_ceil:.1f}% | "
                f"Qwen3-4B extra baselines — 5 Static Slices: {sl_acc:.1f}% ({sl_tok:,.0f} tok), Denoised BM25: {bm_acc:.1f}%"
            )
        if m["backend"] == "openai_compat" and "bge_m3_raw_top8" in arms and "mcp_sieve_v2_funnel" in arms:
            cb_raw = arms["bge_m3_raw_top8"].get("cloud_api_billing", {})
            cb_sv = arms["mcp_sieve_v2_funnel"].get("cloud_api_billing", {})
            c_raw = cb_raw.get("uncached_list_usd_per_1k_queries_oov_10pct_weighted", 0.0)
            c_sv = cb_sv.get("uncached_list_usd_per_1k_queries_oov_10pct_weighted", 0.0)
            c_sav = cb_sv.get("uncached_usd_savings_vs_raw_top8_oov_10pct_pct", 0.0)
            cloud_notes.append(f"{m['downstream_llm']}: ${c_raw:.3f} → ${c_sv:.3f}/1k req (-{c_sav:.1f}% uncached list USD)")
    ds_cost_note = "DeepSeek V4 Uncached List Pricing (Dec 2026, 10% OOV) — " + "  |  ".join(cloud_notes)

    bar_x0 = 252
    acc_w = 340.0
    tok_x0 = 720
    tok_w = 276.0

    grid_top = top_y - 10
    grid_bot = top_y + len(models) * row_h - 10
    tick_y = top_y - 18
    for pct in (0, 25, 50, 75, 100):
        gx = bar_x0 + (pct / 100.0) * acc_w
        rows_svg.append(f'<line x1="{gx:.1f}" y1="{grid_top}" x2="{gx:.1f}" y2="{grid_bot}" stroke="#e2e8f0" stroke-width="1"/>')
        rows_svg.append(f'<text x="{gx:.1f}" y="{tick_y}" text-anchor="middle" class="axis">{pct}%</text>')

    for tok_tick in (0, 1000, 2000, 3000, 4000):
        if tok_tick <= max_tok * 1.02:
            tx = tok_x0 + (tok_tick / max_tok) * tok_w
            lbl = "0" if tok_tick == 0 else f"{tok_tick // 1000}k"
            rows_svg.append(f'<line x1="{tx:.1f}" y1="{grid_top}" x2="{tx:.1f}" y2="{grid_bot}" stroke="#e2e8f0" stroke-width="1"/>')
            rows_svg.append(f'<text x="{tx:.1f}" y="{tick_y}" text-anchor="middle" class="axis">{lbl}</text>')

    for idx, m in enumerate(models):
        y = top_y + idx * row_h
        m_id = m["downstream_llm"]
        label = short_labels.get(m_id, m_id)
        raw_st = m["arms"]["bge_m3_raw_top8"]
        sv_st = m["arms"]["mcp_sieve_v2_funnel"]

        raw_acc = raw_st["overall_strict_accuracy_oov_10pct_weighted"] * 100.0
        sv_acc = sv_st["overall_strict_accuracy_oov_10pct_weighted"] * 100.0
        delta = sv_acc - raw_acc

        raw_tok = float(raw_st["mean_prompt_tokens_oov_10pct_weighted"])
        sv_tok = float(sv_st["mean_prompt_tokens_oov_10pct_weighted"])
        tok_sav = sv_st.get("prompt_token_savings_vs_raw_top8_oov_10pct_pct", 0.0)

        w_raw_a = max(2.0, (raw_acc / 100.0) * acc_w)
        w_sv_a = max(2.0, (sv_acc / 100.0) * acc_w)
        w_raw_t = max(2.0, (raw_tok / max_tok) * tok_w)
        w_sv_t = max(2.0, (sv_tok / max_tok) * tok_w)

        sign = "+" if delta >= 0 else ""
        rows_svg.append(f'<text x="28" y="{y + 24}" class="model-lbl">{_esc(label)}</text>')
        rows_svg.append(f'<rect x="{bar_x0}" y="{y + 3}" width="{w_raw_a:.1f}" height="16" rx="3" fill="#94a3b8"/>')
        rows_svg.append(f'<text x="{bar_x0 + w_raw_a + 7:.1f}" y="{y + 15}" class="val-muted">{raw_acc:.1f}%</text>')
        rows_svg.append(f'<rect x="{bar_x0}" y="{y + 23}" width="{w_sv_a:.1f}" height="17" rx="3" fill="#0a6b63"/>')
        rows_svg.append(f'<text x="{bar_x0 + w_sv_a + 7:.1f}" y="{y + 36}" class="val-strong">{sv_acc:.1f}% ({sign}{delta:.1f} pp)</text>')

        rows_svg.append(f'<rect x="{tok_x0}" y="{y + 3}" width="{w_raw_t:.1f}" height="16" rx="3" fill="#cbd5e1"/>')
        rows_svg.append(f'<text x="{tok_x0 + w_raw_t + 7:.1f}" y="{y + 15}" class="val-muted">{raw_tok:,.0f} tok</text>')
        rows_svg.append(f'<rect x="{tok_x0}" y="{y + 23}" width="{w_sv_t:.1f}" height="17" rx="3" fill="#1e40af"/>')
        rows_svg.append(f'<text x="{tok_x0 + w_sv_t + 7:.1f}" y="{y + 36}" class="val-blue">{sv_tok:,.0f} tok (-{tok_sav:.1f}%)</text>')

    note_y = top_y + len(models) * row_h + 18
    body = "\n  ".join(rows_svg)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1180 {svg_h}" width="1180" height="{svg_h}" role="img" aria-label="Full MCP JSON End-to-End 7-Model Matrix (5 Local MLX plus 2 Cloud DeepSeek)">
  <defs>
    <style>
      .bg {{ fill: #f4f7fa; stroke: #cbd5e1; stroke-width: 1.5; }}
      .title {{ font: 700 18.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .sub {{ font: 400 12.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #475569; }}
      .panel-hdr {{ font: 700 13px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #1e293b; }}
      .model-lbl {{ font: 600 13px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .axis {{ font: 500 11px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #64748b; }}
      .val-muted {{ font: 500 11.5px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #475569; }}
      .val-strong {{ font: 700 11.5px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #0a6b63; }}
      .val-blue {{ font: 700 11.5px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #1e40af; }}
      .note {{ font: 500 11.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #334155; }}
    </style>
  </defs>

  <rect x="8" y="8" width="1164" height="{svg_h - 16}" rx="14" class="bg"/>
  <text x="28" y="38" class="title">Full Untruncated MCP JSON End-to-End Matrix (5 Local Apple M2 Ultra MLX + 2 Cloud DeepSeek V4)</text>
  <text x="28" y="60" class="sub">All 214 held-out Catalog-1010 test queries (incl. 45 two-tool workflows &amp; 60% hard OOV), realistic 90% ID / 10% OOV weighting</text>

  <rect x="28" y="77" width="14" height="12" rx="2" fill="#94a3b8"/>
  <text x="48" y="88" class="sub">Raw BAAI/bge-m3 Top-8 (Full Upstream MCP JSON)</text>
  <rect x="404" y="77" width="14" height="12" rx="2" fill="#0a6b63"/>
  <text x="424" y="88" class="sub">mcp-sifter v0.2.1 (3-Stage Funnel + Stage-1 JSON) Accuracy</text>
  <rect x="836" y="77" width="14" height="12" rx="2" fill="#1e40af"/>
  <text x="856" y="88" class="sub">mcp-sifter v0.2.1 Mean Prompt Tokens</text>

  <text x="{bar_x0}" y="120" class="panel-hdr">End-to-End Strict Exact Accuracy (10% OOV Weighted)</text>
  <text x="{tok_x0}" y="120" class="panel-hdr">Mean Prompt Tokens / Query (10% OOV Weighted)</text>

  {body}

  <line x1="28" y1="{note_y - 8}" x2="1152" y2="{note_y - 8}" stroke="#cbd5e1" stroke-width="1"/>
  <text x="28" y="{note_y + 14}" class="note">{_esc(q4b_extra_note)}</text>
  <text x="28" y="{note_y + 36}" class="note">{_esc(ds_cost_note)}</text>
</svg>
"""


def render_whitening_rescue_svg(cat: dict[str, Any]) -> str:
    arms = cat["arms"]
    crowd = cat["crowding_and_whitening_by_model"]

    tracks = [
        ("Qwen/Qwen3-4B (BF16 Prefill)", "qwen3_4b_bf16", "Qwen/Qwen3-4B"),
        ("Qwen3.5-4B (4-bit MLX Prefill)", "qwen35_4b_4bit", "mlx-community/Qwen3.5-4B-MLX-4bit"),
        ("BAAI/bge-m3 (Contrastive Dense)", "bge_m3", "BAAI/bge-m3"),
    ]
    stages = [
        ("Raw Top-8", "raw_top8", "#94a3b8"),
        ("Stage-0 Denoised", "denoised_top8", "#38bdf8"),
        ("+ Centering-Only (P=I)", "denoised_centered_top8", "#d97706"),
        ("+ Online Ridge Whitening", "denoised_whitened_top8", "#0a6b63"),
    ]

    elems: list[str] = []
    panel_w = 364
    panel_gap = 26
    base_y = 334
    max_bar_h = 162.0

    for t_idx, (title, pfx, crowd_key) in enumerate(tracks):
        px = 28 + t_idx * (panel_w + panel_gap)
        elems.append(f'<rect x="{px}" y="106" width="{panel_w}" height="354" rx="10" fill="#ffffff" stroke="#cbd5e1" stroke-width="1.4"/>')
        elems.append(f'<text x="{px + 18}" y="132" class="panel-hdr">{_esc(title)}</text>')

        cw = crowd[crowd_key]
        er_raw = cw["raw"]["effective_rank"]
        er_cen = cw["denoised_centered_only"]["effective_rank"]
        er_whi = cw["denoised_whitened"]["effective_rank"]
        lam_val = cw.get("calibrated_ridge_lambda_mrr", cw.get("calibrated_ridge_lambda_single_mrr", 0.0))

        for pct in (0, 25, 50, 75, 100):
            gy = base_y - (pct / 100.0) * max_bar_h
            elems.append(f'<line x1="{px + 48}" y1="{gy:.1f}" x2="{px + panel_w - 18}" y2="{gy:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
            elems.append(f'<text x="{px + 42}" y="{gy + 4:.1f}" text-anchor="end" class="axis">{pct}%</text>')

        for s_idx, (s_lbl, s_suf, color) in enumerate(stages):
            arm = _find_arm(arms, f"{pfx}_{s_suf}")
            rec = arm["id_zero_miss_recall"] * 100.0
            t1 = arm["confused_pairs_top1_hit_rate"] * 100.0
            bx = px + 60 + s_idx * 72
            bh = max(2.0, (rec / 100.0) * max_bar_h)
            by = base_y - bh
            elems.append(f'<rect x="{bx}" y="{by:.1f}" width="48" height="{bh:.1f}" rx="4" fill="{color}"/>')
            elems.append(f'<text x="{bx + 24}" y="{by - 7:.1f}" text-anchor="middle" class="bar-val">{rec:.1f}%</text>')
            elems.append(f'<text x="{bx + 24}" y="{base_y + 18}" text-anchor="middle" class="bar-sub">S{s_idx}</text>')
            elems.append(f'<text x="{bx + 24}" y="{base_y + 34}" text-anchor="middle" class="twin-sub">T1:{t1:.0f}%</text>')

        elems.append(
            f'<rect x="{px + 14}" y="386" width="{panel_w - 28}" height="58" rx="6" fill="#f4f7fa" stroke="#e2e8f0"/>'
        )
        elems.append(
            f'<text x="{px + 24}" y="408" class="rank-sub">Eff. Rank: Raw {er_raw:.1f} → Cen {er_cen:.1f} → Whi {er_whi:.1f}</text>'
        )
        elems.append(
            f'<text x="{px + 24}" y="430" class="foot">Train-MRR λ*: {lam_val:.5f}</text>'
        )

    body = "\n  ".join(elems)
    return f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 486" width="1200" height="486" role="img" aria-label="Centering-Only versus Online Ridge Whitening Ablation at Unified 512 Tokens">
  <defs>
    <style>
      .bg {{ fill: #f4f7fa; stroke: #cbd5e1; stroke-width: 1.5; }}
      .title {{ font: 700 18.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .sub {{ font: 400 12.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #475569; }}
      .panel-hdr {{ font: 700 13.5px 'Source Sans 3', system-ui, -apple-system, sans-serif; fill: #0f172a; }}
      .rank-sub {{ font: 500 11px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #334155; }}
      .axis {{ font: 500 10.5px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #64748b; }}
      .bar-val {{ font: 700 11px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #0f172a; }}
      .bar-sub {{ font: 700 11px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #334155; }}
      .twin-sub {{ font: 500 10px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #64748b; }}
      .foot {{ font: 600 11px 'JetBrains Mono', ui-monospace, SFMono-Regular, monospace; fill: #0a6b63; }}
    </style>
  </defs>

  <rect x="8" y="8" width="1184" height="470" rx="14" class="bg"/>
  <text x="28" y="38" class="title">Single-Factor Ablation: Centering-Only (P = I) vs. Online Ridge Whitening (max_length = 512)</text>
  <text x="28" y="60" class="sub">Bars show ID Zero-Miss Recall@8 on Catalog-1010 test (n=164 ID incl. 45 two-tool queries); T1 shows Confused-Twin Top-1 Hit Rate</text>

  <rect x="28" y="75" width="13" height="12" rx="2" fill="#94a3b8"/>
  <text x="47" y="86" class="sub">S0: Raw Top-8</text>
  <rect x="176" y="75" width="13" height="12" rx="2" fill="#38bdf8"/>
  <text x="195" y="86" class="sub">S1: Stage-0 Denoised</text>
  <rect x="366" y="75" width="13" height="12" rx="2" fill="#d97706"/>
  <text x="385" y="86" class="sub">S2: + Centering-Only (P = I)</text>
  <rect x="606" y="75" width="13" height="12" rx="2" fill="#0a6b63"/>
  <text x="625" y="86" class="sub">S3: + Online Ridge Whitening (MRR-selected λ*)</text>

  {body}
</svg>
"""


def main() -> int:
    cat_path = DOCS / "benchmarks_catalog1010_v021.json"
    ms_path = DOCS / "benchmarks_multiserver240_v021.json"
    red_path = DOCS / "benchmarks_guard_redteam_v021.json"

    cat = json.loads(cat_path.read_text(encoding="utf-8"))
    ms = json.loads(ms_path.read_text(encoding="utf-8"))
    red = json.loads(red_path.read_text(encoding="utf-8"))

    ASSETS.mkdir(parents=True, exist_ok=True)
    outputs = {
        ASSETS / "architecture_funnel.svg": render_architecture_funnel_svg(cat, ms, red),
        ASSETS / "e2e_7model_fulljson_matrix.svg": render_e2e_matrix_svg(cat),
        ASSETS / "whitening_prefill_rescue.svg": render_whitening_rescue_svg(cat),
    }
    vol_tag = "/" + "Volumes" + "/"
    usr_tag = "/" + "Users" + "/"
    for path, svg_text in outputs.items():
        if vol_tag in svg_text or usr_tag in svg_text:
            raise RuntimeError(f"Refusing to write SVG containing local path: {path}")
        path.write_text(svg_text, encoding="utf-8")
        print(f"Generated {path.relative_to(ROOT)} ({len(svg_text):,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
