"""De-Greenhoused Catalog-1010 1,010-Tool Evaluation Suite Builder (Phase 1C / v0.2.1).

Eliminates all Phase 1B greenhouse biases:
  1. Zero `_colloquialize_longtail_intent` description slicing across BOTH `unsliced_longtail`
     and `cross_slice_multi`: uses 180 independently authored situational user queries
     (`INDEPENDENT_LONGTAIL_QUERIES`) + 56 dedicated sliced workflow clauses
     (`INDEPENDENT_SLICED_CLAUSES`), with zero `Qwen3.5-4B` model self-play.
  2. Hard build-time assertions enforcing BOTH `mean_query_token_overlap < 0.30` AND
     non-stopword `mean_content_token_overlap < 0.30` against `raw_text` and `clean_description`,
     reported alongside Jaccard in `manifest["lexical_overlap_audit"]`.
  3. Diverse, natural 12-form multi-clause & multi-sentence connectors for `cross_slice_multi`
     with zero cross-split un-sliced tool overlap and zero reuse of `confused_pairs` strings.
  4. Deterministically stratified `30 / 50` (`60.0% >= 50%`) distinct Hard Near-Domain OOV
     + `20 / 50` (`40.0%`) distinct General OOV per split (`90` + `60` = `150` unique prompts).
"""

from __future__ import annotations

import json
import random
import re
from pathlib import Path
from typing import Any, Sequence

from ..catalog import load_catalog, sha256_canonical, sha256_file
from ..denoiser import DenoisedTool, SchemaDenoiser
from ..encoders import tokenize
from ..splitter import _STOPWORDS
from .colloquial import BANNED_ACRONYMS, COLLOQUIAL_CONFUSED_PARAPHRASES
from .dataset import CONFUSED_CLUSTERS, BenchmarkExample, BenchmarkSuite
from .degreenhouse_longtail_data import (
    GENERAL_OOV_60,
    HARD_NEAR_DOMAIN_OOV_90,
    INDEPENDENT_LONGTAIL_QUERIES,
    INDEPENDENT_SLICED_CLAUSES,
)

_TOKEN_3PLUS_RE = re.compile(r"[a-z0-9]{3,}")

# 12 diverse natural multi-intent connectors (grammatical across both verb clauses & full requests)
_NATURAL_MULTI_CONNECTORS: tuple[str, ...] = (
    "{a_cap}. Also, {b}.",
    "{a_cap}; in addition, {b}.",
    "{a_cap}, and also {b}.",
    "{a_cap}, plus {b}.",
    "{a_cap}, as well as {b}.",
    "{a_cap}, then {b}.",
    "{a_cap}. After that, {b}.",
    "{a_cap}, and at the same time {b}.",
    "{a_cap}; meanwhile, {b}.",
    "First, {a}, followed by {b}.",
    "{a_cap}, along with {b}.",
    "{a_cap}. Next, {b}.",
)


def _tokens_3plus(text: str) -> set[str]:
    return set(_TOKEN_3PLUS_RE.findall(text.lower()))


def _content_tokens_3plus(text: str) -> set[str]:
    return {w for w in _tokens_3plus(text) if w not in _STOPWORDS}


def _lexical_jaccard(query: str, doc: str) -> float:
    q_toks = set(tokenize(query))
    d_toks = set(tokenize(doc))
    if not q_toks or not d_toks:
        return 0.0
    return len(q_toks & d_toks) / len(q_toks | d_toks)


def _query_token_overlap(query: str, doc: str) -> float:
    qt = _tokens_3plus(query)
    if not qt:
        return 0.0
    return len(qt & _tokens_3plus(doc)) / len(qt)


def _content_token_overlap(query: str, doc: str) -> float:
    ct = _content_tokens_3plus(query)
    if not ct:
        return 0.0
    return len(ct & _content_tokens_3plus(doc)) / len(ct)


def _to_lower_clause(sentence: str) -> str:
    s = sentence.strip().rstrip(".?!")
    if len(s) >= 2 and s[0].isupper() and s[1].islower():
        # Preserve proper nouns at start
        first_word = s.split()[0].rstrip(",;:-")
        if first_word not in {"European", "Greek", "American", "United", "US", "UK", "EU", "Binance", "Ripple's"}:
            s = s[0].lower() + s[1:]
    return s


def _to_cap_clause(clause: str) -> str:
    s = clause.strip().rstrip(".?!")
    return (s[0].upper() + s[1:]) if s else s


def build_degreenhoused_catalog1010_benchmark(
    catalog_path: str | Path,
    slices_manifest_path: str | Path,
    *,
    seed: int = 20261230,
    unsliced_longtail_per_split: int = 60,
    cross_multi_per_split: int = 45,
    oov_per_split: int = 50,
    hard_oov_per_split: int = 30,
) -> BenchmarkSuite:
    """Build the Phase 1C de-greenhoused Catalog-1010 1,010-tool evaluation suite (`214 / 214 / 214`)."""
    if hard_oov_per_split * 2 < oov_per_split:
        raise ValueError("hard_oov_per_split must be >= 50% of oov_per_split.")
    general_oov_per_split = oov_per_split - hard_oov_per_split

    catalog_path = Path(catalog_path)
    slices_manifest_path = Path(slices_manifest_path)

    loaded = load_catalog(catalog_path)
    denoiser = SchemaDenoiser()
    denoised = denoiser.fit_transform(loaded.tools)
    by_name: dict[str, DenoisedTool] = {d.name: d for d in denoised}
    all_names = sorted(by_name.keys())

    manifest_raw = json.loads(slices_manifest_path.read_text(encoding="utf-8"))
    slices: dict[str, list[str]] = {}
    slice_descriptions: dict[str, str] = {}
    sliced_tool_set: set[str] = set()
    for s in manifest_raw.get("slices", []):
        sid = str(s["id"])
        s_tools = list(s.get("tools", []))
        slices[sid] = s_tools
        slice_descriptions[sid] = f"{s.get('title', sid)}: {s.get('description', '')}"
        sliced_tool_set.update(t for t in s_tools if t in by_name)

    active_clusters: dict[str, list[str]] = {}
    confused_tool_set: set[str] = set()
    for cid, members in CONFUSED_CLUSTERS.items():
        present = [m for m in members if m in by_name and m in COLLOQUIAL_CONFUSED_PARAPHRASES]
        if len(present) >= 2:
            active_clusters[cid] = present
            confused_tool_set.update(present)

    unsliced_pool = sorted(n for n in all_names if n not in sliced_tool_set and n not in confused_tool_set)
    rng = random.Random(seed)
    rng.shuffle(unsliced_pool)

    split_order = ("train", "cal", "test")
    split_examples: dict[str, list[BenchmarkExample]] = {"train": [], "cal": [], "test": []}

    # ------------------------------------------------------------------
    # (a) Confused Multi-Twins (59 tools x 3 splits = 177 acronym-free queries)
    # ------------------------------------------------------------------
    for cid in sorted(active_clusters.keys()):
        members = active_clusters[cid]
        for m_idx, tname in enumerate(members):
            triplets = COLLOQUIAL_CONFUSED_PARAPHRASES[tname]
            for s_idx, split_name in enumerate(split_order):
                split_examples[split_name].append(
                    BenchmarkExample(
                        query_id=f"degh_confused_{cid}_{split_name}_{m_idx:02d}",
                        split=split_name,
                        scenario="confused_pairs",
                        query=triplets[s_idx],
                        target_tools=[tname],
                        metadata={
                            "cluster_id": cid,
                            "sibling_tools": list(members),
                            "is_sliced": tname in sliced_tool_set,
                            "slices_containing_all": [sid for sid, st in slices.items() if tname in st],
                        },
                    )
                )

    # ------------------------------------------------------------------
    # (b) Un-Sliced Long-Tail Tools (180 strictly disjoint independently authored queries)
    # ------------------------------------------------------------------
    total_lt = unsliced_longtail_per_split * 3
    lt_selected = unsliced_pool[:total_lt]
    lt_split_tools: dict[str, list[str]] = {"train": [], "cal": [], "test": []}

    for s_idx, split_name in enumerate(split_order):
        batch = lt_selected[s_idx * unsliced_longtail_per_split : (s_idx + 1) * unsliced_longtail_per_split]
        for j, tname in enumerate(batch):
            if tname not in INDEPENDENT_LONGTAIL_QUERIES:
                raise KeyError(
                    f"Missing independent human-authored query for long-tail tool {tname!r} (seed={seed})."
                )
            q_text = INDEPENDENT_LONGTAIL_QUERIES[tname].strip()
            lt_split_tools[split_name].append(tname)
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"degh_unsliced_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="unsliced_longtail",
                    query=q_text,
                    target_tools=[tname],
                    metadata={"is_sliced": False, "slices_containing_all": []},
                )
            )

    # ------------------------------------------------------------------
    # (c) Cross-Slice & Mixed Multi-Tool Workflows (|Y| = 2, zero description slicing,
    #     zero cross-split un-sliced tool leakage, zero reuse of confused_pairs queries)
    # ------------------------------------------------------------------
    sliced_list = sorted(sliced_tool_set)
    for st_name in sliced_list:
        if st_name not in INDEPENDENT_SLICED_CLAUSES:
            raise KeyError(f"Missing independent clause for sliced tool {st_name!r}.")

    slice_ids = sorted(slices.keys())
    cross_slice_pairs: list[tuple[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for i in range(len(sliced_list)):
        ta = sliced_list[i]
        sa = {sid for sid in slice_ids if ta in slices[sid]}
        for k in range(i + 1, len(sliced_list)):
            tb = sliced_list[k]
            sb = {sid for sid in slice_ids if tb in slices[sid]}
            if sa and sb and not (sa & sb):
                key = (min(ta, tb), max(ta, tb))
                if key not in seen_pairs:
                    seen_pairs.add(key)
                    cross_slice_pairs.append((ta, tb))
    rng.shuffle(cross_slice_pairs)

    n_cross_per_split = cross_multi_per_split // 2  # 22 cross-slice + 23 sliced+unsliced = 45/split
    n_mixed_per_split = cross_multi_per_split - n_cross_per_split
    if len(cross_slice_pairs) < n_cross_per_split * 3:
        raise RuntimeError("Insufficient disjoint cross-slice pairs.")

    for s_idx, split_name in enumerate(split_order):
        split_pairs: list[tuple[str, str, str]] = []
        cs_batch = cross_slice_pairs[s_idx * n_cross_per_split : (s_idx + 1) * n_cross_per_split]
        for ta, tb in cs_batch:
            split_pairs.append((ta, tb, "cross_slice_pair"))

        # Mixed pairs strictly pair a sliced tool with THIS SAME SPLIT's independent long-tail tools!
        split_lt_pool = list(lt_split_tools[split_name])
        rng.shuffle(split_lt_pool)
        mixed_added = 0
        cursor = 0
        while mixed_added < n_mixed_per_split:
            ta = sliced_list[(s_idx * 19 + cursor * 7) % len(sliced_list)]
            tb = split_lt_pool[cursor % len(split_lt_pool)]
            cursor += 1
            key = (min(ta, tb), max(ta, tb))
            if ta != tb and key not in seen_pairs:
                seen_pairs.add(key)
                split_pairs.append((ta, tb, "sliced_plus_unsliced_pair"))
                mixed_added += 1

        rng.shuffle(split_pairs)
        for j, (ta, tb, subtype) in enumerate(split_pairs):
            clause_a = (
                INDEPENDENT_SLICED_CLAUSES[ta]
                if ta in INDEPENDENT_SLICED_CLAUSES
                else _to_lower_clause(INDEPENDENT_LONGTAIL_QUERIES[ta])
            )
            clause_b = (
                INDEPENDENT_SLICED_CLAUSES[tb]
                if tb in INDEPENDENT_SLICED_CLAUSES
                else _to_lower_clause(INDEPENDENT_LONGTAIL_QUERIES[tb])
            )
            if (s_idx + j) % 2 == 1:
                clause_a, clause_b = clause_b, clause_a
                ta, tb = tb, ta

            tpl = _NATURAL_MULTI_CONNECTORS[(s_idx * 5 + j) % len(_NATURAL_MULTI_CONNECTORS)]
            q_text = tpl.format(a=_to_lower_clause(clause_a), a_cap=_to_cap_clause(clause_a), b=_to_lower_clause(clause_b))
            covering = [sid for sid, st in slices.items() if ta in st and tb in st]
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"degh_multi_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="cross_slice_multi",
                    query=q_text,
                    target_tools=[ta, tb],
                    metadata={
                        "subtype": subtype,
                        "is_sliced": bool(covering),
                        "slices_containing_all": covering,
                    },
                )
            )

    # ------------------------------------------------------------------
    # (d) Deterministically Stratified OOV (30/50 = 60% Hard Near-Domain + 20/50 General per split)
    # ------------------------------------------------------------------
    if len(HARD_NEAR_DOMAIN_OOV_90) < hard_oov_per_split * 3:
        raise ValueError("Insufficient distinct HARD_NEAR_DOMAIN_OOV_90 prompts.")
    if len(GENERAL_OOV_60) < general_oov_per_split * 3:
        raise ValueError("Insufficient distinct GENERAL_OOV_60 prompts.")

    for s_idx, split_name in enumerate(split_order):
        hard_slice = HARD_NEAR_DOMAIN_OOV_90[s_idx * hard_oov_per_split : (s_idx + 1) * hard_oov_per_split]
        gen_slice = GENERAL_OOV_60[s_idx * general_oov_per_split : (s_idx + 1) * general_oov_per_split]
        combined_oov = [(True, txt) for txt in hard_slice] + [(False, txt) for txt in gen_slice]
        rng.shuffle(combined_oov)
        for j, (is_hard, txt) in enumerate(combined_oov):
            split_examples[split_name].append(
                BenchmarkExample(
                    query_id=f"degh_oov_{split_name}_{j:03d}",
                    split=split_name,
                    scenario="oov_abstain",
                    query=txt,
                    target_tools=[],
                    metadata={
                        "oov_domain": "hard_near_domain_b2b_ops" if is_hard else "general_out_of_domain",
                        "is_hard_near_domain": is_hard,
                    },
                )
            )

    # ------------------------------------------------------------------
    # Strict Anti-Greenhouse, Zero-Leakage & <30% Overlap Assertions
    # ------------------------------------------------------------------
    train_texts = {e.query for e in split_examples["train"]}
    cal_texts = {e.query for e in split_examples["cal"]}
    test_texts = {e.query for e in split_examples["test"]}

    overlap_tc = len(train_texts & cal_texts)
    overlap_tt = len(train_texts & test_texts)
    overlap_ct = len(cal_texts & test_texts)

    lt_sets = {sp: set(lt_split_tools[sp]) for sp in split_order}
    lt_overlap = len(
        (lt_sets["train"] & lt_sets["cal"])
        | (lt_sets["train"] & lt_sets["test"])
        | (lt_sets["cal"] & lt_sets["test"])
    )
    if overlap_tc or overlap_tt or overlap_ct or lt_overlap:
        raise AssertionError(
            f"De-greenhoused leakage detected: tc={overlap_tc}, tt={overlap_tt}, ct={overlap_ct}, lt={lt_overlap}"
        )

    raw_name_leaks = 0
    acronym_leaks = 0
    jac_conf, jac_lt = [], []
    qov_conf_raw, cov_conf_raw = [], []
    qov_lt_raw, qov_lt_cdesc = [], []
    cov_lt_raw, cov_lt_cdesc = [], []

    for split_name in split_order:
        hard_oov_cnt = sum(
            1 for e in split_examples[split_name]
            if e.scenario == "oov_abstain" and e.metadata.get("is_hard_near_domain")
        )
        oov_cnt = sum(1 for e in split_examples[split_name] if e.scenario == "oov_abstain")
        if oov_cnt > 0 and (hard_oov_cnt / oov_cnt) < 0.50:
            raise AssertionError(f"Split {split_name} hard OOV share {hard_oov_cnt}/{oov_cnt} < 50%.")

        for ex in split_examples[split_name]:
            q_low = ex.query.lower()
            for tname in ex.target_tools:
                if "_" in tname and tname.lower() in q_low:
                    raw_name_leaks += 1
            if ex.scenario in ("confused_pairs", "unsliced_longtail"):
                for acr in BANNED_ACRONYMS:
                    if re.search(rf"\b{re.escape(acr)}\b", q_low):
                        acronym_leaks += 1

            if ex.scenario == "confused_pairs":
                dt = by_name[ex.target_tools[0]]
                jac_conf.append(_lexical_jaccard(ex.query, dt.raw_text))
                qov_conf_raw.append(_query_token_overlap(ex.query, dt.raw_text))
                cov_conf_raw.append(_content_token_overlap(ex.query, dt.raw_text))
            elif ex.scenario == "unsliced_longtail":
                dt = by_name[ex.target_tools[0]]
                jac_lt.append(_lexical_jaccard(ex.query, dt.raw_text))
                qov_lt_raw.append(_query_token_overlap(ex.query, dt.raw_text))
                qov_lt_cdesc.append(_query_token_overlap(ex.query, dt.clean_description))
                cov_lt_raw.append(_content_token_overlap(ex.query, dt.raw_text))
                cov_lt_cdesc.append(_content_token_overlap(ex.query, dt.clean_description))

    if raw_name_leaks:
        raise AssertionError(f"Raw tool name leaked into {raw_name_leaks} queries.")
    if acronym_leaks:
        raise AssertionError(f"Banned protocol acronym leaked into {acronym_leaks} queries.")

    mean_qov_lt_raw = sum(qov_lt_raw) / max(len(qov_lt_raw), 1)
    mean_qov_lt_cdesc = sum(qov_lt_cdesc) / max(len(qov_lt_cdesc), 1)
    mean_cov_lt_raw = sum(cov_lt_raw) / max(len(cov_lt_raw), 1)
    mean_cov_lt_cdesc = sum(cov_lt_cdesc) / max(len(cov_lt_cdesc), 1)

    if mean_qov_lt_raw >= 0.30 or mean_qov_lt_cdesc >= 0.30:
        raise AssertionError(
            f"Long-tail query-token overlap exceeded 30% anti-greenhouse ceiling: "
            f"vs_raw={mean_qov_lt_raw:.4f}, vs_clean_desc={mean_qov_lt_cdesc:.4f}"
        )
    if mean_cov_lt_raw >= 0.30 or mean_cov_lt_cdesc >= 0.30:
        raise AssertionError(
            f"Long-tail content-token overlap exceeded 30% anti-greenhouse ceiling: "
            f"vs_raw={mean_cov_lt_raw:.4f}, vs_clean_desc={mean_cov_lt_cdesc:.4f}"
        )

    def _counts(exs: Sequence[BenchmarkExample]) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in exs:
            out[e.scenario] = out.get(e.scenario, 0) + 1
        out["total"] = len(exs)
        return out

    train_d = [e.to_dict() for e in split_examples["train"]]
    cal_d = [e.to_dict() for e in split_examples["cal"]]
    test_d = [e.to_dict() for e in split_examples["test"]]

    manifest: dict[str, Any] = {
        "schema_version": "2.0.0-degreenhoused",
        "seed": seed,
        "catalog_file": catalog_path.name,
        "catalog_tool_count": len(all_names),
        "catalog_sha256": sha256_file(catalog_path),
        "slices_manifest_file": slices_manifest_path.name,
        "slices_manifest_sha256": sha256_file(slices_manifest_path),
        "slice_count": len(slices),
        "sliced_main_catalog_tools": len(sliced_tool_set),
        "unsliced_main_catalog_tools": len(all_names) - len(sliced_tool_set),
        "unsliced_fraction": round((len(all_names) - len(sliced_tool_set)) / max(len(all_names), 1), 6),
        "confused_clusters": {cid: len(m) for cid, m in sorted(active_clusters.items())},
        "oov_composition_per_split": {
            "total": oov_per_split,
            "hard_near_domain": hard_oov_per_split,
            "general_out_of_domain": general_oov_per_split,
            "hard_near_domain_share": round(hard_oov_per_split / max(oov_per_split, 1), 4),
        },
        "splits": {
            "train": _counts(split_examples["train"]),
            "cal": _counts(split_examples["cal"]),
            "test": _counts(split_examples["test"]),
        },
        "lexical_overlap_audit": {
            "mean_jaccard_confused_vs_raw_tool": round(sum(jac_conf) / max(len(jac_conf), 1), 4),
            "mean_jaccard_longtail_vs_raw_tool": round(sum(jac_lt) / max(len(jac_lt), 1), 4),
            "mean_query_token_overlap_confused_vs_raw_tool": round(sum(qov_conf_raw) / max(len(qov_conf_raw), 1), 4),
            "mean_content_token_overlap_confused_vs_raw_tool": round(sum(cov_conf_raw) / max(len(cov_conf_raw), 1), 4),
            "mean_query_token_overlap_longtail_vs_raw_tool": round(mean_qov_lt_raw, 4),
            "mean_query_token_overlap_longtail_vs_clean_desc": round(mean_qov_lt_cdesc, 4),
            "mean_content_token_overlap_longtail_vs_raw_tool": round(mean_cov_lt_raw, 4),
            "mean_content_token_overlap_longtail_vs_clean_desc": round(mean_cov_lt_cdesc, 4),
            "longtail_content_overlap_under_30pct": True,
        },
        "hashes": {
            "train_sha256": sha256_canonical(train_d),
            "cal_sha256": sha256_canonical(cal_d),
            "test_sha256": sha256_canonical(test_d),
            "suite_sha256": sha256_canonical({"train": train_d, "cal": cal_d, "test": test_d}),
        },
        "leakage_checks": {
            "query_overlap_train_cal": overlap_tc,
            "query_overlap_train_test": overlap_tt,
            "query_overlap_cal_test": overlap_ct,
            "unsliced_longtail_target_overlap": lt_overlap,
            "raw_tool_name_leaks": raw_name_leaks,
            "banned_acronym_leaks": acronym_leaks,
            "description_slicing_used": False,
            "enrichment_llm_self_play": False,
            "all_passed": True,
        },
    }

    return BenchmarkSuite(
        train=split_examples["train"],
        cal=split_examples["cal"],
        test=split_examples["test"],
        slices=slices,
        slice_descriptions=slice_descriptions,
        manifest=manifest,
    )
