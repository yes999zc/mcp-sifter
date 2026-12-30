"""End-to-end `SifterRouter`: Stage-0 Denoising + Multi-View MaxSim + Whitening + Reranker + Clause Splitter + Conformal Gate."""

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import numpy as np

from .conformal import ConformalPruner
from .denoiser import DenoisedTool, SchemaDenoiser
from .encoders import BM25Scorer, BaseEncoder, TfidfSvdEncoder
from .enrichment import EnrichmentCache
from .splitter import MultiClauseSplitter
from .whitening import OnlineRidgeWhitener


class Stage15RerankerProtocol(Protocol):
    """Protocol for optional Stage-1.5 cross-encoder rerankers (e.g. `BgeRerankerV2M3`)."""

    pool_top_m: int

    def rerank_stage1_matrix(
        self,
        queries: Sequence[str],
        stage1_scores: np.ndarray,
        tool_texts: Sequence[str],
        *,
        pool_top_m: int | None = None,
    ) -> np.ndarray: ...


@dataclass(frozen=True)
class RouteResult:
    """Routing decision for a single or multi-clause user/agent query."""

    query: str
    tools: list[dict[str, Any]]
    tool_names: list[str]
    scores: list[float]
    abstained: bool
    reason: str
    latency_ms: float
    catalog_size: int
    top1_score: float
    clauses: list[str] = field(default_factory=list)


class SifterRouter:
    """Zero-training 3-stage MCP tool router with multi-view MaxSim, reranking, and clause splitting."""

    def __init__(
        self,
        *,
        encoder: BaseEncoder | None = None,
        svd_dim: int = 256,
        use_denoiser: bool = True,
        use_whitening: bool = True,
        center_only: bool = False,
        ridge_lambda: float | None = None,
        shrinkage_scale: float = 1.0,
        bm25_weight: float = 0.0,
        enrichment_cache: EnrichmentCache | None = None,
        reranker: Stage15RerankerProtocol | None = None,
        rerank_top_m: int = 20,
        split_multi_clause: bool = False,
        splitter: MultiClauseSplitter | None = None,
        alpha: float = 0.05,
        alpha_oov: float = 0.05,
        score_mode: str | None = None,
        oov_mode: str | None = None,
        stratify_by_spread: bool = False,
        default_top_k: int = 8,
        max_candidates: int | None = None,
        strip_non_routing_on_output: bool = False,
    ) -> None:
        self.encoder: BaseEncoder = encoder if encoder is not None else TfidfSvdEncoder(n_components=svd_dim)
        self.use_denoiser = bool(use_denoiser)
        self.use_whitening = bool(use_whitening)
        self.center_only = bool(center_only)
        self.ridge_lambda = ridge_lambda
        self.shrinkage_scale = float(shrinkage_scale)
        self.bm25_weight = float(bm25_weight)
        self.enrichment_cache = enrichment_cache
        self.reranker = reranker
        self.rerank_top_m = int(rerank_top_m)
        self.split_multi_clause = bool(split_multi_clause)
        self.splitter = splitter if splitter is not None else MultiClauseSplitter()
        self.default_top_k = int(default_top_k)
        self.strip_non_routing_on_output = bool(strip_non_routing_on_output)

        # When Stage-1.5 cross-encoder reranker is active, default to parameter-free log-odds margin + peak OOV gate
        resolved_score_mode = score_mode if score_mode is not None else ("margin" if reranker is not None else "neg_z")
        resolved_oov_mode = oov_mode if oov_mode is not None else ("max_score" if reranker is not None else "hybrid_z_max")

        self.denoiser = SchemaDenoiser()
        self.whitener = OnlineRidgeWhitener(
            ridge_lambda=ridge_lambda,
            shrinkage_scale=shrinkage_scale,
            center_only=center_only,
        )
        self.pruner = ConformalPruner(
            alpha=alpha,
            alpha_oov=alpha_oov,
            score_mode=resolved_score_mode,
            oov_mode=resolved_oov_mode,
            stratify_by_spread=stratify_by_spread,
            max_candidates=max_candidates,
        )
        self._bm25: BM25Scorer | None = None

        self.denoised_tools_: list[DenoisedTool] = []
        self._canonical_denoised_by_name: dict[str, DenoisedTool] = {}
        self.name_to_idx_: dict[str, int] = {}
        self.doc_embeddings_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.view_embeddings_: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self.view_tool_idxs_: np.ndarray = np.empty(0, dtype=np.int64)
        self._has_multi_view: bool = False
        self._indexed = False

    @property
    def is_indexed(self) -> bool:
        return self._indexed

    def _phrases_for_tool(self, dt: DenoisedTool) -> list[str]:
        """Resolve verified enrichment phrases for `dt`, remaining consistent when `use_denoiser=False`."""
        if self.enrichment_cache is None:
            return []
        phrases = self.enrichment_cache.phrases_for(dt, verify_hash=True)
        if phrases:
            return phrases
        if not self.use_denoiser:
            canon_dt = self._canonical_denoised_by_name.get(dt.name)
            if canon_dt is not None:
                phrases = self.enrichment_cache.phrases_for(canon_dt, verify_hash=True)
                if phrases:
                    return phrases
        return []

    def _tool_texts(self, denoised: Sequence[DenoisedTool]) -> list[str]:
        if self.use_denoiser:
            return [d.routing_text for d in denoised]
        return [d.raw_text for d in denoised]

    def _bm25_texts(self, denoised: Sequence[DenoisedTool]) -> list[str]:
        base = self._tool_texts(denoised)
        if self.enrichment_cache is None:
            return base
        enriched_docs: list[str] = []
        for dt, btxt in zip(denoised, base):
            phrases = self._phrases_for_tool(dt)
            enriched_docs.append(f"{btxt} {' '.join(phrases)}" if phrases else btxt)
        return enriched_docs

    def _reranker_texts(self, denoised: Sequence[DenoisedTool]) -> list[str]:
        base = self._tool_texts(denoised)
        if self.enrichment_cache is None:
            return base
        out: list[str] = []
        for dt, btxt in zip(denoised, base):
            phrases = self._phrases_for_tool(dt)
            out.append(f"{btxt}\nUser intents: {' | '.join(phrases)}" if phrases else btxt)
        return out

    def index(
        self,
        tools: Sequence[Mapping[str, Any]],
        *,
        train_queries: Sequence[str] | None = None,
        train_target_names: Sequence[Sequence[str]] | None = None,
    ) -> "SifterRouter":
        """Index an MCP tool catalog (Stage-0 denoise -> multi-view encode -> ridge whiten)."""
        if not tools:
            raise ValueError("Cannot index an empty tool catalog.")

        if self.use_denoiser:
            self.denoised_tools_ = self.denoiser.fit_transform(tools)
            self._canonical_denoised_by_name = {d.name: d for d in self.denoised_tools_}
        else:
            noop = SchemaDenoiser(
                boilerplate_min_fraction=2.0,
                prefix_min_fraction=2.0,
                title_prefix_min_fraction=2.0,
            )
            self.denoised_tools_ = noop.fit_transform(tools)
            if self.enrichment_cache is not None:
                canon_list = self.denoiser.fit_transform(tools)
                self._canonical_denoised_by_name = {d.name: d for d in canon_list}
            else:
                self._canonical_denoised_by_name = {}

        self.name_to_idx_ = {d.name: i for i, d in enumerate(self.denoised_tools_)}
        primary_texts = self._tool_texts(self.denoised_tools_)

        # Fit corpus vocabulary (no-op for neural encoders) on primary + optional enriched views
        all_view_texts: list[str] = []
        view_owner_idxs: list[int] = []
        has_extra = False
        matched_cache_tools = 0
        hash_mismatch_tools = 0
        for i, (dt, ptxt) in enumerate(zip(self.denoised_tools_, primary_texts)):
            all_view_texts.append(ptxt)
            view_owner_idxs.append(i)
            if self.enrichment_cache is not None:
                phrases = self._phrases_for_tool(dt)
                if phrases:
                    matched_cache_tools += 1
                    for ph in phrases:
                        all_view_texts.append(ph)
                        view_owner_idxs.append(i)
                        has_extra = True
                elif dt.name in self.enrichment_cache.entries:
                    hash_mismatch_tools += 1

        if self.enrichment_cache is not None and len(self.enrichment_cache.entries) > 0:
            if matched_cache_tools == 0 or hash_mismatch_tools > 0:
                print(
                    f"Warning: EnrichmentCache matched {matched_cache_tools}/{len(self.denoised_tools_)} tools "
                    f"({hash_mismatch_tools} schema SHA-256 mismatches skipped). "
                    "Re-run 'mcp-sifter index --enrich --force' if catalog schemas changed.",
                    file=sys.stderr,
                )

        self.encoder.fit(all_view_texts if has_extra else primary_texts)
        if has_extra:
            encoded_views = self.encoder.encode_documents(all_view_texts)
            self.view_embeddings_ = encoded_views
            self.view_tool_idxs_ = np.asarray(view_owner_idxs, dtype=np.int64)
            # Extract primary view (first view per tool) for exact O(d^2) Sherman-Morrison covariance
            primary_pos = [pos for pos, idx in enumerate(view_owner_idxs) if pos == 0 or view_owner_idxs[pos - 1] != idx]
            self.doc_embeddings_ = encoded_views[primary_pos]
            self._has_multi_view = True
        else:
            self.doc_embeddings_ = self.encoder.encode_documents(primary_texts)
            self.view_embeddings_ = self.doc_embeddings_
            self.view_tool_idxs_ = np.arange(len(primary_texts), dtype=np.int64)
            self._has_multi_view = False

        if (self.use_whitening or self.center_only) and len(self.denoised_tools_) >= 2:
            if (
                not self.center_only
                and self.ridge_lambda is None
                and train_queries
                and train_target_names
            ):
                q_tr = self.encoder.encode_queries(train_queries)
                tr_sets = [[self.name_to_idx_[n] for n in names if n in self.name_to_idx_] for names in train_target_names]
                self.whitener = OnlineRidgeWhitener.fit_calibrated(
                    self.doc_embeddings_,
                    q_tr,
                    tr_sets,
                    view_embeddings=self.view_embeddings_ if self._has_multi_view else None,
                    view_tool_idxs=self.view_tool_idxs_ if self._has_multi_view else None,
                )
            else:
                self.whitener = OnlineRidgeWhitener(
                    ridge_lambda=self.ridge_lambda,
                    shrinkage_scale=self.shrinkage_scale,
                    center_only=self.center_only,
                ).fit(self.doc_embeddings_)

        if self.bm25_weight > 0.0:
            self._bm25 = BM25Scorer().fit(self._bm25_texts(self.denoised_tools_))
        else:
            self._bm25 = None

        self._indexed = True
        return self

    def add_tool(self, tool: Mapping[str, Any]) -> None:
        """Incrementally add a tool to the live index using exact O(d^2) Sherman-Morrison update."""
        if not self._indexed:
            raise RuntimeError("Call index() before incremental add_tool().")
        name = str(tool["name"])
        if name in self.name_to_idx_:
            raise ValueError(f"Tool {name!r} already exists in the index.")

        dt = (
            self.denoiser.transform_tool(tool)
            if self.use_denoiser
            else SchemaDenoiser(
                boilerplate_min_fraction=2.0, prefix_min_fraction=2.0, title_prefix_min_fraction=2.0
            ).transform_tool(tool)
        )
        if self.use_denoiser:
            self._canonical_denoised_by_name[name] = dt
        elif self.enrichment_cache is not None:
            self._canonical_denoised_by_name[name] = self.denoiser.transform_tool(tool)
        primary_text = dt.routing_text if self.use_denoiser else dt.raw_text
        extra_phrases = self._phrases_for_tool(dt) if self.enrichment_cache else []
        texts_to_enc = [primary_text, *extra_phrases]
        vecs = self.encoder.encode_documents(texts_to_enc)
        primary_vec = vecs[0]

        new_idx = len(self.denoised_tools_)
        self.name_to_idx_[name] = new_idx
        self.denoised_tools_.append(dt)
        self.doc_embeddings_ = np.vstack([self.doc_embeddings_, primary_vec[None, :]])
        self.view_embeddings_ = np.vstack([self.view_embeddings_, vecs])
        self.view_tool_idxs_ = np.concatenate(
            [self.view_tool_idxs_, np.full(vecs.shape[0], new_idx, dtype=np.int64)]
        )
        if extra_phrases:
            self._has_multi_view = True

        if (self.use_whitening or self.center_only) and len(self.denoised_tools_) >= 2:
            if not self.whitener.is_fitted:
                self.whitener.fit(self.doc_embeddings_)
            else:
                self.whitener.add_vector(primary_vec)
        if self._bm25 is not None:
            self._bm25 = BM25Scorer().fit(self._bm25_texts(self.denoised_tools_))

    def remove_tool(self, name: str) -> None:
        """Incrementally remove a tool from the live index using exact O(d^2) Sherman-Morrison downdate."""
        if not self._indexed:
            raise RuntimeError("Call index() before incremental remove_tool().")
        idx = self.name_to_idx_.get(name)
        if idx is None:
            raise KeyError(f"Tool {name!r} not found in index.")

        vec = self.doc_embeddings_[idx].copy()
        self.denoised_tools_.pop(idx)
        self._canonical_denoised_by_name.pop(name, None)
        self.doc_embeddings_ = np.delete(self.doc_embeddings_, idx, axis=0)

        keep_mask = self.view_tool_idxs_ != idx
        self.view_embeddings_ = self.view_embeddings_[keep_mask]
        rem_idxs = self.view_tool_idxs_[keep_mask].copy()
        rem_idxs[rem_idxs > idx] -= 1
        self.view_tool_idxs_ = rem_idxs
        self._has_multi_view = len(self.view_tool_idxs_) > len(self.denoised_tools_)
        self.name_to_idx_ = {d.name: i for i, d in enumerate(self.denoised_tools_)}

        if (self.use_whitening or self.center_only) and len(self.denoised_tools_) >= 2:
            self.whitener.remove_vector(vec)
        if self._bm25 is not None and self.denoised_tools_:
            self._bm25 = BM25Scorer().fit(self._bm25_texts(self.denoised_tools_))

    def score_stage1(self, queries: Sequence[str]) -> np.ndarray:
        """Compute Stage-1 `(Q, N)` relevance scores (Multi-View MaxSim + Whitening + optional BM25)."""
        if not self._indexed:
            raise RuntimeError("SifterRouter must be indexed before scoring queries.")
        n_tools = len(self.denoised_tools_)
        if not queries:
            return np.empty((0, n_tools), dtype=np.float64)

        q_vecs = self.encoder.encode_queries(queries)
        if (self.use_whitening or self.center_only) and n_tools >= 2:
            if self._has_multi_view:
                dense_scores = self.whitener.score_multi_view(
                    q_vecs, self.view_embeddings_, self.view_tool_idxs_, n_tools
                )
            else:
                dense_scores = self.whitener.score(q_vecs, self.doc_embeddings_)
        else:
            if self._has_multi_view:
                raw_sim = BaseEncoder.cosine_similarity(q_vecs, self.view_embeddings_)
                dense_scores = np.full((len(queries), n_tools), -np.inf, dtype=np.float64)
                np.maximum.at(dense_scores, (slice(None), self.view_tool_idxs_), raw_sim)
            else:
                dense_scores = BaseEncoder.cosine_similarity(q_vecs, self.doc_embeddings_)

        if self._bm25 is not None and self.bm25_weight > 0.0:
            bm25_raw = self._bm25.score_queries(queries)
            bm25_norm = bm25_raw / (bm25_raw + 10.0)
            w = self.bm25_weight
            return (1.0 - w) * dense_scores + w * bm25_norm

        return dense_scores

    def score_queries(self, queries: Sequence[str]) -> np.ndarray:
        """Compute `(Q, N)` relevance scores through Stage 1 (+ Stage 1.5 reranker if configured)."""
        s1 = self.score_stage1(queries)
        if self.reranker is None or not queries:
            return s1
        return self.reranker.rerank_stage1_matrix(
            queries,
            s1,
            self._reranker_texts(self.denoised_tools_),
            pool_top_m=self.rerank_top_m,
        )

    def calibrate(
        self,
        cal_queries: Sequence[str],
        cal_target_names: Sequence[Sequence[str]],
    ) -> "SifterRouter":
        """Fit conformal pruning & OOV abstention quantiles on held-out ID calibration queries."""
        if not self._indexed:
            raise RuntimeError("SifterRouter must be indexed before calibrate().")
        use_queries = list(cal_queries)
        use_targets = list(cal_target_names)
        if self.split_multi_clause:
            atomic_pairs = [
                (q, names) for q, names in zip(use_queries, use_targets) if len(names) == 1
            ]
            if atomic_pairs:
                use_queries = [p[0] for p in atomic_pairs]
                use_targets = [p[1] for p in atomic_pairs]

        target_idx_sets: list[list[int]] = []
        for q_idx, names in enumerate(use_targets):
            idxs = []
            for name in names:
                if name not in self.name_to_idx_:
                    raise KeyError(f"Calibration query {q_idx} references unknown tool {name!r}.")
                idxs.append(self.name_to_idx_[name])
            target_idx_sets.append(idxs)

        cal_scores = self.score_queries(use_queries)
        self.pruner.fit_calibration(cal_scores, target_idx_sets)
        return self

    def save_calibration(self, path: str | Path) -> None:
        """Persist calibrated `ConformalPruner` quantiles and order statistics to JSON."""
        out_p = Path(path).expanduser()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.pruner.to_dict()
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def load_calibration(
        self,
        path: str | Path,
        *,
        alpha: float | None = None,
        alpha_oov: float | None = None,
    ) -> "SifterRouter":
        """Load pre-saved `ConformalPruner` quantiles so CLI/SDK routes emit calibrated sets."""
        raw = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
        self.pruner = ConformalPruner.from_dict(raw, alpha=alpha, alpha_oov=alpha_oov)
        return self

    def _export_tool(self, idx: int) -> dict[str, Any]:
        dt = self.denoised_tools_[idx]
        if self.strip_non_routing_on_output:
            return copy.deepcopy(dt.stage1_schema)
        return copy.deepcopy(dt.raw_tool)

    def route(self, query: str, *, top_k: int | None = None) -> RouteResult:
        """Route a single or multi-clause query to a compact candidate tool list (or abstain on OOV)."""
        if not self._indexed:
            raise RuntimeError("SifterRouter must be indexed before route().")
        t0 = time.perf_counter()

        clauses = self.splitter.split(query) if self.split_multi_clause else [query]
        if not clauses:
            clauses = [query]

        clause_scores = self.score_queries(clauses)  # (k, N)
        n_tools = len(self.denoised_tools_)

        if self.pruner.is_calibrated and top_k is None:
            decision = (
                self.pruner.predict_multi_clause(clause_scores)
                if len(clauses) > 1
                else self.pruner.predict(clause_scores[0])
            )
            cand_idxs = decision.candidate_indices
            cand_scores = decision.candidate_scores
            abstained = decision.abstained
            reason = decision.reason
            top1_score = decision.top1_score
        else:
            k_budget = min(top_k if top_k is not None else self.default_top_k, n_tools)
            if len(clauses) == 1:
                scores_row = clause_scores[0]
                order = np.argsort(scores_row)[::-1][:k_budget]
                cand_idxs = [int(i) for i in order.tolist()]
                cand_scores = [float(scores_row[i]) for i in cand_idxs]
                top1_score = float(scores_row[cand_idxs[0]]) if cand_idxs else float("-inf")
                reason = "top_k"
            else:
                per_clause_k = max(2, int(np.ceil(k_budget / len(clauses))))
                max_across = np.max(clause_scores, axis=0)
                seen: set[int] = set()
                cand_idxs = []
                # Round-robin interleave top ranks across clauses so every sub-intent gets coverage
                orders = [np.argsort(clause_scores[l])[::-1][:per_clause_k] for l in range(len(clauses))]
                for rank_pos in range(per_clause_k):
                    for l in range(len(clauses)):
                        if rank_pos < len(orders[l]):
                            tidx = int(orders[l][rank_pos])
                            if tidx not in seen:
                                seen.add(tidx)
                                cand_idxs.append(tidx)
                cand_idxs = cand_idxs[: max(k_budget, len(clauses) * 2)]
                cand_scores = [float(max_across[i]) for i in cand_idxs]
                top1_score = float(np.max(max_across)) if n_tools > 0 else float("-inf")
                reason = "multi_clause_top_k"
            abstained = False

        latency_ms = (time.perf_counter() - t0) * 1000.0
        tools_out = [self._export_tool(i) for i in cand_idxs]
        names_out = [self.denoised_tools_[i].name for i in cand_idxs]
        return RouteResult(
            query=query,
            tools=tools_out,
            tool_names=names_out,
            scores=cand_scores,
            abstained=abstained,
            reason=reason,
            latency_ms=latency_ms,
            catalog_size=n_tools,
            top1_score=top1_score,
            clauses=clauses,
        )
