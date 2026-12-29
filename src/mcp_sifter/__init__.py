"""mcp-sifter: Zero-training MCP tool catalog denoiser, 3-stage whitened conformal router, and safety proxy."""

from .catalog import LoadedCatalog, load_catalog
from .conformal import (
    ConformalPruner,
    PruneDecision,
    beta_coverage_lower_bound,
    build_composite_rerank_scores,
    conformal_quantile,
)
from .denoiser import AuditReport, BoilerplateTemplate, CrowdingMetrics, DenoisedTool, SchemaDenoiser
from .encoders import BM25Scorer, BaseEncoder, TfidfSvdEncoder
from .enrichment import EnrichedToolViews, EnrichmentCache, heuristic_schema_phrases
from .guards import LoopGuard, LoopGuardDecision, TaintDecision, TaintGuard, TaintObservation
from .proxy import CallableUpstream, HttpJsonRpcUpstream, SifterMCPProxy, StaticCatalogUpstream, StdioSubprocessUpstream
from .router import RouteResult, SifterRouter
from .splitter import MultiClauseSplitter
from .whitening import OnlineRidgeWhitener, compute_crowding_metrics, ledoit_wolf_shrinkage, symmetric_multi_target_mrr

__version__ = "0.2.1"

__all__ = [
    "__version__",
    "AuditReport",
    "BM25Scorer",
    "BaseEncoder",
    "BoilerplateTemplate",
    "CallableUpstream",
    "ConformalPruner",
    "CrowdingMetrics",
    "DenoisedTool",
    "EnrichedToolViews",
    "EnrichmentCache",
    "HttpJsonRpcUpstream",
    "LoadedCatalog",
    "LoopGuard",
    "LoopGuardDecision",
    "MultiClauseSplitter",
    "OnlineRidgeWhitener",
    "PruneDecision",
    "RouteResult",
    "SchemaDenoiser",
    "SifterMCPProxy",
    "SifterRouter",
    "StaticCatalogUpstream",
    "StdioSubprocessUpstream",
    "TaintDecision",
    "TaintGuard",
    "TaintObservation",
    "TfidfSvdEncoder",
    "beta_coverage_lower_bound",
    "build_composite_rerank_scores",
    "compute_crowding_metrics",
    "conformal_quantile",
    "heuristic_schema_phrases",
    "ledoit_wolf_shrinkage",
    "load_catalog",
    "symmetric_multi_target_mrr",
]
