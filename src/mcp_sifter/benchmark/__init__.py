"""Standardized Catalog-1010 1,010-tool benchmark dataset and pure-CPU evaluation harness."""

from .colloquial import (
    BANNED_ACRONYMS,
    COLLOQUIAL_CONFUSED_PARAPHRASES,
    build_colloquial_catalog1010_benchmark,
)
from .dataset import (
    CONFUSED_CLUSTERS,
    BenchmarkExample,
    BenchmarkSuite,
    build_catalog1010_benchmark,
)
from .eval import run_phase1a_benchmark
from .eval_phase1b import run_phase1b_neural_benchmark

__all__ = [
    "BANNED_ACRONYMS",
    "COLLOQUIAL_CONFUSED_PARAPHRASES",
    "CONFUSED_CLUSTERS",
    "BenchmarkExample",
    "BenchmarkSuite",
    "build_colloquial_catalog1010_benchmark",
    "build_catalog1010_benchmark",
    "run_phase1a_benchmark",
    "run_phase1b_neural_benchmark",
]
