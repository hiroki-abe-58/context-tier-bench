"""Measure how tiered context loading scales against flat retrieval.

Public surface:

    from context_tier_bench import load_corpus, resolve_counter, TieredLoading

    counter = resolve_counter("auto")
    corpus = load_corpus("docs/en", counter)
    print(TieredLoading().cost(corpus, "api/05-sessions.md"))
"""

from __future__ import annotations

from .corpus import Corpus, DocFile, load_corpus
from .report import Report, build_report, format_markdown
from .strategies import CostBreakdown, FlatRAG, FullDump, Strategy, TieredLoading
from .tokenization import (
    CharRatioCounter,
    HuggingFaceCounter,
    TiktokenCounter,
    TokenCounter,
    resolve_counter,
)

__version__ = "0.1.0"

__all__ = [
    "Corpus",
    "CostBreakdown",
    "DocFile",
    "FlatRAG",
    "FullDump",
    "Report",
    "Strategy",
    "TieredLoading",
    "TokenCounter",
    "CharRatioCounter",
    "HuggingFaceCounter",
    "TiktokenCounter",
    "build_report",
    "format_markdown",
    "load_corpus",
    "resolve_counter",
    "__version__",
]
