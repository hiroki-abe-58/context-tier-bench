"""Context-loading strategies.

Every strategy answers the same question: *to put document X in front of a
model, how many tokens must be sent?* They share the ``Strategy`` interface, so
adding a fourth strategy means adding a class here and nothing else.

Three strategies are implemented:

``FullDump``
    Send the whole corpus. The naive baseline.
``FlatRAG``
    Chunk everything to a fixed size, send the top *k* chunks.
``TieredLoading``
    Walk down the directory tree reading L0 summaries, then L1 overviews, and
    finally read the target file itself as L2. This models the layered scheme
    used by OpenViking and similar context databases.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import PurePosixPath

from .corpus import Corpus

__all__ = [
    "CostBreakdown",
    "Strategy",
    "FullDump",
    "FlatRAG",
    "TieredLoading",
    "DEFAULT_STRATEGIES",
]

# Nominal tier sizes documented by OpenViking. Override per run if your
# generator produces different summary lengths.
DEFAULT_L0_TOKENS = 100
DEFAULT_L1_TOKENS = 2_000


@dataclass(frozen=True, slots=True)
class CostBreakdown:
    """Token cost of retrieving one target under one strategy."""

    strategy: str
    target: str
    total_tokens: int
    components: dict[str, int] = field(default_factory=dict)
    search_space_chunks: int | None = None

    def as_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "strategy": self.strategy,
            "target": self.target,
            "total_tokens": self.total_tokens,
            "components": dict(self.components),
        }
        if self.search_space_chunks is not None:
            payload["search_space_chunks"] = self.search_space_chunks
        return payload


class Strategy(ABC):
    """A way of assembling context for one target document."""

    name: str

    @abstractmethod
    def cost(self, corpus: Corpus, target: str | PurePosixPath) -> CostBreakdown:
        """Return the token cost of surfacing ``target`` from ``corpus``."""


class FullDump(Strategy):
    """Send the entire corpus and let the model find the answer."""

    name = "full_dump"

    def cost(self, corpus: Corpus, target: str | PurePosixPath) -> CostBreakdown:
        total = corpus.total_tokens
        return CostBreakdown(
            strategy=self.name,
            target=str(target),
            total_tokens=total,
            components={"corpus": total},
        )


class FlatRAG(Strategy):
    """Chunk the corpus flat and send the top ``top_k`` chunks.

    The token cost is bounded by ``chunk_tokens * top_k``. The interesting
    figure is ``search_space_chunks``: how many candidates the vector index has
    to discriminate between, which is what degrades as a corpus grows.
    """

    name = "flat_rag"

    def __init__(self, chunk_tokens: int = 512, top_k: int = 20) -> None:
        if chunk_tokens <= 0 or top_k <= 0:
            raise ValueError("chunk_tokens and top_k must be positive")
        self.chunk_tokens = chunk_tokens
        self.top_k = top_k

    def chunk_count(self, corpus: Corpus, directory: str | PurePosixPath = ".") -> int:
        """Number of chunks the index must search under ``directory``."""
        return sum(
            max(1, -(-f.tokens // self.chunk_tokens)) for f in corpus.under(directory)
        )

    def cost(self, corpus: Corpus, target: str | PurePosixPath) -> CostBreakdown:
        retrieved = min(self.chunk_tokens * self.top_k, corpus.total_tokens)
        return CostBreakdown(
            strategy=self.name,
            target=str(target),
            total_tokens=retrieved,
            components={"retrieved_chunks": retrieved},
            search_space_chunks=self.chunk_count(corpus),
        )


class TieredLoading(Strategy):
    """Navigate the directory tree through L0/L1 summaries, then read L2.

    The agent occupies one directory at a time, starting at the root. In each
    directory it reads that directory's own L1 overview, plus one L0 abstract
    per child directory to decide where to go next. Only at the end does it
    read the target file in full as L2.

    So a file at depth *d* costs *d + 1* L1 overviews -- the root's, plus one
    for every directory entered on the way down. A depth-1 file costs two: the
    corpus overview and the overview of the directory holding it.

    The point of the model is that L0 and L1 costs track *tree shape*, not
    corpus size, while ``FullDump`` tracks corpus size directly.
    """

    name = "tiered"

    def __init__(
        self,
        l0_tokens: int = DEFAULT_L0_TOKENS,
        l1_tokens: int = DEFAULT_L1_TOKENS,
    ) -> None:
        if l0_tokens < 0 or l1_tokens < 0:
            raise ValueError("tier sizes must be non-negative")
        self.l0_tokens = l0_tokens
        self.l1_tokens = l1_tokens

    def cost(self, corpus: Corpus, target: str | PurePosixPath) -> CostBreakdown:
        path = PurePosixPath(target)
        doc = corpus.resolve(path)
        if doc is None:
            raise KeyError(f"target not present in corpus: {path}")

        path = doc.path
        l0 = 0
        l1 = 0
        # ``parents`` runs leaf-to-root; reverse it to walk root-to-leaf.
        for ancestor in reversed(path.parents):
            l0 += len(corpus.children_of(ancestor)) * self.l0_tokens
            l1 += self.l1_tokens

        return CostBreakdown(
            strategy=self.name,
            target=str(path),
            total_tokens=l0 + l1 + doc.tokens,
            components={"l0": l0, "l1": l1, "l2": doc.tokens},
        )

    def navigation_overhead(self, corpus: Corpus, target: str | PurePosixPath) -> int:
        """Tokens spent getting to the target, excluding the target itself."""
        c = self.cost(corpus, target).components
        return c["l0"] + c["l1"]


DEFAULT_STRATEGIES: tuple[Strategy, ...] = (FullDump(), FlatRAG(), TieredLoading())
