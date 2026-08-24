"""Tests for the cost model.

A synthetic corpus is used so that the expected numbers can be worked out by
hand. Anything computed from real documents belongs in ``results/``, not here.
"""

from __future__ import annotations

from pathlib import PurePosixPath

import pytest

from context_tier_bench import (
    CharRatioCounter,
    Corpus,
    DocFile,
    FlatRAG,
    FullDump,
    TieredLoading,
    load_corpus,
)
from context_tier_bench.report import build_report, format_markdown, walk_drilldown


@pytest.fixture
def corpus() -> Corpus:
    """A three-directory tree with known token counts.

        .
        ├── api/       a1=1000  a2=3000
        ├── guides/    g1=2000
        └── about/     b1=500
    """
    return Corpus(
        [
            DocFile(PurePosixPath("api/a1.md"), 1_000),
            DocFile(PurePosixPath("api/a2.md"), 3_000),
            DocFile(PurePosixPath("guides/g1.md"), 2_000),
            DocFile(PurePosixPath("about/b1.md"), 500),
        ],
        label="synthetic",
    )


# -- Corpus ----------------------------------------------------------------
def test_corpus_totals(corpus: Corpus) -> None:
    assert len(corpus) == 4
    assert corpus.total_tokens == 6_500
    # root plus three subdirectories
    assert len(corpus.directories) == 4


def test_children_and_under(corpus: Corpus) -> None:
    assert corpus.children_of(".") == (
        PurePosixPath("about"),
        PurePosixPath("api"),
        PurePosixPath("guides"),
    )
    assert len(corpus.under("api")) == 2
    assert len(corpus.under(".")) == 4


def test_merging_grows_the_corpus(corpus: Corpus) -> None:
    merged = corpus.merged_with(corpus.prefixed("zh"), label="merged")
    assert merged.total_tokens == 13_000
    assert merged.get("zh/api/a1.md") is not None


def test_stats_reports_median(corpus: Corpus) -> None:
    stats = corpus.stats()
    assert stats["total_tokens"] == 6_500
    assert stats["max_file_tokens"] == 3_000


# -- FullDump --------------------------------------------------------------
def test_full_dump_is_the_whole_corpus(corpus: Corpus) -> None:
    cost = FullDump().cost(corpus, "api/a1.md")
    assert cost.total_tokens == 6_500


# -- FlatRAG ---------------------------------------------------------------
def test_flat_rag_is_bounded_by_chunk_budget(corpus: Corpus) -> None:
    cost = FlatRAG(chunk_tokens=500, top_k=4).cost(corpus, "api/a1.md")
    assert cost.total_tokens == 2_000


def test_flat_rag_never_exceeds_the_corpus(corpus: Corpus) -> None:
    cost = FlatRAG(chunk_tokens=5_000, top_k=100).cost(corpus, "api/a1.md")
    assert cost.total_tokens == corpus.total_tokens


def test_flat_rag_chunk_counts(corpus: Corpus) -> None:
    flat = FlatRAG(chunk_tokens=1_000)
    # 1000->1, 3000->3, 2000->2, 500->1
    assert flat.chunk_count(corpus) == 7
    assert flat.chunk_count(corpus, "api") == 4


def test_flat_rag_rejects_bad_parameters() -> None:
    with pytest.raises(ValueError):
        FlatRAG(chunk_tokens=0)
    with pytest.raises(ValueError):
        FlatRAG(top_k=-1)


# -- TieredLoading ---------------------------------------------------------
def test_tiered_cost_is_hand_checkable(corpus: Corpus) -> None:
    """Walk to api/a2.md by hand.

    At the root: read the corpus overview (L1 = 2000) and one abstract for each
    of the three child directories (L0 = 3 * 100). Enter ``api``: read its
    overview (L1 = 2000); it has no children, so no further abstracts. Then
    read the file itself (L2 = 3000).
    """
    cost = TieredLoading().cost(corpus, "api/a2.md")
    assert cost.components == {"l0": 300, "l1": 4_000, "l2": 3_000}
    assert cost.total_tokens == 7_300


def test_navigation_overhead_excludes_the_target(corpus: Corpus) -> None:
    tiered = TieredLoading()
    assert tiered.navigation_overhead(corpus, "api/a2.md") == 4_300


def test_navigation_overhead_is_flat_across_targets(corpus: Corpus) -> None:
    """The headline claim: getting there costs the same wherever you go."""
    tiered = TieredLoading()
    overheads = {
        tiered.navigation_overhead(corpus, p)
        for p in ("api/a1.md", "api/a2.md", "guides/g1.md", "about/b1.md")
    }
    assert len(overheads) == 1


def test_navigation_cost_tracks_tree_shape_not_corpus_size(corpus: Corpus) -> None:
    """Doubling the corpus must not double the navigation cost."""
    tiered = TieredLoading()
    small = tiered.navigation_overhead(corpus, "api/a2.md")

    doubled = corpus.merged_with(corpus.prefixed("zh"), label="doubled")
    assert doubled.total_tokens == corpus.total_tokens * 2

    large = tiered.navigation_overhead(doubled, "api/a2.md")
    growth = large / small
    assert growth < 2.0, "tiered navigation should scale sub-linearly"


def test_tiered_rejects_missing_target(corpus: Corpus) -> None:
    with pytest.raises(KeyError):
        TieredLoading().cost(corpus, "nope/missing.md")


def test_tier_sizes_are_configurable(corpus: Corpus) -> None:
    cost = TieredLoading(l0_tokens=0, l1_tokens=0).cost(corpus, "api/a2.md")
    assert cost.total_tokens == 3_000


# -- Report ----------------------------------------------------------------
def test_drilldown_shrinks_the_search_space(corpus: Corpus) -> None:
    rows = walk_drilldown(corpus, FlatRAG(chunk_tokens=1_000))
    assert rows[0].directory == "."
    assert rows[-1].n_chunks < rows[0].n_chunks


def test_report_rejects_ambiguous_scaling_target(corpus: Corpus) -> None:
    """Two files with the same suffix must not be silently disambiguated."""
    merged = corpus.prefixed("en").merged_with(corpus.prefixed("zh"), label="merged")
    with pytest.raises(KeyError):
        build_report(
            corpus=corpus,
            strategies=(TieredLoading(),),
            tokenizer_name="test",
            scaling_steps=((merged, "api/a2.md"),),
        )


def test_resolve_finds_a_unique_suffix(corpus: Corpus) -> None:
    nested = corpus.prefixed("en")
    assert nested.resolve("api/a2.md") is not None
    assert nested.resolve("en/api/a2.md") is not None
    assert nested.resolve("does/not/exist.md") is None


def test_report_round_trips_to_dict(corpus: Corpus) -> None:
    report = build_report(
        corpus=corpus,
        strategies=(FullDump(), FlatRAG(), TieredLoading()),
        tokenizer_name="test",
        scaling_steps=((corpus, "api/a2.md"),),
        n_targets=2,
    )
    payload = report.as_dict()
    assert payload["schema_version"] == "1.0"
    assert len(payload["per_target"]) == 6  # 2 targets x 3 strategies
    assert "Corpus" in format_markdown(report)


# -- Tokenization ----------------------------------------------------------
def test_char_ratio_counter_separates_cjk() -> None:
    counter = CharRatioCounter()
    assert counter.count("hello world") > 0
    # CJK packs more tokens per character than Latin text of the same length
    assert counter.count("日本語のテキスト") > counter.count("abcdefgh")


def test_load_corpus_skips_unreadable_files(tmp_path) -> None:
    (tmp_path / "good.md").write_text("hello there", encoding="utf-8")
    (tmp_path / "binary.md").write_bytes(b"\xff\xfe\x00\x01")
    (tmp_path / "nested").mkdir()
    (tmp_path / "nested" / "deep.md").write_text("more text", encoding="utf-8")

    corpus = load_corpus(tmp_path, CharRatioCounter())
    names = {str(f.path) for f in corpus}
    assert names == {"good.md", "nested/deep.md"}


def test_load_corpus_rejects_a_file_root(tmp_path) -> None:
    target = tmp_path / "a.md"
    target.write_text("x", encoding="utf-8")
    with pytest.raises(NotADirectoryError):
        load_corpus(target, CharRatioCounter())
