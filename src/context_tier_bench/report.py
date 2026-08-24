"""Assembling measurements into a report.

Strategies compute costs. This module decides *which* measurements to take and
how to present them, so neither concern leaks into the other.
"""

from __future__ import annotations

import datetime as _dt
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import PurePosixPath

from .corpus import Corpus
from .strategies import FlatRAG, Strategy, TieredLoading

__all__ = ["ScalingRow", "DrilldownRow", "Report", "build_report", "format_markdown"]

SCHEMA_VERSION = "1.0"


@dataclass(frozen=True, slots=True)
class ScalingRow:
    """One corpus size, measured against a fixed target."""

    label: str
    total_tokens: int
    full_dump_tokens: int
    tiered_tokens: int

    @property
    def saving_pct(self) -> float:
        if self.full_dump_tokens == 0:
            return 0.0
        return (1 - self.tiered_tokens / self.full_dump_tokens) * 100

    def as_dict(self) -> dict[str, object]:
        return {
            "label": self.label,
            "total_tokens": self.total_tokens,
            "full_dump_tokens": self.full_dump_tokens,
            "tiered_tokens": self.tiered_tokens,
            "saving_pct": round(self.saving_pct, 2),
        }


@dataclass(frozen=True, slots=True)
class DrilldownRow:
    """Search-space size at one point in the directory walk."""

    directory: str
    n_files: int
    n_chunks: int

    def as_dict(self) -> dict[str, object]:
        return {
            "directory": self.directory,
            "n_files": self.n_files,
            "n_chunks": self.n_chunks,
        }


@dataclass(frozen=True, slots=True)
class Report:
    """Everything one benchmark run produced."""

    generated_at: str
    tokenizer: str
    corpus: dict[str, object]
    per_target: list[dict[str, object]]
    scaling: list[ScalingRow]
    drilldown: list[DrilldownRow]
    schema_version: str = SCHEMA_VERSION

    def as_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "generated_at": self.generated_at,
            "tokenizer": self.tokenizer,
            "corpus": self.corpus,
            "per_target": self.per_target,
            "scaling": [r.as_dict() for r in self.scaling],
            "drilldown": [r.as_dict() for r in self.drilldown],
        }


def pick_targets(corpus: Corpus, n: int = 3) -> list[PurePosixPath]:
    """Choose representative targets: the largest nested files.

    Largest files are the hardest case for tiered loading, because L2 dominates
    the bill. Measuring the worst case keeps the numbers honest.
    """
    nested = [f for f in corpus if f.depth >= 1]
    if not nested:
        nested = list(corpus)
    return [f.path for f in sorted(nested, key=lambda f: -f.tokens)[:n]]


def walk_drilldown(corpus: Corpus, flat: FlatRAG) -> list[DrilldownRow]:
    """Follow the fattest branch down, recording how the candidate set shrinks."""
    rows: list[DrilldownRow] = []
    cursor = PurePosixPath(".")
    while True:
        rows.append(
            DrilldownRow(
                directory=str(cursor),
                n_files=len(corpus.under(cursor)),
                n_chunks=flat.chunk_count(corpus, cursor),
            )
        )
        children = corpus.children_of(cursor)
        if not children:
            return rows
        cursor = max(children, key=lambda d: len(corpus.under(d)))


def build_report(
    corpus: Corpus,
    strategies: Sequence[Strategy],
    tokenizer_name: str,
    scaling_steps: Sequence[tuple[Corpus, str | PurePosixPath]] = (),
    n_targets: int = 3,
) -> Report:
    """Run every strategy against representative targets and collect results.

    ``scaling_steps`` pairs each corpus with the target path *as it appears in
    that corpus*. Merged corpora nest their sources under a prefix, so the same
    document has a different path at each step; making the pairing explicit
    avoids guessing which of several same-named files was meant.
    """
    targets = pick_targets(corpus, n_targets)
    per_target: list[dict[str, object]] = []
    for target in targets:
        for strategy in strategies:
            per_target.append(strategy.cost(corpus, target).as_dict())

    flat = next((s for s in strategies if isinstance(s, FlatRAG)), FlatRAG())
    tiered = next((s for s in strategies if isinstance(s, TieredLoading)), TieredLoading())

    scaling: list[ScalingRow] = []
    for step_corpus, step_target in scaling_steps:
        resolved = step_corpus.resolve(step_target)
        if resolved is None:
            raise KeyError(
                f"scaling target {step_target!r} is missing or ambiguous "
                f"in corpus {step_corpus.label!r}"
            )
        scaling.append(
            ScalingRow(
                label=step_corpus.label,
                total_tokens=step_corpus.total_tokens,
                full_dump_tokens=step_corpus.total_tokens,
                tiered_tokens=tiered.cost(step_corpus, resolved.path).total_tokens,
            )
        )

    return Report(
        generated_at=_dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        tokenizer=tokenizer_name,
        corpus=corpus.stats(),
        per_target=per_target,
        scaling=scaling,
        drilldown=walk_drilldown(corpus, flat),
    )


def format_markdown(report: Report) -> str:
    """Render a report as Markdown tables, ready to paste into a write-up."""
    out: list[str] = []
    c = report.corpus
    out.append("## Corpus\n")
    out.append("| Metric | Value |")
    out.append("| --- | --- |")
    for key in ("label", "n_files", "n_directories", "total_tokens",
                "max_file_tokens", "median_file_tokens"):
        value = c[key]
        rendered = f"{value:,}" if isinstance(value, int) else value
        out.append(f"| {key} | {rendered} |")

    out.append("\n## Cost per target\n")
    out.append("| Target | Strategy | Tokens | Breakdown |")
    out.append("| --- | --- | --- | --- |")
    for row in report.per_target:
        parts = ", ".join(f"{k}={v:,}" for k, v in row["components"].items())  # type: ignore[union-attr]
        out.append(
            f"| `{row['target']}` | {row['strategy']} | {row['total_tokens']:,} | {parts} |"  # type: ignore[str-format]
        )

    if report.scaling:
        out.append("\n## Cost as the corpus grows\n")
        out.append("| Corpus | Total tokens | Full dump | Tiered | Saving |")
        out.append("| --- | --- | --- | --- | --- |")
        for r in report.scaling:
            out.append(
                f"| {r.label} | {r.total_tokens:,} | {r.full_dump_tokens:,} | "
                f"{r.tiered_tokens:,} | {r.saving_pct:.1f}% |"
            )

    out.append("\n## Search-space drilldown\n")
    out.append("| Directory | Files below | Chunks to search |")
    out.append("| --- | --- | --- |")
    for r in report.drilldown:
        out.append(f"| `{r.directory}` | {r.n_files} | {r.n_chunks:,} |")

    return "\n".join(out) + "\n"
