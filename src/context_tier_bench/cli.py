"""Command-line entry point for context-tier-bench."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .corpus import DEFAULT_PATTERNS, load_corpus
from .report import build_report, format_markdown
from .strategies import FlatRAG, FullDump, TieredLoading
from .tokenization import resolve_counter


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="context-tier-bench",
        description="Measure how tiered context loading scales against flat retrieval.",
    )
    parser.add_argument("root", type=Path, help="corpus root directory")
    parser.add_argument(
        "--scale-with",
        type=Path,
        action="append",
        default=[],
        metavar="DIR",
        help="additional corpus root to merge in, measuring cost as the corpus grows "
             "(repeatable; each use adds another cumulative step)",
    )
    parser.add_argument(
        "--scaling-target",
        metavar="RELPATH",
        help="file to hold fixed across scaling steps (default: largest nested file)",
    )
    parser.add_argument(
        "--tokenizer",
        choices=("auto", "tiktoken", "huggingface", "char"),
        default="auto",
        help="token counter to use (default: auto)",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        help="path to a tokenizer.json, required for --tokenizer huggingface",
    )
    parser.add_argument("--chunk-tokens", type=int, default=512,
                        help="flat RAG chunk size (default: 512)")
    parser.add_argument("--top-k", type=int, default=20,
                        help="flat RAG retrieval depth (default: 20)")
    parser.add_argument("--l0-tokens", type=int, default=100,
                        help="nominal L0 abstract size (default: 100)")
    parser.add_argument("--l1-tokens", type=int, default=2000,
                        help="nominal L1 overview size (default: 2000)")
    parser.add_argument("--targets", type=int, default=3,
                        help="how many representative targets to measure (default: 3)")
    parser.add_argument("--patterns", nargs="+", default=list(DEFAULT_PATTERNS),
                        help="glob patterns to include")
    parser.add_argument("--format", choices=("json", "markdown"), default="json",
                        help="output format (default: json)")
    parser.add_argument("-o", "--output", type=Path,
                        help="write to a file instead of stdout")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    try:
        counter = resolve_counter(args.tokenizer, args.vocab)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    base = load_corpus(args.root, counter, args.patterns)
    if len(base) == 0:
        print(f"error: no matching files under {args.root}", file=sys.stderr)
        return 2

    strategies = (
        FullDump(),
        FlatRAG(chunk_tokens=args.chunk_tokens, top_k=args.top_k),
        TieredLoading(l0_tokens=args.l0_tokens, l1_tokens=args.l1_tokens),
    )

    # Each --scale-with root is merged cumulatively, so the steps show a single
    # corpus growing rather than three unrelated corpora.
    # Each --scale-with root is nested under its own directory name before
    # merging, so two corpora that both contain "api/" do not collide, and the
    # growing tree gains depth the way a real one would.
    target = args.scaling_target
    if target is None:
        nested = [f for f in base if f.depth >= 1] or list(base)
        target = str(max(nested, key=lambda f: f.tokens).path)

    scaling_steps: list[tuple] = [(base, target)]
    accumulated = base.prefixed(base.label)
    names = [base.label]
    for extra_root in args.scale_with:
        extra = load_corpus(extra_root, counter, args.patterns)
        names.append(extra.label)
        accumulated = accumulated.merged_with(
            extra.prefixed(extra.label), label=" + ".join(names)
        )
        scaling_steps.append((accumulated, f"{base.label}/{target}"))

    report = build_report(
        corpus=base,
        strategies=strategies,
        tokenizer_name=counter.name,
        scaling_steps=scaling_steps if len(scaling_steps) > 1 else (),
        n_targets=args.targets,
    )

    rendered = (
        json.dumps(report.as_dict(), ensure_ascii=False, indent=2)
        if args.format == "json"
        else format_markdown(report)
    )

    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
        print(f"wrote {args.output}", file=sys.stderr)
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
