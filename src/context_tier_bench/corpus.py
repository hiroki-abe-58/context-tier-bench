"""Corpus loading and directory-tree facts.

This module owns one question: *what is in the corpus?* It knows nothing about
retrieval strategies, and strategies do not read the filesystem themselves.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from .tokenization import TokenCounter

__all__ = ["DocFile", "Corpus", "load_corpus", "DEFAULT_PATTERNS"]

DEFAULT_PATTERNS: tuple[str, ...] = ("*.md", "*.mdx", "*.txt", "*.rst")


@dataclass(frozen=True, slots=True)
class DocFile:
    """One document in the corpus.

    ``path`` is relative to the corpus root and always uses POSIX separators so
    that results are identical on every platform.
    """

    path: PurePosixPath
    tokens: int

    @property
    def depth(self) -> int:
        """Number of directories between the corpus root and this file."""
        return len(self.path.parts) - 1

    @property
    def parent(self) -> PurePosixPath:
        """Directory holding this file. The root is ``.``."""
        return self.path.parent


class Corpus:
    """An immutable collection of documents plus its directory tree."""

    def __init__(self, files: Sequence[DocFile], label: str = "corpus") -> None:
        self._files: tuple[DocFile, ...] = tuple(files)
        self.label = label
        self._directories = self._build_directories(self._files)
        self._by_path = {f.path: f for f in self._files}

    # -- construction ---------------------------------------------------
    @staticmethod
    def _build_directories(files: Iterable[DocFile]) -> frozenset[PurePosixPath]:
        dirs: set[PurePosixPath] = {PurePosixPath(".")}
        for f in files:
            dirs.update(f.path.parents)
        return frozenset(dirs)

    def merged_with(self, other: Corpus, label: str | None = None) -> Corpus:
        """Return a new corpus containing both sets of files.

        Used to measure how cost scales as a corpus grows.
        """
        return Corpus(self._files + other._files, label or f"{self.label}+{other.label}")

    def prefixed(self, prefix: str) -> Corpus:
        """Return a copy with every path nested under ``prefix``.

        Needed when merging corpora that would otherwise collide at the root.
        """
        base = PurePosixPath(prefix)
        return Corpus(
            [DocFile(path=base / f.path, tokens=f.tokens) for f in self._files],
            f"{prefix}/{self.label}",
        )

    # -- queries --------------------------------------------------------
    def __iter__(self) -> Iterator[DocFile]:
        return iter(self._files)

    def __len__(self) -> int:
        return len(self._files)

    @property
    def files(self) -> tuple[DocFile, ...]:
        return self._files

    @property
    def directories(self) -> frozenset[PurePosixPath]:
        return self._directories

    @property
    def total_tokens(self) -> int:
        return sum(f.tokens for f in self._files)

    def get(self, path: str | PurePosixPath) -> DocFile | None:
        """Return the file at ``path``, or ``None`` if it is not present."""
        return self._by_path.get(PurePosixPath(path))

    def resolve(self, path: str | PurePosixPath) -> DocFile | None:
        """Find a file by exact path, falling back to a unique suffix match.

        Merged corpora nest their sources under a prefix, so the same document
        is ``api/x.md`` in one corpus and ``en/api/x.md`` in another. Suffix
        resolution lets one target string follow a corpus as it grows. An
        ambiguous suffix returns ``None`` rather than picking arbitrarily.
        """
        exact = self.get(path)
        if exact is not None:
            return exact
        wanted = PurePosixPath(path).parts
        matches = [f for f in self._files if f.path.parts[-len(wanted):] == wanted]
        return matches[0] if len(matches) == 1 else None

    def children_of(self, directory: str | PurePosixPath) -> tuple[PurePosixPath, ...]:
        """Return the immediate subdirectories of ``directory``."""
        target = PurePosixPath(directory)
        return tuple(
            sorted(d for d in self._directories if d != target and d.parent == target)
        )

    def under(self, directory: str | PurePosixPath) -> tuple[DocFile, ...]:
        """Return every file at or below ``directory``."""
        target = PurePosixPath(directory)
        if target == PurePosixPath("."):
            return self._files
        return tuple(f for f in self._files if target in f.path.parents)

    def stats(self) -> dict[str, int | str]:
        """Return a summary suitable for a report header."""
        token_counts = sorted(f.tokens for f in self._files)
        return {
            "label": self.label,
            "n_files": len(self._files),
            "n_directories": len(self._directories),
            "total_tokens": self.total_tokens,
            "max_file_tokens": token_counts[-1] if token_counts else 0,
            "median_file_tokens": token_counts[len(token_counts) // 2] if token_counts else 0,
        }


def load_corpus(
    root: str | Path,
    counter: TokenCounter,
    patterns: Sequence[str] = DEFAULT_PATTERNS,
    label: str | None = None,
) -> Corpus:
    """Walk ``root``, count tokens in every matching file, and return a Corpus.

    Files that cannot be decoded as UTF-8 are skipped rather than guessed at,
    so a stray binary in a docs tree does not silently distort the totals.
    """
    root_path = Path(root)
    if not root_path.is_dir():
        raise NotADirectoryError(f"corpus root is not a directory: {root_path}")

    seen: set[Path] = set()
    files: list[DocFile] = []
    for pattern in patterns:
        for p in sorted(root_path.rglob(pattern)):
            if p in seen or not p.is_file():
                continue
            seen.add(p)
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = PurePosixPath(p.relative_to(root_path).as_posix())
            files.append(DocFile(path=rel, tokens=counter.count(text)))

    return Corpus(files, label or root_path.name)
