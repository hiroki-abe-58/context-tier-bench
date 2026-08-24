"""Token counting behind a single interface.

Strategies must not care *how* tokens are counted. They depend on the
``TokenCounter`` protocol only, so a counter can be swapped without touching
any strategy code.

Three implementations ship with the package:

``TiktokenCounter``
    Most accurate for OpenAI-family models. Downloads its BPE vocabulary on
    first use, so it needs network access.
``HuggingFaceCounter``
    Loads a BPE vocabulary from a local ``tokenizer.json``. Works offline.
``CharRatioCounter``
    Last-resort approximation. Only for smoke tests.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Protocol, runtime_checkable

__all__ = [
    "TokenCounter",
    "TiktokenCounter",
    "HuggingFaceCounter",
    "CharRatioCounter",
    "resolve_counter",
]


@runtime_checkable
class TokenCounter(Protocol):
    """Anything that can turn text into a token count."""

    name: str

    def count(self, text: str) -> int:
        """Return the number of tokens in ``text``."""
        ...


class TiktokenCounter:
    """Count tokens with ``tiktoken``.

    Requires network access on first use because tiktoken fetches its BPE
    vocabulary from a remote host.
    """

    def __init__(self, encoding: str = "cl100k_base") -> None:
        import tiktoken  # imported lazily: the package is an optional extra

        self._encoding = tiktoken.get_encoding(encoding)
        self.name = f"tiktoken:{encoding}"

    def count(self, text: str) -> int:
        return len(self._encoding.encode(text, disallowed_special=()))


class HuggingFaceCounter:
    """Count tokens with a local ``tokenizers`` BPE vocabulary.

    Use this in sandboxes and CI where outbound network access is blocked.
    Absolute token counts differ from ``cl100k_base``, but every strategy in a
    run shares one counter, so ratios between strategies stay comparable.
    """

    def __init__(self, vocab_path: str | Path) -> None:
        from tokenizers import Tokenizer  # imported lazily

        path = Path(vocab_path)
        if not path.is_file():
            raise FileNotFoundError(f"tokenizer vocabulary not found: {path}")
        self._tokenizer = Tokenizer.from_file(str(path))
        self.name = f"huggingface:{path.name}"

    def count(self, text: str) -> int:
        return len(self._tokenizer.encode(text, add_special_tokens=False).ids)


class CharRatioCounter:
    """Approximate token counts from character counts.

    Splits CJK from non-CJK because the two have very different characters per
    token. Accurate to roughly ten percent on prose; do not publish numbers
    produced by this counter.
    """

    _CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef]")

    def __init__(self, latin_ratio: float = 4.0, cjk_ratio: float = 1.5) -> None:
        self._latin_ratio = latin_ratio
        self._cjk_ratio = cjk_ratio
        self.name = "char-ratio"

    def count(self, text: str) -> int:
        cjk = len(self._CJK.findall(text))
        latin = len(text) - cjk
        return round(cjk / self._cjk_ratio + latin / self._latin_ratio)


def resolve_counter(
    prefer: str = "auto",
    vocab_path: str | Path | None = None,
) -> TokenCounter:
    """Return the best available counter.

    ``prefer`` accepts ``"tiktoken"``, ``"huggingface"``, ``"char"`` or
    ``"auto"``. Under ``"auto"`` the counters are tried from most to least
    accurate and the first one that initialises wins.
    """
    attempts: list[tuple[str, object]] = []
    if prefer in ("auto", "tiktoken"):
        attempts.append(("tiktoken", lambda: TiktokenCounter()))
    if prefer in ("auto", "huggingface") and vocab_path is not None:
        attempts.append(("huggingface", lambda: HuggingFaceCounter(vocab_path)))
    if prefer in ("auto", "char"):
        attempts.append(("char", lambda: CharRatioCounter()))

    errors: list[str] = []
    for label, factory in attempts:
        try:
            return factory()  # type: ignore[operator]
        except Exception as exc:  # noqa: BLE001 - report and fall through
            errors.append(f"{label}: {exc}")

    raise RuntimeError("no token counter available -- " + "; ".join(errors))
