"""Tokenizing shared by the keyword search of the built-in stores."""

from __future__ import annotations

import re

_WORD = re.compile(r"[^\W_]+", re.UNICODE)


def tokenize(text: str) -> list[str]:
    """Split text into lower-cased word tokens. Punctuation and underscores separate words."""
    return [match.group(0).casefold() for match in _WORD.finditer(text)]


def searchable(text: str, key: str | None) -> str:
    """Return the text a record is indexed under: its text plus the words of its key."""
    return text if key is None else f"{text} {key}"
