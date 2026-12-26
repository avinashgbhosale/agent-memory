"""Helpers for consuming model output."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator


def json_values(output: str, opening: str) -> Iterator[object]:
    if not isinstance(output, str):
        return
    decoder = json.JSONDecoder()
    end = 0
    for match in re.finditer(re.escape(opening), output):
        if match.start() < end:
            continue
        try:
            value, end = decoder.raw_decode(output, match.start())
        except (ValueError, RecursionError):
            continue
        yield value


def clean_text(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        value.encode("utf-8")
    except UnicodeError:
        return None
    return value.strip()
