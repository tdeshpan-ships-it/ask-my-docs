"""Whitespace-based token counter — deterministic, no deps.

Approximately 1.3x model tokens for English prose, which is accurate
enough for chunking decisions. A production deployment with a real tokenizer
(tiktoken, HuggingFace) can swap this in behind the same call.
"""
from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"\S+")


def count_tokens(text: str) -> int:
    return len(_TOKEN_RE.findall(text))


def token_spans(text: str) -> list[tuple[int, int]]:
    return [(m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]
