"""Deterministic token counting utilities using tiktoken cl100k_base."""

from __future__ import annotations

import functools
import tiktoken


@functools.lru_cache(maxsize=1)
def _get_encoding() -> tiktoken.Encoding:
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_get_encoding().encode(text))


def count_messages_tokens(messages: list[dict[str, str]]) -> int:
    total = 0
    for m in messages:
        total += 4 + count_tokens(m.get("role", "")) + count_tokens(m.get("content", ""))
    return total + 2
