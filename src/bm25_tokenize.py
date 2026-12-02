"""Shared tokenizer for BM25 index (must stay in a stable module for pickle loads)."""

from __future__ import annotations

import re


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())