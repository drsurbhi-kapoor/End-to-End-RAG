"""Rerank hybrid candidates with a local cross-encoder."""

from __future__ import annotations

import argparse
from typing import Any

from sentence_transformers import CrossEncoder

from cli_roles import add_role_argument, role_from_args
from config import MIN_RERANK_SCORE, RERANK_TOP_K
from importlib import import_module

_hybrid = import_module("04_hybrid_search")
hybrid_search = _hybrid.hybrid_search

_CROSS_ENCODER = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def rerank(query: str, candidates: list[dict[str, Any]], top_k: int = RERANK_TOP_K) -> list[dict[str, Any]]:
    if not candidates:
        return []
    pairs = [[query, c["text"]] for c in candidates]
    scores = _CROSS_ENCODER.predict(pairs)
    scored = []
    for c, s in zip(candidates, scores):
        item = dict(c)
        item["rerank_score"] = float(s)
        scored.append(item)
    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    out = [c for c in scored[:top_k] if c["rerank_score"] >= MIN_RERANK_SCORE]
    return out or scored[:top_k]


def retrieve_reranked(query: str, user_role: str | None = None) -> list[dict[str, Any]]:
    candidates = hybrid_search(query, user_role=user_role)
    return rerank(query, candidates)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    add_role_argument(parser)
    args = parser.parse_args()
    role = role_from_args(args)
    print(f"user_role={role}")
    for i, hit in enumerate(retrieve_reranked(args.query, user_role=role), start=1):
        print(f"[{i}] {hit['source']}  rerank={hit['rerank_score']:.3f}")
        print(hit["text"][:260].replace("\n", " ") + "...\n")


if __name__ == "__main__":
    main()