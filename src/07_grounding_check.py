"""Lightweight grounding checks on RAG output (no extra LLM)."""

from __future__ import annotations

import argparse
import re
from typing import Any

from cli_roles import add_role_argument, role_from_args
from importlib import import_module

_rag = import_module("06_rag_answer")
answer_query = _rag.answer_query


def citation_sources(answer: str) -> set[str]:
    return set(re.findall(r"\[source:\s*([^\]]+)\]", answer, flags=re.IGNORECASE))


def grounding_report(query: str, user_role: str | None = None) -> dict[str, Any]:
    result = answer_query(query, user_role=user_role)
    answer = result.get("answer") or ""
    allowed = set(result.get("sources") or [])
    cited = citation_sources(answer)
    unknown_cites = cited - allowed
    has_any_cite = bool(cited) or "[source:" in answer.lower()
    grounded = (not unknown_cites) and (has_any_cite or "do not know" in answer.lower())
    return {
        "grounded": grounded,
        "allowed_sources": sorted(allowed),
        "cited_sources": sorted(cited),
        "unknown_citations": sorted(unknown_cites),
        "answer_preview": answer[:500],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    add_role_argument(parser)
    args = parser.parse_args()
    report = grounding_report(args.query, user_role=role_from_args(args))
    print("grounded:", report["grounded"])
    print("allowed:", report["allowed_sources"])
    print("cited:", report["cited_sources"])
    if report["unknown_citations"]:
        print("unknown citations:", report["unknown_citations"])
    print("\n", report["answer_preview"])


if __name__ == "__main__":
    main()