"""Retrieval and answer guardrails before calling the LLM."""

from __future__ import annotations

import argparse
from typing import Any

from cli_roles import add_role_argument, role_from_args
from config import MIN_RERANK_SCORE, RERANK_TOP_K
from importlib import import_module
from retrieval_policy import REFUSAL_SENSITIVE, sensitive_query_blocked

_rerank = import_module("05_rerank")
retrieve_reranked = _rerank.retrieve_reranked
_rag = import_module("06_rag_answer")
answer_query = _rag.answer_query

REFUSAL = "I could not find reliable context for that question in the indexed corpus."


def apply_retrieval_guardrails(query: str, user_role: str | None = None) -> dict[str, Any]:
    hits = retrieve_reranked(query, user_role=user_role)
    if sensitive_query_blocked(query, user_role or "employee", hits):
        return {"allowed": False, "reason": "sensitive_compensation", "hits": []}
    if not hits:
        return {"allowed": False, "reason": "empty_retrieval", "hits": []}
    top = hits[0].get("rerank_score", 0.0)
    if top < MIN_RERANK_SCORE:
        return {"allowed": False, "reason": "low_rerank_score", "hits": hits[:3]}
    if len(hits) < 1:
        return {"allowed": False, "reason": "insufficient_hits", "hits": hits}
    return {"allowed": True, "reason": "ok", "hits": hits[:RERANK_TOP_K]}


def guarded_answer(query: str, user_role: str | None = None) -> dict[str, Any]:
    check = apply_retrieval_guardrails(query, user_role=user_role)
    if not check["allowed"]:
        refusal = REFUSAL_SENSITIVE if check["reason"] == "sensitive_compensation" else REFUSAL
        return {
            "answer": refusal,
            "sources": [],
            "guardrail": check["reason"],
            "contexts": check.get("hits") or [],
        }
    # Temporarily skip second retrieval: reuse hits from guardrail
    from config import get_llm
    from importlib import import_module as im

    rag = im("06_rag_answer")
    context = rag.build_context(check["hits"])
    llm = get_llm()
    from langchain_core.messages import HumanMessage, SystemMessage

    msg = llm.invoke(
        [
            SystemMessage(content=rag.SYSTEM),
            HumanMessage(content=f"Question:\n{query}\n\nContext:\n{context}"),
        ]
    )
    sources = list({h.get("source") for h in check["hits"] if h.get("source")})
    return {
        "answer": msg.content,
        "sources": sources,
        "guardrail": "ok",
        "contexts": check["hits"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    add_role_argument(parser)
    args = parser.parse_args()
    role = role_from_args(args)
    print(f"user_role={role}")
    out = guarded_answer(args.query, user_role=role)
    print("guardrail:", out.get("guardrail"))
    print("sources:", out.get("sources"))
    print(out["answer"])


if __name__ == "__main__":
    main()