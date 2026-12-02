"""Retrieve (hybrid + rerank) and generate a grounded answer with citations."""

from __future__ import annotations

import argparse

from langchain_core.messages import HumanMessage, SystemMessage

from cli_roles import add_role_argument, role_from_args
from config import get_llm
from importlib import import_module

_rerank = import_module("05_rerank")
retrieve_reranked = _rerank.retrieve_reranked


SYSTEM = """You are a careful technical assistant.
Answer ONLY using the provided context. If context is insufficient, say you do not know.
Cite sources inline as [source: <slug>] matching the context headers.
Do not invent papers, URLs, or names not in the context."""


def build_context(hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        slug = h.get("source", f"chunk{i}")
        meta = h.get("metadata") or {}
        ver = meta.get("policy_version")
        header = f"### Context {i} [source: {slug}"
        if ver:
            header += f" | policy_version: {ver}"
        header += "]\n"
        blocks.append(header + h["text"])
    return "\n\n".join(blocks)


def answer_query(query: str, user_role: str | None = None) -> dict:
    hits = retrieve_reranked(query, user_role=user_role)
    if not hits:
        return {"answer": "No retrieved context. Refusing to guess.", "sources": [], "contexts": []}
    context = build_context(hits)
    llm = get_llm()
    msg = llm.invoke(
        [
            SystemMessage(content=SYSTEM),
            HumanMessage(content=f"Question:\n{query}\n\nContext:\n{context}"),
        ]
    )
    sources = list({h.get("source") for h in hits if h.get("source")})
    return {
        "answer": msg.content,
        "sources": sources,
        "contexts": hits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query", type=str)
    add_role_argument(parser)
    args = parser.parse_args()
    role = role_from_args(args)
    print(f"user_role={role}")
    result = answer_query(args.query, user_role=role)
    print("Sources:", ", ".join(result["sources"]))
    print("\n" + result["answer"])


if __name__ == "__main__":
    main()