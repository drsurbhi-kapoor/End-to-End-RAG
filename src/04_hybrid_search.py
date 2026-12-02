"""Hybrid retrieval: dense FAISS + BM25 merged with reciprocal rank fusion (RRF)."""



from __future__ import annotations



import argparse

import pickle

from collections import defaultdict

from typing import Any



from langchain_community.vectorstores import FAISS



from bm25_tokenize import tokenize
from cli_roles import add_role_argument, role_from_args

from config import (

    BM25_PATH,

    DENSE_FETCH_K,

    DENSE_TOP_K,

    FAISS_DIR,

    HYBRID_TOP_K,

    SPARSE_TOP_K,

    get_embeddings,

)

from retrieval_policy import payload_accessible, resolve_user_role





def reciprocal_rank_fusion(rank_lists: list[list[str]], k: int = 60) -> list[tuple[str, float]]:

    scores: dict[str, float] = defaultdict(float)

    for ranks in rank_lists:

        for rank, doc_id in enumerate(ranks):

            scores[doc_id] += 1.0 / (k + rank + 1)

    return sorted(scores.items(), key=lambda x: x[1], reverse=True)





def dense_search(query: str, k: int, user_role: str) -> list[tuple[str, float, dict]]:

    embeddings = get_embeddings()

    store = FAISS.load_local(str(FAISS_DIR), embeddings, allow_dangerous_deserialization=True)

    hits = store.similarity_search_with_score(query, k=DENSE_FETCH_K)

    out: list[tuple[str, float, dict]] = []

    for doc, score in hits:

        cid = doc.metadata.get("chunk_id") or doc.metadata.get("source", "")

        payload = {"text": doc.page_content, "metadata": doc.metadata}

        if not payload_accessible(payload, user_role):

            continue

        out.append((cid, float(score), payload))

        if len(out) >= k:

            break

    return out





def sparse_search(query: str, k: int, user_role: str) -> list[tuple[str, float, dict]]:

    with BM25_PATH.open("rb") as f:

        pack = pickle.load(f)

    bm25 = pack["bm25"]

    rows: list[dict] = pack["rows"]

    tokens = tokenize(query)

    scores = bm25.get_scores(tokens)

    ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    out = []

    for i in ranked:

        if scores[i] <= 0:

            break

        row = rows[i]

        payload = {"text": row["text"], "metadata": row["metadata"]}

        if not payload_accessible(payload, user_role):

            continue

        out.append((row["id"], float(scores[i]), payload))

        if len(out) >= k:

            break

    return out





def hybrid_search(query: str, top_k: int = HYBRID_TOP_K, user_role: str | None = None) -> list[dict[str, Any]]:

    role = resolve_user_role(user_role)

    dense_hits = dense_search(query, DENSE_TOP_K, role)

    sparse_hits = sparse_search(query, SPARSE_TOP_K, role)

    by_id: dict[str, dict] = {}

    dense_ids = []

    for cid, _score, payload in dense_hits:

        dense_ids.append(cid)

        by_id[cid] = payload

    sparse_ids = []

    for row_id, _score, payload in sparse_hits:

        sparse_ids.append(row_id)

        by_id.setdefault(row_id, payload)

    fused = reciprocal_rank_fusion([dense_ids, sparse_ids])[:top_k]

    results = []

    for chunk_id, rrf_score in fused:

        payload = by_id.get(chunk_id)

        if not payload:

            continue

        meta = payload.get("metadata") or {}

        results.append(

            {

                "chunk_id": chunk_id,

                "source": meta.get("source", chunk_id),

                "rrf_score": rrf_score,

                "text": payload["text"],

                "metadata": meta,

            }

        )

    return results





def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument("query", type=str)

    add_role_argument(parser)

    args = parser.parse_args()

    role = role_from_args(args)

    print(f"user_role={role}")

    for i, hit in enumerate(hybrid_search(args.query, user_role=role), start=1):

        print(f"[{i}] {hit['source']}  rrf={hit['rrf_score']:.4f}")

        print(hit["text"][:280].replace("\n", " ") + "...\n")





if __name__ == "__main__":

    main()
