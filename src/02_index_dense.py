"""Build FAISS dense index from chunks.jsonl."""

from __future__ import annotations

import argparse
import json

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document

from config import CHUNKS_PATH, FAISS_DIR, get_embeddings


def load_chunks() -> list[Document]:
    docs: list[Document] = []
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            meta = dict(row.get("metadata") or {})
            meta["chunk_id"] = row["id"]
            docs.append(Document(page_content=row["text"], metadata=meta))
    return docs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if FAISS_DIR.is_dir() and any(FAISS_DIR.iterdir()) and not args.rebuild:
        print(f"FAISS index exists at {FAISS_DIR} (use --rebuild)")
        return
    if not CHUNKS_PATH.is_file():
        raise SystemExit("Run 01_ingest.py first")
    docs = load_chunks()
    embeddings = get_embeddings()
    store = FAISS.from_documents(docs, embeddings)
    FAISS_DIR.mkdir(parents=True, exist_ok=True)
    store.save_local(str(FAISS_DIR))
    print(f"Saved FAISS index ({len(docs)} chunks) -> {FAISS_DIR}")


if __name__ == "__main__":
    main()