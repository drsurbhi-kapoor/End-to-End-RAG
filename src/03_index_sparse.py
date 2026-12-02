"""Build BM25 sparse index from chunks.jsonl."""

from __future__ import annotations

import argparse
import json
import pickle

from rank_bm25 import BM25Okapi

from bm25_tokenize import tokenize
from config import BM25_PATH, CHUNKS_PATH, INDEX_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if BM25_PATH.is_file() and not args.rebuild:
        print(f"BM25 exists at {BM25_PATH} (use --rebuild)")
        return
    if not CHUNKS_PATH.is_file():
        raise SystemExit("Run 01_ingest.py first")
    rows: list[dict] = []
    corpus_tokens: list[list[str]] = []
    with CHUNKS_PATH.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows.append(row)
            corpus_tokens.append(tokenize(row["text"]))
    bm25 = BM25Okapi(corpus_tokens)
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    with BM25_PATH.open("wb") as f:
        pickle.dump({"bm25": bm25, "rows": rows}, f)
    print(f"Saved BM25 ({len(rows)} chunks) -> {BM25_PATH}")


if __name__ == "__main__":
    main()