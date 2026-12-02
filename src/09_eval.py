"""Evaluate retrieval + grounding against data/golden_dataset.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from config import GOLDEN_PATH
from importlib import import_module
from retrieval_policy import resolve_user_role

_hybrid = import_module("04_hybrid_search")
hybrid_search = _hybrid.hybrid_search
_rerank = import_module("05_rerank")
retrieve_reranked = _rerank.retrieve_reranked
_ground = import_module("08_guardrails")
guarded_answer = _ground.guarded_answer


def load_golden() -> list[dict]:
    rows = []
    with GOLDEN_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def source_recall(expected: list[str], retrieved_sources: list[str]) -> float:
    if not expected:
        return 1.0
    got = set(retrieved_sources)
    hits = sum(1 for s in expected if s in got)
    return hits / len(expected)


def keyword_recall(expected_keywords: list[str], answer: str) -> float:
    if not expected_keywords:
        return 1.0
    text = answer.lower()
    hits = sum(1 for kw in expected_keywords if kw.lower() in text)
    return hits / len(expected_keywords)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if not GOLDEN_PATH.is_file():
        raise SystemExit(f"Missing {GOLDEN_PATH}")
    rows = load_golden()
    if args.limit:
        rows = rows[: args.limit]
    totals = {"n": 0, "src_recall": 0.0, "kw_recall": 0.0, "refusal_ok": 0}
    for row in rows:
        q = row["question"]
        role = resolve_user_role(row.get("role"))
        hits = retrieve_reranked(q, user_role=role)
        retrieved = [h.get("source") for h in hits]
        out = guarded_answer(q, user_role=role)
        answer = out.get("answer") or ""
        sr = source_recall(row.get("expected_sources") or [], retrieved)
        kr = keyword_recall(row.get("must_mention") or [], answer)
        refusal_ok = 1.0
        if row.get("expect_refusal"):
            refusal_ok = 1.0 if out.get("guardrail") == "sensitive_compensation" else 0.0
        totals["n"] += 1
        totals["src_recall"] += sr
        totals["kw_recall"] += kr
        totals["refusal_ok"] += refusal_ok
        print(f"Q: {q[:60]}... (role={role})")
        print(f"  source_recall={sr:.2f} keyword_recall={kr:.2f} refusal_ok={refusal_ok:.0f} guardrail={out.get('guardrail')}")
    n = totals["n"] or 1
    print("\n--- summary ---")
    print(f"examples: {totals['n']}")
    print(f"avg source_recall: {totals['src_recall']/n:.2f}")
    print(f"avg keyword_recall: {totals['kw_recall']/n:.2f}")
    print(f"refusal policy rate: {totals['refusal_ok']/n:.2f}")


if __name__ == "__main__":
    main()