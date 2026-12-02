"""
Ragas evaluation on golden_dataset.jsonl.

Builds a HuggingFace Dataset with:
  question, answer, contexts (retrieved chunk texts), ground_truth

Runs faithfulness, answer_relevancy, context_precision, context_recall.
Rows with expect_refusal are skipped (use 09_eval for policy checks).

Requires GROQ_API_KEY or OPENROUTER_API_KEY (Ragas metrics call an LLM judge).
"""

from __future__ import annotations

import argparse
import json

import nest_asyncio
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)

from config import GOLDEN_PATH
from importlib import import_module
from ragas_setup import get_ragas_embeddings, get_ragas_llm
from retrieval_policy import resolve_user_role

nest_asyncio.apply()

_rerank = import_module("05_rerank")
retrieve_reranked = _rerank.retrieve_reranked
_rag = import_module("06_rag_answer")
answer_query = _rag.answer_query


def load_golden() -> list[dict]:
    rows = []
    with GOLDEN_PATH.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_eval_rows(rows: list[dict], limit: int = 0) -> list[dict]:
    selected = rows[:limit] if limit else rows
    out = []
    skipped = 0
    for row in selected:
        if row.get("expect_refusal"):
            skipped += 1
            continue
        gt = (row.get("ground_truth") or "").strip()
        if not gt:
            skipped += 1
            continue
        q = row["question"]
        role = resolve_user_role(row.get("role"))
        hits = retrieve_reranked(q, user_role=role)
        contexts = [h.get("text") or "" for h in hits if h.get("text")]
        if not contexts:
            print(f"skip (no contexts): {q[:50]}...")
            skipped += 1
            continue
        gen = answer_query(q, user_role=role)
        answer = (gen.get("answer") or "").strip()
        out.append(
            {
                "question": q,
                "answer": answer,
                "contexts": contexts,
                "ground_truth": gt,
                "role": role,
            }
        )
    print(f"Ragas eval rows: {len(out)} (skipped {skipped})")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Ragas metrics on golden_dataset.jsonl")
    parser.add_argument("--limit", type=int, default=0, help="Max golden rows to consider")
    parser.add_argument(
        "--metrics",
        type=str,
        default="faithfulness,answer_relevancy,context_precision,context_recall",
        help="Comma-separated metric names",
    )
    args = parser.parse_args()
    if not GOLDEN_PATH.is_file():
        raise SystemExit(f"Missing {GOLDEN_PATH}")

    name_to_metric = {
        "faithfulness": faithfulness,
        "answer_relevancy": answer_relevancy,
        "context_precision": context_precision,
        "context_recall": context_recall,
    }
    metrics = []
    for part in args.metrics.split(","):
        name = part.strip().lower()
        if name in name_to_metric:
            metrics.append(name_to_metric[name])
    if not metrics:
        raise SystemExit("No valid metrics selected")

    rows = build_eval_rows(load_golden(), limit=args.limit)
    if not rows:
        raise SystemExit("No rows for Ragas (add ground_truth; check indexes with 02/03)")

    # Dataset: contexts must be list-of-lists (one list of chunk strings per question)
    dataset = Dataset.from_dict(
        {
            "question": [r["question"] for r in rows],
            "answer": [r["answer"] for r in rows],
            "contexts": [r["contexts"] for r in rows],
            "ground_truth": [r["ground_truth"] for r in rows],
        }
    )

    print(f"Running Ragas on {len(rows)} examples with metrics: {[m.name for m in metrics]}")
    print("(Each metric uses an LLM judge — may take a few minutes.)\n")

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=get_ragas_llm(),
        embeddings=get_ragas_embeddings(),
    )

    print("\n--- Ragas summary (0–1, higher is better) ---")
    print(result)
    try:
        df = result.to_pandas()
        print("\n--- per-metric means ---")
        print(df.mean(numeric_only=True))
    except Exception:
        pass

    print("\n--- rows (question / role / context count) ---")
    for r in rows:
        print(f"  [{r['role']}] {r['question'][:55]}...  contexts={len(r['contexts'])}")


if __name__ == "__main__":
    main()