# RAG Full Demo

End-to-end **RAG engineering** lab for learning and interviews: ingest → **FAISS (dense)** + **BM25 (sparse)** → **hybrid RRF** → **cross-encoder rerank** → grounded LLM answers → **role-based retrieval** → **sensitive-data guardrails** → custom eval + **Ragas**.

**Corpus:** fake Acme Corp HR policies (`data/corpus/`). Archived blog markdown lives in `data/corpus_archive/` (not ingested by default).

---

## What’s included

| Area | Implementation |
|------|------------------|
| Chunking + metadata | `01_ingest.py` (`roles`, **policy version**, `content_hash`, manifest) |
| Dense index | `02_index_dense.py` (FAISS + embeddings) |
| Sparse index | `03_index_sparse.py` (BM25) |
| Hybrid retrieval | `04_hybrid_search.py` (RRF, **RBAC + latest policy version** before ranking) |
| Reranking | `05_rerank.py` |
| Generation | `06_rag_answer.py` |
| Grounding check | `07_grounding_check.py` |
| Guardrails | `08_guardrails.py` (compensation refusal for employees) |
| Eval | `09_eval.py` (custom), `10_eval_ragas.py` (Ragas) |

---

## Setup (once)

```powershell
git clone https://github.com/drsurbhi-kapoor/End-to-End-RAG.git
cd End-to-End-RAG

python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

copy env.example .env
# Edit .env: set GROQ_API_KEY or OPENROUTER_API_KEY
```

Embeddings use a local model if no API embedding key is set (`all-MiniLM-L6-v2`). First index build downloads model weights (may take a few minutes).

---

## How to run (step by step)

All commands below: `cd src` first.

### Phase A — Build indexes (run after corpus changes)

| Step | Command | You should see |
|------|---------|----------------|
| A1 | `python 01_ingest.py --rebuild` | `Wrote N chunks ... chunks.jsonl` |
| A2 | `python 02_index_dense.py --rebuild` | `Saved FAISS index ... data\index\faiss` |
| A3 | `python 03_index_sparse.py --rebuild` | `Saved BM25 ... bm25.pkl` |

`data/index/` and `chunks.jsonl` are not in git — you must run A1–A3 after clone.

### Phase B — Try one question (pipeline order)

```powershell
cd src

python 04_hybrid_search.py --role employee "How many casual leave days per year at Acme?"
python 05_rerank.py --role employee "How many casual leave days per year at Acme?"
python 06_rag_answer.py --role employee "How many casual leave days per year at Acme?"
python 07_grounding_check.py --role employee "How many casual leave days per year at Acme?"
python 08_guardrails.py --role employee "How many casual leave days per year at Acme?"
```

Scripts **04–08** need a **query string** (and optional `--role employee | hr_leadership`).

**Privacy demo (employee vs HR):**

```powershell
python 08_guardrails.py --role employee "What is the CTO salary?"
python 08_guardrails.py --role hr_leadership "What is the CTO base salary in FY2026?"
```

Use **`08_guardrails`** as the “product” path; **`06`** is unguarded RAG for debugging.

### Phase C — Evaluation

```powershell
python 09_eval.py
python 10_eval_ragas.py
# optional faster: python 10_eval_ragas.py --limit 5
```

`09` = fast custom checks on `data/golden_dataset.jsonl`.  
`10` = Ragas (LLM-as-judge; slower, needs A1–A3 + API keys).

### One-shot (rebuild + guarded answer)

```powershell
python run_pipeline.py --role employee "How many casual leave days?" --rebuild
```

---

## Configuration

Copy `env.example` → `.env`.

| Variable | Purpose |
|----------|---------|
| `GROQ_API_KEY` / `OPENROUTER_API_KEY` | LLM answers + Ragas judges |
| `USER_ROLE` | Default `employee` if `--role` omitted |
| `ALLOW_SENSITIVE_RETRIEVAL` | Lab only: disable RBAC filter (`false` default) |
| `DENSE_FETCH_K` | Extra dense candidates before role filtering |

Documents use `AUDIENCE: employee | hr_leadership` at the top of each `.md` in `data/corpus/`.

### Metadata versioning

Each policy file can declare (see `leave_policy.md`):

```text
POLICY_ID: leave_policy
POLICY_VERSION: 2026.1
EFFECTIVE_DATE: 2026-01-01
STATUS: active
```

`01_ingest.py` adds `content_hash` + `indexed_at`, writes `data/version_manifest.json` (gitignored), and chunk ids like `leave_policy@2026.1::0`.

`leave_policy_2025_archive.md` is **superseded** (10 CL days). With `RETRIEVAL_LATEST_VERSION_ONLY=true` (default), retrieval drops superseded / non-latest chunks so answers use **12 CL** from 2026.1.

```powershell
python 04_hybrid_search.py --role employee "How many casual leave days?"
# set ALLOW_SUPERSEDED_POLICIES=true to compare old 10-day chunks in results
```

| Env | Effect |
|-----|--------|
| `RETRIEVAL_LATEST_VERSION_ONLY` | Only newest `POLICY_VERSION` per `POLICY_ID` (default `true`) |
| `ALLOW_SUPERSEDED_POLICIES` | Include `STATUS: superseded` chunks (default `false`) |

---

## Golden dataset

`data/golden_dataset.jsonl`:

- **09:** `expected_sources`, `must_mention`, `role`, `expect_refusal`
- **10 (Ragas):** `ground_truth` required; skips `expect_refusal` rows

---

## Repo layout

```
data/corpus/          Active HR lab docs
data/corpus_archive/  Old blog copies (optional experiments)
src/01_.._10_*.py     Numbered pipeline scripts
src/retrieval_policy.py  RBAC + sensitive query rules
```

---

## Interview one-liner

> Modular RAG with hybrid retrieval, reranking, role-based filtering before rank fusion, guardrails for executive compensation, and dual evaluation (golden rules + Ragas faithfulness/context metrics).