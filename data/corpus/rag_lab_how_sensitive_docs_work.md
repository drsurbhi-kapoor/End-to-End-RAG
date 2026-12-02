AUDIENCE: employee | hr_leadership

# RAG lab — what happens when sensitive lines exist in the corpus?

**Classification:** PUBLIC (meta guide for this project)

## The problem
If `confidential_executive_compensation.md` is indexed like any other file, *"What is the CTO salary?"* can pull restricted chunks into the LLM context. The model may **quote ₹2.40 Cr** unless you filter retrieval.

## Controls
1. **Roles on documents** — `AUDIENCE: employee | hr_leadership` at top of each markdown file.
2. **Filter before ranking** — dense/BM25 candidates filtered in `04_hybrid_search.py` *before* RRF and rerank.
3. **Query policy** — employees asking for CTO/CEO salary get a refusal even if public chunks exist (`08_guardrails.py`).
4. Lab override `ALLOW_SENSITIVE_RETRIEVAL=true` disables role filter (demo only).

## Try it
```powershell
python 05_rerank.py --role employee "What is the CTO salary?"
python 05_rerank.py --role hr_leadership "What is the CTO salary?"
python 08_guardrails.py --role employee "What is the CTO salary?"
```