"""Paths and shared clients for the RAG engineering lab."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
INDEX_DIR = DATA_DIR / "index"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
VERSION_MANIFEST_PATH = DATA_DIR / "version_manifest.json"
GOLDEN_PATH = DATA_DIR / "golden_dataset.jsonl"
FAISS_DIR = INDEX_DIR / "faiss"
BM25_PATH = INDEX_DIR / "bm25.pkl"

load_dotenv(PROJECT_ROOT / ".env")
load_dotenv(PROJECT_ROOT.parent / "blog_agent" / ".env", override=False)

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))
DENSE_TOP_K = int(os.getenv("DENSE_TOP_K", "12"))
SPARSE_TOP_K = int(os.getenv("SPARSE_TOP_K", "12"))
# Fetch extra dense hits so role filtering still fills top_k before RRF/rerank.
DENSE_FETCH_K = int(os.getenv("DENSE_FETCH_K", str(max(DENSE_TOP_K * 5, 40))))
HYBRID_TOP_K = int(os.getenv("HYBRID_TOP_K", "8"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "4"))
MIN_RERANK_SCORE = float(os.getenv("MIN_RERANK_SCORE", "-5.0"))

_DEFAULT_SENSITIVE = "confidential_executive_compensation"
SENSITIVE_SOURCE_SLUGS = frozenset(
    s.strip()
    for s in os.getenv("SENSITIVE_SOURCE_SLUGS", _DEFAULT_SENSITIVE).split(",")
    if s.strip()
)

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
CHAT_MODEL = os.getenv("CHAT_MODEL", "openrouter/free")


def get_embeddings():
    key = (os.getenv("OPENROUTER_API_KEY") or os.getenv("OPENAI_API_KEY") or "").strip()
    if key:
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        )
    from langchain_community.embeddings import HuggingFaceEmbeddings

    local_model = os.getenv("LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    print(f"Using local embeddings: {local_model}")
    return HuggingFaceEmbeddings(model_name=local_model)


def get_llm():
    from langchain_groq import ChatGroq
    from langchain_openai import ChatOpenAI

    groq = (os.getenv("GROQ_API_KEY") or "").strip()
    if groq:
        return ChatGroq(model="openai/gpt-oss-120b", temperature=0.2)
    key = (os.getenv("OPENROUTER_API_KEY") or "").strip()
    if not key:
        raise RuntimeError("Set GROQ_API_KEY or OPENROUTER_API_KEY in .env")
    return ChatOpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=key,
        model=CHAT_MODEL,
        temperature=0.2,
    )