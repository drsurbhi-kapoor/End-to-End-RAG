"""Wire project LLM / embeddings into Ragas evaluators."""

from __future__ import annotations

from config import get_embeddings, get_llm


def get_ragas_llm():
    from ragas.llms import LangchainLLMWrapper

    return LangchainLLMWrapper(get_llm())


def get_ragas_embeddings():
    from ragas.embeddings import LangchainEmbeddingsWrapper

    return LangchainEmbeddingsWrapper(get_embeddings())