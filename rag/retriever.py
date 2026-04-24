"""
retriever.py — Query the ChromaDB vector store and return top-k chunks.
"""

from __future__ import annotations

from typing import List

from langchain_core.documents import Document

from config import TOP_K
from rag.ingestion import get_vector_store


def retrieve_chunks(query: str, api_key: str, top_k: int = TOP_K) -> List[Document]:
    """
    Perform a similarity search against the vector store.
    Returns the top-k most relevant Document chunks.
    """
    store = get_vector_store(api_key)
    results = store.similarity_search(query, k=top_k)
    return results


def format_context(docs: List[Document]) -> str:
    """
    Combine retrieved chunks into a single context string
    that will be injected into the LLM prompt.
    """
    parts: List[str] = []
    for i, doc in enumerate(docs, start=1):
        source = doc.metadata.get("source", "unknown")
        page = doc.metadata.get("page", "?")
        parts.append(
            f"[Source {i}: {source}, Page {page}]\n{doc.page_content}"
        )
    return "\n\n---\n\n".join(parts)
