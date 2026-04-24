"""
ingestion.py — PDF loading, chunking, embedding, and storing into ChromaDB.
Uses Google Generative AI embeddings.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List

import fitz  # PyMuPDF
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHROMA_PERSIST_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)


def _get_embeddings(api_key: str) -> GoogleGenerativeAIEmbeddings:
    """Return a Google embedding function using the configured model."""
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,
        google_api_key=api_key,
    )


def get_vector_store(api_key: str) -> Chroma:
    """Return (or create) the persistent ChromaDB vector store."""
    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=_get_embeddings(api_key),
        persist_directory=CHROMA_PERSIST_DIR,
    )


# ── PDF parsing ──────────────────────────────────────────────────────────────

def parse_pdf(file_path: str) -> List[Document]:
    """
    Extract text from a PDF page-by-page using PyMuPDF.
    Each page becomes one LangChain Document with metadata.
    Falls back to pdfplumber when PyMuPDF returns empty text.
    """
    docs: List[Document] = []
    filename = Path(file_path).name

    try:
        pdf = fitz.open(file_path)
        for page_num, page in enumerate(pdf, start=1):
            text = page.get_text()
            if text.strip():
                docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": filename,
                            "page": page_num,
                        },
                    )
                )
        pdf.close()
    except Exception as e:
        # Fallback: try pdfplumber
        try:
            import pdfplumber

            with pdfplumber.open(file_path) as pdf_pb:
                for page_num, page in enumerate(pdf_pb.pages, start=1):
                    text = page.extract_text() or ""
                    if text.strip():
                        docs.append(
                            Document(
                                page_content=text,
                                metadata={
                                    "source": filename,
                                    "page": page_num,
                                },
                            )
                        )
        except Exception as inner:
            raise RuntimeError(
                f"Failed to parse '{filename}' with both PyMuPDF and pdfplumber: "
                f"{e} / {inner}"
            )

    if not docs:
        raise ValueError(f"No extractable text found in '{filename}'.")

    return docs


# ── Chunking ─────────────────────────────────────────────────────────────────

def chunk_documents(documents: List[Document]) -> List[Document]:
    """Split documents into smaller chunks while preserving metadata."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


# ── Ingestion pipeline ──────────────────────────────────────────────────────

def _content_hash(text: str) -> str:
    """Deterministic hash so we can deduplicate chunks."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def ingest_pdf(file_path: str, api_key: str) -> int:
    """
    Full pipeline: parse → chunk → embed → store.
    Returns the number of new chunks added.
    """
    raw_docs = parse_pdf(file_path)
    chunks = chunk_documents(raw_docs)

    # Assign stable IDs to avoid re-inserting duplicate chunks
    ids = [
        f"{chunk.metadata['source']}_p{chunk.metadata['page']}_{_content_hash(chunk.page_content)}"
        for chunk in chunks
    ]

    store = get_vector_store(api_key)

    # Filter out IDs already present
    existing = set()
    try:
        existing_data = store.get(ids=ids)
        if existing_data and existing_data.get("ids"):
            existing = set(existing_data["ids"])
    except Exception:
        pass  # collection may not exist yet

    new_chunks = [c for c, cid in zip(chunks, ids) if cid not in existing]
    new_ids = [cid for cid in ids if cid not in existing]

    if new_chunks:
        store.add_documents(documents=new_chunks, ids=new_ids)

    return len(new_chunks)


# ── Metadata helpers ─────────────────────────────────────────────────────────

def list_ingested_documents(api_key: str) -> List[str]:
    """Return a sorted list of unique source filenames in the store."""
    store = get_vector_store(api_key)
    try:
        data = store.get()
        if data and data.get("metadatas"):
            sources = {m.get("source", "unknown") for m in data["metadatas"]}
            return sorted(sources)
    except Exception:
        pass
    return []


def reset_vector_store() -> None:
    """Delete the ChromaDB persist directory entirely."""
    import shutil

    path = Path(CHROMA_PERSIST_DIR)
    if path.exists():
        shutil.rmtree(path)
