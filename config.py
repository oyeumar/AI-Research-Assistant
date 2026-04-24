"""
config.py — Central configuration for the AI Research Assistant.
All magic numbers and constants live here. Uses Google Gemini.
"""

from pathlib import Path

# ── Paths ────────────────────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent
CHROMA_PERSIST_DIR = str(PROJECT_ROOT / "vector_store")
UPLOAD_DIR = str(PROJECT_ROOT / "uploads")

# ── Chunking ─────────────────────────────────────────────────────────────────
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# ── Embedding (Google) ───────────────────────────────────────────────────────
EMBEDDING_MODEL = "models/gemini-embedding-001"

# ── LLM (Gemini) ─────────────────────────────────────────────────────────────
LLM_MODEL = "gemini-1.5-flash"
LLM_TEMPERATURE = 0.2

# ── Retrieval ────────────────────────────────────────────────────────────────
TOP_K = 5                    # chunks sent to retriever
SOURCE_DISPLAY_COUNT = 3     # chunks shown in the UI expander

# ── Memory ───────────────────────────────────────────────────────────────────
MEMORY_WINDOW_SIZE = 5       # last N conversation turns kept

# ── ChromaDB ─────────────────────────────────────────────────────────────────
COLLECTION_NAME = "research_docs"

# ── System prompt ────────────────────────────────────────────────────────────
SYSTEM_PROMPT = (
    "You are a helpful research assistant. Answer based ONLY on the provided "
    "context. If the answer is not in the context, say 'I could not find this "
    "in the uploaded documents.' Always be concise."
)
