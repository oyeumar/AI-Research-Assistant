"""
app.py — Streamlit frontend for the AI Research Assistant (Google Gemini).
"""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from config import SOURCE_DISPLAY_COUNT, UPLOAD_DIR
from rag.chain import get_rag_response
from rag.ingestion import ingest_pdf, list_ingested_documents, reset_vector_store

# ── Load environment ─────────────────────────────────────────────────────────
load_dotenv()

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ─── Google Font ─── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* ─── Global ─── */
    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }

    /* ─── Hide default Streamlit branding ─── */
    #MainMenu, footer, header { visibility: hidden; }

    /* ─── Sidebar ─── */
    section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #0d0b1a 0%, #151330 40%, #1c1a3a 100%);
    }
    section[data-testid="stSidebar"] .stMarkdown,
    section[data-testid="stSidebar"] .stCaption,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] li {
        color: #c8c4e6 !important;
    }
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3 {
        color: #ece8ff !important;
    }

    /* sidebar dividers */
    section[data-testid="stSidebar"] hr {
        border-color: rgba(255,255,255,0.08) !important;
        margin: 0.6rem 0 !important;
    }

    /* ─── Main area background ─── */
    .stApp {
        background: linear-gradient(160deg, #fafafe 0%, #f0eef9 50%, #e8e4f5 100%);
    }

    /* ─── Chat messages ─── */
    .stChatMessage {
        border-radius: 14px;
        margin-bottom: 0.4rem;
        backdrop-filter: blur(6px);
    }

    /* ─── Source card ─── */
    .source-card {
        background: linear-gradient(135deg, #1c1b33 0%, #252344 100%);
        border-left: 4px solid #7c5cfc;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
        color: #d0d0e0;
        font-size: 0.85rem;
        line-height: 1.6;
        transition: transform 0.15s ease;
    }
    .source-card:hover {
        transform: translateX(4px);
    }
    .source-card strong {
        color: #a78bfa;
        font-size: 0.88rem;
    }

    /* ─── Feature pills ─── */
    .metric-pill {
        display: inline-block;
        background: rgba(124, 92, 252, 0.12);
        color: #7c5cfc;
        padding: 5px 16px;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: 600;
        margin-right: 8px;
        margin-bottom: 6px;
        border: 1px solid rgba(124, 92, 252, 0.2);
    }

    /* ─── Welcome hero ─── */
    .welcome-hero {
        text-align: center;
        padding: 60px 20px 40px;
        color: #3a3660;
    }
    .welcome-hero h2 {
        font-size: 1.6rem;
        font-weight: 700;
        margin-bottom: 8px;
        color: #2a2555;
    }
    .welcome-hero p {
        font-size: 1rem;
        color: #6e6a8a;
        max-width: 480px;
        margin: 0 auto;
        line-height: 1.6;
    }

    /* ─── Sidebar doc item ─── */
    .doc-item {
        background: rgba(255,255,255,0.06);
        border-radius: 8px;
        padding: 8px 12px;
        margin-bottom: 4px;
        font-size: 0.85rem;
        color: #b8b4d4 !important;
        border: 1px solid rgba(255,255,255,0.05);
    }

    /* ─── Sidebar buttons ─── */
    section[data-testid="stSidebar"] .stButton > button {
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    section[data-testid="stSidebar"] .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(124,92,252,0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Session state defaults ───────────────────────────────────────────────────
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []        # list of (human, ai) tuples
if "messages" not in st.session_state:
    st.session_state.messages = []            # streamlit chat display dicts
if "ingested_docs" not in st.session_state:
    st.session_state.ingested_docs = []


# ── Helpers ──────────────────────────────────────────────────────────────────

def _resolve_api_key() -> str | None:
    """Return the Google API key from env or sidebar input."""
    key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not key:
        key = os.getenv("GEMINI_API_KEY", "").strip()

    # Support quoted .env values like GOOGLE_API_KEY='...'
    if (key.startswith("\"") and key.endswith("\"")) or (
        key.startswith("'") and key.endswith("'")
    ):
        key = key[1:-1].strip()

    if key:
        return key
    return st.session_state.get("sidebar_api_key", "").strip() or None


def _save_uploaded_file(uploaded_file) -> str:
    """Persist an uploaded file to disk and return the path."""
    dest_dir = Path(UPLOAD_DIR)
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest_path = dest_dir / uploaded_file.name
    dest_path.write_bytes(uploaded_file.getvalue())
    return str(dest_path)


def _refresh_doc_list(api_key: str) -> None:
    """Update the cached list of ingested document names."""
    st.session_state.ingested_docs = list_ingested_documents(api_key)


def _get_google_api_error_message(exc: Exception) -> str | None:
    """Map common Google API setup failures to a friendly UI message."""
    message = str(exc)

    if "API key expired" in message:
        return (
            "❌ Your Google API key has expired. Create a new key in AI Studio, "
            "update `.env`, and restart the app."
        )

    if "API key not valid" in message or "API_KEY_INVALID" in message:
        return (
            "❌ The Google API key is invalid. Replace it in `.env` with a valid "
            "Gemini API key from AI Studio, then restart the app."
        )

    if "is not found for API version" in message and "embedContent" in message:
        return (
            "❌ The configured embedding model is unavailable for your API access. "
            "Use a supported Gemini embedding model or regenerate your key."
        )

    return None


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🔬 Research Assistant")
    st.caption("Upload PDFs · Ask questions · Get cited answers")
    st.markdown("---")

    # ── API key ──────────────────────────────────────────────────────────────
    env_key = os.getenv("GOOGLE_API_KEY", "")
    if env_key:
        st.success("🔑 API key loaded from .env", icon="✅")
    else:
        st.info("🔑 Get a free key at [aistudio.google.com](https://aistudio.google.com)")
        st.text_input(
            "Google API Key",
            type="password",
            key="sidebar_api_key",
            placeholder="Paste your Gemini API key…",
        )

    api_key = _resolve_api_key()

    st.markdown("---")

    # ── File uploader ────────────────────────────────────────────────────────
    st.markdown("### 📄 Upload Documents")
    uploaded_files = st.file_uploader(
        "Choose PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        label_visibility="collapsed",
    )

    if uploaded_files and api_key:
        if st.button("⚡ Process & Ingest", use_container_width=True, type="primary"):
            total_chunks = 0
            for uf in uploaded_files:
                with st.spinner(f"Processing {uf.name}…"):
                    try:
                        saved = _save_uploaded_file(uf)
                        added = ingest_pdf(saved, api_key)
                        total_chunks += added
                    except Exception as exc:
                        friendly_msg = _get_google_api_error_message(exc)
                        if friendly_msg:
                            st.error(friendly_msg)
                            st.stop()
                        st.error(f"❌ {uf.name}: {exc}")
            if total_chunks:
                st.success(f"✅ Added {total_chunks} new chunks")
            else:
                st.info("Already up to date.")
            _refresh_doc_list(api_key)

    st.markdown("---")

    # ── Ingested documents ───────────────────────────────────────────────────
    st.markdown("### 📚 Documents")

    if api_key:
        if not st.session_state.ingested_docs:
            _refresh_doc_list(api_key)

        if st.session_state.ingested_docs:
            for doc_name in st.session_state.ingested_docs:
                st.markdown(
                    f"<div class='doc-item'>📝 {doc_name}</div>",
                    unsafe_allow_html=True,
                )
        else:
            st.caption("No documents ingested yet.")
    else:
        st.caption("Add API key to get started.")

    st.markdown("---")

    # ── Reset ────────────────────────────────────────────────────────────────
    if st.button("🗑️ Reset Vector Store", use_container_width=True):
        try:
            reset_vector_store()
            st.session_state.ingested_docs = []
            st.session_state.chat_history = []
            st.session_state.messages = []
            st.success("Vector store cleared.")
            st.rerun()
        except PermissionError:
            st.error(
                "Vector store is currently locked by another process. "
                "Stop running ingestion/query actions and try reset again."
            )


# ══════════════════════════════════════════════════════════════════════════════
# MAIN AREA
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("# 🔬 AI Research Assistant")
st.markdown(
    "<span class='metric-pill'>⚡ Gemini-Powered</span>"
    "<span class='metric-pill'>📄 PDF Q&A</span>"
    "<span class='metric-pill'>📎 Source Citations</span>",
    unsafe_allow_html=True,
)

# ── Welcome hero (shown when no messages yet) ────────────────────────────────
if not st.session_state.messages:
    st.markdown(
        """
        <div class="welcome-hero">
            <h2>Welcome! Upload a PDF to get started.</h2>
            <p>
                Upload research papers, reports, or any PDF in the sidebar.
                Then ask questions and get answers with cited sources.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Display existing messages ────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📎 View Sources"):
                for src in msg["sources"]:
                    st.markdown(
                        f"<div class='source-card'>"
                        f"<strong>{src['source']} — Page {src['page']}</strong><br/>"
                        f"{src['text'][:500]}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

# ── Chat input ───────────────────────────────────────────────────────────────
if question := st.chat_input("Ask a question about your documents…"):
    # Guard: API key
    if not api_key:
        st.error(
            "⚠️ **Google API key missing.** Add `GOOGLE_API_KEY` to a `.env` file "
            "in the project root, or paste it in the sidebar. "
            "Get a free key at [aistudio.google.com](https://aistudio.google.com)"
        )
        st.stop()

    # Guard: no documents
    if not st.session_state.ingested_docs:
        _refresh_doc_list(api_key)
    if not st.session_state.ingested_docs:
        st.warning("📂 Please upload and ingest at least one PDF first.")
        st.stop()

    # Show user message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Generate answer
    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            try:
                answer, source_docs = get_rag_response(
                    question,
                    st.session_state.chat_history,
                    api_key,
                )
            except Exception as exc:
                friendly_msg = _get_google_api_error_message(exc)
                if friendly_msg:
                    st.error(friendly_msg)
                    st.stop()
                st.error(f"❌ An error occurred: {exc}")
                st.stop()

        st.markdown(answer)

        # Source expander
        sources_data = []
        for doc in source_docs[:SOURCE_DISPLAY_COUNT]:
            sources_data.append(
                {
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", "?"),
                    "text": doc.page_content,
                }
            )

        if sources_data:
            with st.expander("📎 View Sources"):
                for src in sources_data:
                    st.markdown(
                        f"<div class='source-card'>"
                        f"<strong>{src['source']} — Page {src['page']}</strong><br/>"
                        f"{src['text'][:500]}"
                        f"</div>",
                        unsafe_allow_html=True,
                    )

        # Persist to session
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": sources_data}
        )
        st.session_state.chat_history.append((question, answer))
