# 🔬 AI Research Assistant — RAG-Powered PDF Q&A (Google Gemini)

A fully local **Retrieval-Augmented Generation** application that lets you upload research PDFs, index them into a persistent vector store, and ask natural-language questions with **cited source chunks**. Powered by **Google Gemini**.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Streamlit UI                             │
│  ┌────────────┐   ┌──────────────────────────────────────────┐  │
│  │  Sidebar    │   │              Chat Area                   │  │
│  │  ─ API Key  │   │  User ➜ Question                        │  │
│  │  ─ Upload   │   │  Bot  ➜ Answer + [View Sources]         │  │
│  │  ─ Docs     │   │                                          │  │
│  │  ─ Reset    │   │                                          │  │
│  └─────┬──────┘   └────────────────┬─────────────────────────┘  │
│        │                           │                             │
└────────┼───────────────────────────┼─────────────────────────────┘
         │ ingest                    │ query
         ▼                           ▼
┌──────────────────┐       ┌──────────────────────┐
│  rag/ingestion   │       │    rag/chain          │
│  ─ Parse PDF     │       │    ─ Build prompt     │
│  ─ Chunk text    │       │    ─ Inject context   │
│  ─ Embed + store │       │    ─ Call Gemini      │
└────────┬─────────┘       └──────────┬───────────┘
         │                            │ retrieve
         ▼                            ▼
┌─────────────────────────────────────────────────┐
│               ChromaDB (persistent)             │
│         Google embedding-001 vectors            │
└─────────────────────────────────────────────────┘
```

---

## Project Structure

```
project/
├── app.py                  # Streamlit main app
├── rag/
│   ├── __init__.py
│   ├── ingestion.py        # PDF loading, chunking, embedding, storing
│   ├── retriever.py        # Query the vector store, return top-k chunks
│   └── chain.py            # RAG chain using LangChain LCEL + Gemini
├── config.py               # All constants (chunk size, model names, paths)
├── requirements.txt        # Dependencies with pinned versions
├── .env                    # Your Google API key (create this yourself)
└── README.md               # ← you are here
```

---

## Quick Start

### 1. Enter the project directory

```bash
cd project
```

### 2. Create a virtual environment

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Add your Google API key

Get a **free** API key at [aistudio.google.com](https://aistudio.google.com).

Create a `.env` file in the project root:

```
GOOGLE_API_KEY=your-key-here
```

Or enter it in the sidebar text-input when the app starts.

### 5. Run the app

```bash
streamlit run app.py
```

The app will open at **http://localhost:8501**.

---

## Usage Guide

| Step | Action |
|------|--------|
| 1 | **Upload PDFs** — drag-and-drop one or more PDFs in the sidebar |
| 2 | **Ingest** — click *Process & Ingest* to parse, chunk, embed, and store |
| 3 | **Ask** — type a question in the chat input at the bottom |
| 4 | **Read** — the assistant answers with cited sources (expand *View Sources*) |
| 5 | **Reset** — click *Reset Vector Store* to clear all data and start fresh |

---

## Example Questions

After uploading a research paper you might try:

- "What is the main contribution of this paper?"
- "Summarise the methodology used in the experiments."
- "What datasets were used for evaluation?"
- "What are the limitations mentioned by the authors?"
- "Compare the results of Table 2 with the baseline."
- "What future work do the authors propose?"

---

## Configuration (`config.py`)

| Constant | Default | Purpose |
|----------|---------|---------|
| `CHUNK_SIZE` | 1000 | Characters per chunk |
| `CHUNK_OVERLAP` | 200 | Overlap between chunks |
| `EMBEDDING_MODEL` | `models/embedding-001` | Google embedding model |
| `LLM_MODEL` | `gemini-1.5-flash` | Gemini chat model |
| `TOP_K` | 5 | Chunks retrieved per query |
| `MEMORY_WINDOW_SIZE` | 5 | Chat turns kept in memory |

---

## Troubleshooting

| Issue | Fix |
|-------|-----|
| `GOOGLE_API_KEY` not found | Create `.env` or enter key in sidebar |
| `No extractable text` error | PDF may be scanned/image-based — use an OCR PDF |
| `chromadb` import error | Run `pip install -r requirements.txt` |
| Port 8501 in use | Run `streamlit run app.py --server.port 8502` |

---

## License

MIT — use freely for personal and commercial projects.
