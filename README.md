# Optic Evidence

Optic Evidence is a safety-first Retrieval-Augmented Generation (RAG) assistant for glaucoma research. It searches trusted glaucoma PDFs, reranks the retrieved chunks, and generates concise answers with traceable document and page citations.

## What It Provides

- Hybrid retrieval: semantic vector search plus BM25 keyword search.
- CrossEncoder reranking for the final evidence order.
- Grounded Gemini answers using only retrieved context and page images when available.
- Safety handling for unsafe, ambiguous, out-of-scope, and insufficient-evidence questions.
- Retrieval evaluation on returned chunks: Precision@K, Recall@K, F1@K, MRR, NDCG@K, and confidence diagnostics.
- PDF upload and indexing through the web interface.
- Persistent conversation sessions stored in SQLite and restorable from the History page.

## Architecture

1. `pdfplumber` extracts page text, tables, and optional page images.
2. The chunker creates overlapping evidence chunks with source and page metadata.
3. ChromaDB stores embeddings; BM25 provides keyword retrieval.
4. The ensemble retriever combines semantic and keyword results.
5. A CrossEncoder reranks candidates and assigns confidence scores.
6. The safety layer checks the original and rewritten question.
7. Gemini generates an answer from the retrieved context only.
8. FastAPI exposes the API and serves the vanilla HTML/CSS/JavaScript frontend.

## Requirements

- Python 3.11 or newer recommended.
- A Gemini API key for answer generation.
- A Hugging Face token for inference API embeddings.
- Internet access on first startup to download model metadata and call the providers.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

On macOS/Linux, activate the environment with `source .venv/bin/activate`.

## Configuration

Copy `.env.example` to `.env` and replace the placeholders. Never commit `.env` or paste real tokens into source code or notebooks.

```powershell
Copy-Item .env.example .env
```

Important settings include `GEMINI_API_KEY`, `HF_TOKEN`, `LLM_MODEL_NAME`, `EMBEDDING_MODEL_NAME`, `RERANKER_MODEL_NAME`, `RETRIEVAL_K`, and `MAX_MEMORY_TURNS`.

## Documents and Data

Place glaucoma PDF files in `backend/data/`. PDFs, extracted caches, ChromaDB files, page images, and `sessions.db` are intentionally ignored by Git because they are generated or may contain private material.

The application creates these files automatically:

- `backend/data/.chroma/`: persistent vector store.
- `backend/data/.documents_cache.json`: PDF extraction cache.
- `backend/data/.page_images/`: optional multimodal page images.
- `backend/data/sessions.db`: persistent session and message history.

## Run

From the `glaucoma-rag` directory:

```powershell
python run.py
```

Open [http://localhost:8000](http://localhost:8000). The first startup can take time while models initialize. Do not start a second copy while port `8000` is already in use.

## API Endpoints

- `GET /api/health`: backend status and indexed chunk count.
- `POST /api/chat`: answer a question for a session.
- `POST /api/upload`: upload and index a PDF.
- `GET /api/sessions`: list saved sessions.
- `GET /api/history/{session_id}`: load a session's messages.
- `DELETE /api/history/{session_id}`: delete a session and its messages.

## Evaluation Notes

When explicit relevance labels are available, the evaluator uses them. Otherwise, returned chunks are classified using `confidence >= retrieval_score_threshold` so the interface can show metrics for the current retrieval run. This is a transparent retrieval-quality proxy, not a substitute for a manually curated qrels benchmark.

## Safety

The assistant is an educational evidence tool, not a diagnostic or treatment service. It refuses patient-specific diagnosis, prescription, dosage, and stop-medication requests. It also refuses out-of-scope questions and falls back when retrieved evidence is insufficient.

## Project Layout

```text
backend/app/       FastAPI application, routes, RAG pipeline, safety, and storage
backend/data/      PDFs and generated local data (ignored by Git)
frontend/          Static web interface
run.py             Development entry point
requirements.txt   Python dependencies
```
