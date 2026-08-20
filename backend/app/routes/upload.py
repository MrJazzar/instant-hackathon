"""
upload.py - Endpoint to upload new PDFs dynamically.
"""
import logging
import shutil
from pathlib import Path
from fastapi import APIRouter, HTTPException, UploadFile, File, Request

from backend.app.rag.loader import load_pdfs
from backend.app.rag.chunker import build_chunks
from backend.app.rag.bootstrap import build_runtime_pipeline

logger = logging.getLogger(__name__)
router = APIRouter()

@router.post("/upload")
async def upload_document(request: Request, file: UploadFile = File(...)):
    """Upload a new PDF and index it in the RAG pipeline."""
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    config = request.app.state.config
    data_dir = config.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = data_dir / filename
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        logger.exception("Failed to save file")
        raise HTTPException(status_code=500, detail="Could not save file.")

    logger.info("Saved new file to %s. Starting indexing...", file_path)
    
    try:
        # We only load this specific file to avoid re-indexing existing ones
        import pdfplumber
        documents = []
        with pdfplumber.open(file_path) as pdf:
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                tables = page.extract_tables()
                for table in tables:
                    if table:
                        text += "\n\n[Table Extracted]:\n"
                        for row in table:
                            clean_row = [str(cell).replace("\n", " ") if cell else "" for cell in row]
                            text += " | ".join(clean_row) + "\n"
                
                if text.strip():
                    documents.append({
                        "source": filename,
                        "text": text.strip(),
                        "page_number": page_num,
                    })
        
        chunks = build_chunks(documents, chunk_size=config.chunk_size, overlap=config.chunk_overlap)
        
        if not chunks:
            return {"status": "ok", "message": "No extractable text found in file.", "chunks_indexed": 0}

        pipeline = request.app.state.pipeline
        if pipeline is None:
            if not config.gemini_api_key:
                raise HTTPException(
                    status_code=503,
                    detail="PDF saved, but indexing is unavailable because GEMINI_API_KEY is not configured.",
                )

            all_documents = load_pdfs(data_dir)
            all_chunks = build_chunks(
                all_documents,
                chunk_size=config.chunk_size,
                overlap=config.chunk_overlap,
            )
            request.app.state.pipeline = build_runtime_pipeline(config, all_chunks)
            request.app.state.docs_loaded = len(all_documents)
            request.app.state.chunks_indexed = len(all_chunks)
            request.app.state.chat_unavailable_reason = ""

            return {
                "status": "ok",
                "message": f"Successfully indexed {filename}",
                "chunks_indexed": len(all_chunks),
            }

        collection = pipeline.collection
        embedding_model = pipeline.embedding_model
        
        batch_size = 100
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            collection.add(
                ids=[c["id"] for c in batch],
                documents=[c["text"] for c in batch],
                embeddings=embedding_model.embed_documents([c["text"] for c in batch]),
                metadatas=[
                    {
                        "source": c["source"],
                        "chunk_number": c["chunk_number"],
                        "page_number": c["page_number"],
                    }
                    for c in batch
                ],
            )
            
        request.app.state.docs_loaded += 1
        request.app.state.chunks_indexed += len(chunks)
        
        return {
            "status": "ok",
            "message": f"Successfully indexed {filename}",
            "chunks_indexed": len(chunks)
        }

    except Exception as e:
        logger.exception("Failed to index file")
        raise HTTPException(status_code=500, detail=str(e))
