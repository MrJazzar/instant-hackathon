"""
chunker.py – Text cleaning and word-level chunking with overlap.
"""
import re
import hashlib


def clean_text(text: str) -> str:
    """Remove PDF artefacts and normalise whitespace."""
    if not text:
        return ""
    # Remove soft hyphens
    text = text.replace("\u00ad", "")
    # Rejoin words split across lines: "treat-\nment" -> "treatment"
    text = re.sub(r"(?<=[A-Za-z])-\s*\n\s*(?=[a-z])", "", text)
    # Collapse multiple spaces/tabs into one
    text = re.sub(r"[ \t]+", " ", text)
    # Preserve paragraph breaks (double newline)
    text = re.sub(r"\n[ \t]*\n+", "\n\n", text)
    # Collapse single newlines into spaces
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    return text.strip()


def chunk_text(text: str, chunk_size: int = 250, overlap: int = 50) -> list[str]:
    """Split *text* into overlapping word-level chunks."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be non-negative and smaller than chunk_size")

    words = text.split()
    chunks: list[str] = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunks.append(" ".join(words[start:end]))
        start += chunk_size - overlap
    return chunks


def build_chunks(
    documents: list[dict],
    chunk_size: int = 250,
    overlap: int = 50,
) -> list[dict]:
    """
    Clean and chunk every page-document.

    Returns a list of chunk dicts:
        {"id", "text", "source", "chunk_number", "page_number"}
    """
    chunks: list[dict] = []
    for doc in documents:
        cleaned = clean_text(doc["text"])
        for i, chunk_text_val in enumerate(chunk_text(cleaned, chunk_size, overlap)):
            chunk_id = hashlib.sha1(
                f"{doc['source']}:{doc['page_number']}:{i}:{chunk_text_val}".encode("utf-8")
            ).hexdigest()
            chunks.append(
                {
                    "id": chunk_id,
                    "text": chunk_text_val,
                    "source": doc["source"],
                    "chunk_number": i,
                    "page_number": doc["page_number"],
                    "image_path": doc.get("image_path"),
                }
            )
    return chunks
