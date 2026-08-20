import json
import logging
from pathlib import Path

import pdfplumber

logger = logging.getLogger(__name__)


def load_pdfs(data_dir: Path) -> list[dict]:
    """
    Load all PDF files from *data_dir* using pdfplumber to extract text and tables.

    Returns a list of page dicts:
        {"source": filename, "text": page_text, "page_number": int}
    """
    documents: list[dict] = []
    pdf_files = list(data_dir.glob("*.pdf"))
    cache_path = data_dir / ".documents_cache.json"
    signature = [
        {"name": path.name, "size": path.stat().st_size, "mtime_ns": path.stat().st_mtime_ns}
        for path in pdf_files
    ]

    if cache_path.exists():
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if cached.get("signature") == signature:
                logger.info("Loading %d pages from cache", len(cached["documents"]))
                return cached["documents"]
        except (OSError, ValueError, KeyError):
            logger.warning("Ignoring invalid PDF extraction cache")

    if not pdf_files:
        logger.warning("No PDF files found in %s", data_dir)
        return documents

    for pdf_path in pdf_files:
        logger.info("Loading %s", pdf_path.name)
        try:
            with pdfplumber.open(pdf_path) as pdf:
                for page_num, page in enumerate(pdf.pages, start=1):
                    image_dir = data_dir / ".page_images"
                    image_dir.mkdir(exist_ok=True)
                    image_path = image_dir / f"{pdf_path.stem}_{page_num}.png"
                    if not image_path.exists():
                        try:
                            page.to_image(resolution=110).save(str(image_path), format="PNG")
                        except Exception:
                            image_path = None
                    # Extract normal text
                    text = page.extract_text() or ""
                    
                    # Extract tables and format them as markdown-like strings
                    tables = page.extract_tables()
                    for table in tables:
                        if table:
                            text += "\n\n[Table Extracted]:\n"
                            for row in table:
                                # Filter out None values in cells
                                clean_row = [str(cell).replace("\n", " ") if cell else "" for cell in row]
                                text += " | ".join(clean_row) + "\n"
                    
                    if text.strip() or image_path:
                        documents.append(
                            {
                                "source": pdf_path.name,
                                "text": text.strip(),
                                "page_number": page_num,
                                "image_path": str(image_path) if image_path else None,
                            }
                        )
        except Exception:
            logger.exception("Failed to load %s", pdf_path.name)

    logger.info("Loaded %d pages from %d PDF(s)", len(documents), len(pdf_files))
    try:
        cache_path.write_text(
            json.dumps({"signature": signature, "documents": documents}, ensure_ascii=True),
            encoding="utf-8",
        )
    except OSError:
        logger.warning("Could not write PDF extraction cache")
    return documents
