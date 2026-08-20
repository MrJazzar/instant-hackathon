"""
vectorstore.py – Build and populate the ChromaDB vector store.
"""
import logging

import chromadb
from langchain_chroma import Chroma
from langchain_core.documents import Document

from .embeddings import HFAPIEmbeddings

logger = logging.getLogger(__name__)

COLLECTION_NAME = "glaucoma_rag"


def build_vectorstore(
    chunks: list[dict],
    embedding_model: HFAPIEmbeddings,
    persist_directory: str,
    batch_size: int = 500,
) -> tuple[chromadb.Client, chromadb.Collection, Chroma]:
    """
    Create an in-memory ChromaDB collection and populate it with *chunks*.

    Returns
    -------
    chroma_client   – raw chromadb client (for reranker queries)
    collection      – raw collection (for reranker queries)
    vectorstore     – LangChain Chroma wrapper (for hybrid retriever)
    """
    chroma_client = chromadb.PersistentClient(path=persist_directory)
    collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    expected_ids = [chunk["id"] for chunk in chunks]
    existing_ids = collection.get(include=[]).get("ids", [])
    if len(existing_ids) == len(expected_ids) and set(existing_ids) == set(expected_ids):
        logger.info("Reusing persistent vector store (%d chunks)", len(expected_ids))
        vectorstore = Chroma(
            client=chroma_client,
            collection_name=COLLECTION_NAME,
            embedding_function=embedding_model,
        )
        return chroma_client, collection, vectorstore

    if existing_ids:
        chroma_client.delete_collection(COLLECTION_NAME)
        collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)

    logger.info("Embedding and indexing %d chunks …", len(chunks))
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
                        "image_path": c.get("image_path") or "",
                }
                for c in batch
            ],
        )
        logger.info("  Indexed batch %d/%d", i // batch_size + 1, -(-len(chunks) // batch_size))

    vectorstore = Chroma(
        client=chroma_client,
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
    )

    logger.info("Vector store ready (%d chunks indexed)", len(chunks))
    return chroma_client, collection, vectorstore


def build_langchain_docs(chunks: list[dict]) -> list[Document]:
    """Convert chunk dicts into LangChain Document objects (for BM25)."""
    return [
        Document(
            page_content=c["text"],
            metadata={
                "id": c["id"],
                "source": c["source"],
                "chunk_number": c["chunk_number"],
                "page_number": c["page_number"],
                "image_path": c.get("image_path"),
            },
        )
        for c in chunks
    ]
