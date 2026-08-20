"""
retriever.py – Hybrid retriever (vector 70% + BM25 30%) and reranker-based retrieval.
"""
import logging
import math

import chromadb
from langchain_chroma import Chroma
from langchain_classic.retrievers import EnsembleRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from sentence_transformers import CrossEncoder

from .embeddings import HFAPIEmbeddings

logger = logging.getLogger(__name__)


def build_hybrid_retriever(
    vectorstore: Chroma,
    langchain_docs: list[Document],
    k: int = 3,
) -> EnsembleRetriever:
    """Return an EnsembleRetriever combining dense vector search and BM25."""
    vector_retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    bm25_retriever = BM25Retriever.from_documents(
        langchain_docs,
        k=k,
        preprocess_func=lambda text: text.lower().split(),
    )
    return EnsembleRetriever(
        retrievers=[vector_retriever, bm25_retriever],
        weights=[0.7, 0.3],
    )


def _sigmoid(value: float) -> float:
    return 1.0 / (1.0 + math.exp(-float(value)))


def retrieve_and_rerank(
    question: str,
    collection: chromadb.Collection,
    reranker: CrossEncoder,
    embedding_model: HFAPIEmbeddings,
    n_candidates: int = 10,
    k: int = 3,
) -> tuple[list[dict], float]:
    """
    Retrieve *n_candidates* from ChromaDB, rerank with a CrossEncoder,
    and return the top-*k* evidence chunks with confidence scores.

    Returns
    -------
    evidence   – list of dicts with keys: text, source, page_number,
                 chunk_number, reranker_score, confidence
    confidence – sigmoid-normalised score of the top-ranked chunk
    """
    query_embedding = embedding_model.embed_query(question)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=n_candidates,
        include=["documents", "metadatas", "distances"],
    )

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    if not documents:
        return [], 0.0

    pairs = [(question, doc) for doc in documents]
    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(documents, metadatas, scores),
        key=lambda item: float(item[2]),
        reverse=True,
    )

    evidence = [
        {
            "text": doc,
            "source": meta.get("source"),
            "page_number": meta.get("page_number"),
            "chunk_number": meta.get("chunk_number"),
            "image_path": meta.get("image_path") or None,
            "reranker_score": float(score),
            "confidence": _sigmoid(score),
        }
        for doc, meta, score in ranked[:k]
    ]

    top_confidence = evidence[0]["confidence"] if evidence else 0.0
    return evidence, top_confidence
