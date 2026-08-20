"""Shared runtime construction for the document retrieval pipeline."""
import logging

from google import genai

from .llm import build_llm_chain
from .pipeline import RAGPipeline
from .reranker import build_reranker
from .retriever import build_hybrid_retriever
from .vectorstore import build_langchain_docs, build_vectorstore

logger = logging.getLogger(__name__)


def build_runtime_pipeline(settings, chunks: list[dict]) -> RAGPipeline | None:
    """Build the live RAG pipeline, or return None when it cannot be used yet."""
    if not settings.gemini_api_key or not chunks:
        return None

    llm_client = genai.Client(api_key=settings.gemini_api_key)

    from langchain_community.embeddings import HuggingFaceEmbeddings

    logger.info("Loading local embedding model: %s", settings.embedding_model_name)
    embedding_model = HuggingFaceEmbeddings(model_name=settings.embedding_model_name)
    reranker = build_reranker(settings.reranker_model_name)

    settings.vectorstore_dir.mkdir(parents=True, exist_ok=True)
    chroma_client, collection, vectorstore = build_vectorstore(
        chunks,
        embedding_model,
        persist_directory=str(settings.vectorstore_dir),
    )
    langchain_docs = build_langchain_docs(chunks)
    build_hybrid_retriever(vectorstore, langchain_docs, k=settings.retrieval_k)

    pipeline_config = {
        "retrieval_k": settings.retrieval_k,
        "n_candidates": settings.n_candidates,
        "retrieval_score_threshold": settings.retrieval_score_threshold,
    }

    return RAGPipeline(
        llm_client=llm_client,
        llm_model_name=settings.llm_model_name,
        collection=collection,
        reranker=reranker,
        embedding_model=embedding_model,
        rag_chain=build_llm_chain(llm_client, settings.llm_model_name),
        config=pipeline_config,
    )
