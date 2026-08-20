"""
reranker.py – CrossEncoder reranker model.
"""
from sentence_transformers import CrossEncoder

def build_reranker(model_name: str) -> CrossEncoder:
    """Build and return the CrossEncoder reranker model."""
    return CrossEncoder(model_name)
