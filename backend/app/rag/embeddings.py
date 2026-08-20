"""
embeddings.py – HuggingFace Inference API embedding wrapper.
"""
import logging

import numpy as np
from huggingface_hub import InferenceClient

logger = logging.getLogger(__name__)


class HFAPIEmbeddings:
    """
    LangChain-compatible embedding class that calls the HF Inference API.
    Compatible with langchain_chroma.Chroma(embedding_function=...).
    """

    def __init__(self, hf_client: InferenceClient, model_name: str) -> None:
        self._client = hf_client
        self._model = model_name

    def _embed(self, text: str) -> list[float]:
        raw = self._client.feature_extraction(text, model=self._model)
        return np.asarray(raw).flatten().tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)
