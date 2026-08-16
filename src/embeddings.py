"""
Neural & Cloud Embeddings Module for Telecom 3GPP Standards (Release 18).
Supports BAAI/bge-small-en-v1.5 (384-dim) and Google Gemini Embeddings.
"""

import os
from typing import List, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import EMBEDDING_MODEL_NAME


class DenseEmbedder:
    """
    Fast neural embedding generator using BAAI/bge-small-en-v1.5.
    """

    def __init__(self, model_name: str = EMBEDDING_MODEL_NAME):
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.model.max_seq_length = 128

    def embed_query(self, text: str) -> np.ndarray:
        return self.model.encode(text, normalize_embeddings=True)

    def embed_documents(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
