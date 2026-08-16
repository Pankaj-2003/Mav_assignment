"""
Transformer Cross-Encoder Re-Ranking Engine for Telecom 3GPP Standards (Release 18).

Uses high-efficiency Neural Cross-Encoder (cross-encoder/ms-marco-MiniLM-L-6-v2, ~80 MB)
to perform deep pairwise cross-attention scoring between the query and candidate clauses.
Re-ranks the candidate pool (Top-25 to 30) down to the Top-5 most relevant evidence clauses.
"""

from typing import List, Dict, Any
import numpy as np
import torch
from sentence_transformers import CrossEncoder

from src.config import RERANKER_MODEL_NAME, RERANK_TOP_K


class CrossEncoderReranker:
    """
    Evaluates deep cross-attention relevance scores for (query, document) pairs using Neural Cross-Encoder.
    """

    def __init__(self, model_name: str = RERANKER_MODEL_NAME, top_k: int = RERANK_TOP_K):
        self.model_name = model_name
        self.top_k = top_k
        print(f"[CrossEncoderReranker] Loading Transformer Cross-Encoder Model: {self.model_name} (80 MB)...")
        self.model = CrossEncoder(self.model_name)
        print(f"[CrossEncoderReranker] Cross-Encoder loaded successfully.")

    def rerank(self, query: str, candidate_chunks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Re-ranks candidate chunks against the query using cross-attention neural inference.
        Returns the top_k chunks sorted by cross-encoder score.
        """
        if not candidate_chunks:
            return []

        pairs = [
            (query, f"{c['spec']} §{c['clause']} {c['title']}\n{c['content'][:600]}")
            for c in candidate_chunks
        ]

        with torch.inference_mode():
            raw_scores = self.model.predict(pairs, batch_size=16)

        scores = 1.0 / (1.0 + np.exp(-np.array(raw_scores, dtype=np.float32)))

        for i, c in enumerate(candidate_chunks):
            c["rerank_score"] = round(float(scores[i]), 4)

        ranked_chunks = sorted(candidate_chunks, key=lambda x: x["rerank_score"], reverse=True)
        return ranked_chunks[:self.top_k]
