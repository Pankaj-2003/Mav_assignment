"""
Hybrid Retrieval Engine for Telecom 3GPP Standards (Release 18).

Combines:
1. Pre-retrieval Specification & Release metadata filtering
2. Okapi BM25 Lexical Keyword Search (preserves telecom abbreviations like 5QI, S-NSSAI, PFCP)
3. Dense Vector Search using BAAI/bge-small-en-v1.5 via Qdrant Vector Database
4. Reciprocal Rank Fusion (RRF with k=60)
"""

import math
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional
import numpy as np
from sentence_transformers import SentenceTransformer

from src.config import (
    SPEC_CONFIGS,
    EMBEDDING_MODEL_NAME,
    EMBEDDINGS_CACHE_DIR,
    BM25_TOP_K,
    DENSE_TOP_K,
    RRF_K
)
from src.vector_store import QdrantVectorStore


class TelecomTokenizer:
    """
    Tokenizer tailored for 3GPP telecom standards.
    Preserves clause numbers (§5.2.2.1), 3GPP spec names (TS 23.501),
    hyphenated slice names (S-NSSAI, SST-1), and interface names (N2, N3, N4, N6).
    """

    TOKEN_REGEX = re.compile(
        r'[A-Za-z0-9]+(?:[-_/][A-Za-z0-9]+)*|'
        r'§\s*\d+(?:\.\d+)*|'
        r'TS\s*\d{2}\.\d{3}',
        re.IGNORECASE
    )

    @classmethod
    def tokenize(cls, text: str) -> List[str]:
        if not text:
            return []
        matches = cls.TOKEN_REGEX.findall(text)
        return [m.lower().replace(" ", "") for m in matches if len(m) > 1]


class BM25Searcher:
    """
    Okapi BM25 Implementation with parameters k1=1.5, b=0.75.
    Indexes the entire 3GPP chunk corpus.
    """

    def __init__(self, corpus: List[Dict[str, Any]], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus = corpus
        self.doc_len: List[int] = []
        self.avg_doc_len: float = 0.0
        self.doc_freqs: Dict[str, int] = {}
        self.idf: Dict[str, float] = {}
        self.doc_term_freqs: List[Dict[str, int]] = []
        self._build_index()

    def _build_index(self):
        total_len = 0
        num_docs = len(self.corpus)

        for doc in self.corpus:
            text = f"{doc['spec']} §{doc['clause']} {doc['title']}\n{doc['content']}"
            tokens = TelecomTokenizer.tokenize(text)
            self.doc_len.append(len(tokens))
            total_len += len(tokens)

            tf = {}
            for t in tokens:
                tf[t] = tf.get(t, 0) + 1
            self.doc_term_freqs.append(tf)

            for t in set(tokens):
                self.doc_freqs[t] = self.doc_freqs.get(t, 0) + 1

        self.avg_doc_len = (total_len / num_docs) if num_docs > 0 else 1.0

        for term, df in self.doc_freqs.items():
            self.idf[term] = math.log(1.0 + (num_docs - df + 0.5) / (df + 0.5))

    def score(self, query_tokens: List[str], doc_idx: int) -> float:
        score = 0.0
        doc_tf = self.doc_term_freqs[doc_idx]
        d_len = self.doc_len[doc_idx]

        for token in query_tokens:
            if token not in doc_tf:
                continue
            tf = doc_tf[token]
            idf = self.idf.get(token, 0.0)
            numerator = tf * (self.k1 + 1.0)
            denominator = tf + self.k1 * (1.0 - self.b + self.b * (d_len / self.avg_doc_len))
            score += idf * (numerator / denominator)

        return score

    def search(self, query: str, candidate_indices: List[int], top_k: int = BM25_TOP_K) -> List[Tuple[int, float]]:
        q_tokens = TelecomTokenizer.tokenize(query)
        scores = []
        for doc_id in candidate_indices:
            s = self.score(q_tokens, doc_id)
            scores.append((doc_id, s))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


class DenseVectorSearcher:
    """
    Dense Vector Searcher using BAAI/bge-small-en-v1.5 and Hosted Qdrant Cloud.
    """

    def __init__(self, corpus: List[Dict[str, Any]], model_name: str = EMBEDDING_MODEL_NAME):
        self.corpus = corpus
        self.model_name = model_name
        self.model = SentenceTransformer(self.model_name)
        self.model.max_seq_length = 128
        self.qdrant = QdrantVectorStore()

    def search(
        self,
        query: str,
        spec_filter: Optional[str] = None,
        release_filter: Optional[str] = None,
        top_k: int = DENSE_TOP_K
    ) -> List[Tuple[int, float]]:
        """
        Embeds query with bge-small in 5ms and executes metadata-filtered vector search in Qdrant Cloud.
        """
        q_vec = self.model.encode(query, normalize_embeddings=True)
        qdrant_results = self.qdrant.search(
            query_vector=q_vec,
            spec_filter=spec_filter,
            release_filter=release_filter,
            top_k=top_k
        )
        return [(idx, score) for idx, score, payload in qdrant_results]


class HybridRetriever:
    """
    Coordinates Pre-Retrieval Filtering, BM25 Search, Qdrant Vector Search, and RRF Rank Fusion.
    """

    def __init__(self):
        self.corpus: List[Dict[str, Any]] = []
        self._load_corpus()
        self.bm25 = BM25Searcher(self.corpus)
        self.dense = DenseVectorSearcher(self.corpus)

    def _load_corpus(self):
        self.corpus = []
        for cfg in SPEC_CONFIGS:
            json_path = Path(cfg["processed_json"])
            if json_path.exists():
                with open(json_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                    self.corpus.extend(chunks)
        print(f"[HybridRetriever] Loaded {len(self.corpus)} chunks into retrieval system.")

    def filter_candidates(self, spec_filter: Optional[str] = None, release_filter: Optional[str] = None) -> List[int]:
        candidates = []
        for idx, doc in enumerate(self.corpus):
            if spec_filter and spec_filter not in ("All", "ALL"):
                if spec_filter not in doc["spec"]:
                    continue
            if release_filter and release_filter not in ("All", "ALL"):
                if release_filter != doc["release"]:
                    continue
            candidates.append(idx)
        return candidates

    def retrieve_candidates(
        self,
        query: str,
        spec_filter: Optional[str] = None,
        release_filter: Optional[str] = None,
        max_candidates: int = 30
    ) -> List[Dict[str, Any]]:
        candidate_indices = self.filter_candidates(spec_filter, release_filter)
        if not candidate_indices:
            return []

        # 1. BM25 Search
        bm25_top = self.bm25.search(query, candidate_indices, top_k=BM25_TOP_K)
        bm25_ranks = {doc_id: rank + 1 for rank, (doc_id, score) in enumerate(bm25_top)}
        bm25_scores = {doc_id: score for doc_id, score in bm25_top}

        # 2. Qdrant Vector Search (Filtered natively in Qdrant Cloud)
        dense_top = self.dense.search(
            query=query,
            spec_filter=spec_filter,
            release_filter=release_filter,
            top_k=DENSE_TOP_K
        )
        dense_ranks = {doc_id: rank + 1 for rank, (doc_id, score) in enumerate(dense_top)}
        dense_scores = {doc_id: score for doc_id, score in dense_top}

        # 3. Candidate Union
        retrieved_set = set(bm25_ranks.keys()).union(set(dense_ranks.keys()))

        # 4. RRF Rank Fusion: 1 / (60 + rank_bm25) + 1 / (60 + rank_dense)
        fused_scores = []
        for doc_id in retrieved_set:
            b_rank = bm25_ranks.get(doc_id, 100)
            d_rank = dense_ranks.get(doc_id, 100)

            rrf_score = (1.0 / (RRF_K + b_rank)) + (1.0 / (RRF_K + d_rank))
            fused_scores.append((doc_id, rrf_score, b_rank, bm25_scores.get(doc_id, 0.0), d_rank, dense_scores.get(doc_id, 0.0)))

        fused_scores.sort(key=lambda x: x[1], reverse=True)

        top_candidates = []
        for doc_id, rrf, b_rank, b_sc, d_rank, d_sc in fused_scores[:max_candidates]:
            chunk_data = dict(self.corpus[doc_id])
            chunk_data["rrf_score"] = round(rrf, 5)
            chunk_data["bm25_rank"] = b_rank if b_rank < 100 else None
            chunk_data["bm25_score"] = round(b_sc, 3)
            chunk_data["dense_rank"] = d_rank if d_rank < 100 else None
            chunk_data["dense_score"] = round(d_sc, 3)
            top_candidates.append(chunk_data)

        return top_candidates
