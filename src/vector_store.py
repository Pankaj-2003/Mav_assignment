"""
Qdrant Vector Database Integration for Telecom 3GPP Standards (Release 18).

Supports:
- Hosted Qdrant Cloud (via QDRANT_URL & QDRANT_API_KEY)
- Local Embedded Qdrant (via local disk storage)
- Exact payload pre-filtering on Specification (TS 23.501, TS 23.502) and Release (Rel-18)
"""

import os
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels

from src.config import (
    QDRANT_URL,
    QDRANT_API_KEY,
    QDRANT_COLLECTION_NAME,
    QDRANT_LOCAL_DIR,
    DENSE_TOP_K
)


class QdrantVectorStore:
    """
    Manages vector indexing, payload storage, and similarity search in Qdrant Vector DB.
    """

    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: str = QDRANT_COLLECTION_NAME
    ):
        self.url = url if url is not None else QDRANT_URL
        self.api_key = api_key if api_key is not None else QDRANT_API_KEY
        self.collection_name = collection_name
        self.client = self._init_client()

    def _init_client(self) -> QdrantClient:
        """Connects to Hosted Qdrant Cloud or falls back to Embedded Qdrant."""
        if self.url and self.url.strip():
            print(f"[QdrantVectorStore] Connecting to Hosted Qdrant Cloud: {self.url}...")
            client = QdrantClient(
                url=self.url.strip(),
                api_key=self.api_key.strip() if self.api_key else None,
                timeout=60
            )
            print("[QdrantVectorStore] Successfully connected to Hosted Qdrant Cloud.")
            return client
        else:
            print(f"[QdrantVectorStore] No QDRANT_URL configured. Initializing Embedded Qdrant at: {QDRANT_LOCAL_DIR}...")
            client = QdrantClient(path=str(QDRANT_LOCAL_DIR))
            print("[QdrantVectorStore] Embedded Qdrant ready.")
            return client

    def collection_exists(self) -> bool:
        """Checks if the target collection exists in Qdrant."""
        try:
            collections = self.client.get_collections().collections
            return any(c.name == self.collection_name for c in collections)
        except Exception as e:
            print(f"[QdrantVectorStore] Notice checking collection: {e}")
            return False

    def init_collection(self, vector_size: int, recreate: bool = False):
        """Creates the collection with Cosine distance indexing."""
        exists = self.collection_exists()
        if exists and recreate:
            print(f"[QdrantVectorStore] Recreating collection '{self.collection_name}'...")
            self.client.delete_collection(self.collection_name)
            exists = False

        if not exists:
            print(f"[QdrantVectorStore] Creating collection '{self.collection_name}' (dim={vector_size}, distance=COSINE)...")
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=qmodels.VectorParams(
                    size=vector_size,
                    distance=qmodels.Distance.COSINE
                )
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="spec",
                field_schema=qmodels.PayloadSchemaType.KEYWORD
            )
            self.client.create_payload_index(
                collection_name=self.collection_name,
                field_name="release",
                field_schema=qmodels.PayloadSchemaType.KEYWORD
            )
            print(f"[QdrantVectorStore] Collection '{self.collection_name}' created successfully.")

    def upload_chunks(
        self,
        chunks: List[Dict[str, Any]],
        embeddings: np.ndarray,
        batch_size: int = 100
    ):
        """
        Uploads all chunks with vector embeddings and full metadata payload to Qdrant.
        """
        num_chunks = len(chunks)
        vector_dim = embeddings.shape[1]
        self.init_collection(vector_size=vector_dim, recreate=False)

        print(f"[QdrantVectorStore] Uploading {num_chunks} points to Qdrant collection '{self.collection_name}'...")

        points = []
        for idx, (chunk, emb) in enumerate(zip(chunks, embeddings)):
            payload = {
                "chunk_id": chunk.get("chunk_id", f"chunk-{idx}"),
                "spec": chunk.get("spec", ""),
                "release": chunk.get("release", "Rel-18"),
                "version": chunk.get("version", "18.12.0"),
                "clause": chunk.get("clause", ""),
                "title": chunk.get("title", ""),
                "pdf_page_start": chunk.get("pdf_page_start", 0),
                "pdf_page_end": chunk.get("pdf_page_end", 0),
                "content": chunk.get("content", ""),
                "corpus_idx": idx
            }

            points.append(
                qmodels.PointStruct(
                    id=idx,
                    vector=emb.tolist() if isinstance(emb, np.ndarray) else emb,
                    payload=payload
                )
            )

            if len(points) >= batch_size or idx == num_chunks - 1:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=points,
                    wait=True
                )
                print(f"[QdrantVectorStore] Uploaded points {idx - len(points) + 1}..{idx} / {num_chunks}")
                points = []

        print(f"[QdrantVectorStore] Successfully indexed all {num_chunks} points in Qdrant!")

    def search(
        self,
        query_vector: np.ndarray,
        spec_filter: Optional[str] = None,
        release_filter: Optional[str] = None,
        top_k: int = DENSE_TOP_K
    ) -> List[Tuple[int, float, Dict[str, Any]]]:
        """
        Executes metadata-filtered vector similarity search in Qdrant.
        Returns list of (corpus_idx, cosine_similarity_score, payload).
        """
        must_conditions = []

        if spec_filter and spec_filter not in ("All", "ALL"):
            must_conditions.append(
                qmodels.FieldCondition(
                    key="spec",
                    match=qmodels.MatchValue(value=spec_filter)
                )
            )

        if release_filter and release_filter not in ("All", "ALL"):
            must_conditions.append(
                qmodels.FieldCondition(
                    key="release",
                    match=qmodels.MatchValue(value=release_filter)
                )
            )

        query_filter = qmodels.Filter(must=must_conditions) if must_conditions else None
        q_vec = query_vector.tolist() if isinstance(query_vector, np.ndarray) else query_vector

        if hasattr(self.client, "search"):
            hits = self.client.search(
                collection_name=self.collection_name,
                query_vector=q_vec,
                query_filter=query_filter,
                limit=top_k
            )
        else:
            hits = self.client.query_points(
                collection_name=self.collection_name,
                query=q_vec,
                query_filter=query_filter,
                limit=top_k
            ).points

        results = []
        for hit in hits:
            payload = hit.payload or {}
            corpus_idx = payload.get("corpus_idx", int(hit.id))
            score = float(hit.score)
            results.append((corpus_idx, score, payload))

        return results
