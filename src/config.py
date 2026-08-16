"""
Configuration settings for Telecom 3GPP Standards RAG System (Release 18).
"""

import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
EMBEDDINGS_CACHE_DIR = DATA_DIR / "embeddings"
QDRANT_LOCAL_DIR = DATA_DIR / "qdrant_db"

# Ensure directories exist
RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
EMBEDDINGS_CACHE_DIR.mkdir(parents=True, exist_ok=True)
QDRANT_LOCAL_DIR.mkdir(parents=True, exist_ok=True)

# Load .env file manually if present
env_file = BASE_DIR / ".env"
if env_file.exists():
    with open(env_file, "r", encoding="utf-8") as f:
        for line in f:
            line_str = line.strip()
            if line_str and not line_str.startswith("#") and "=" in line_str:
                k, v = line_str.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

# 3GPP Specification Targets
SPEC_CONFIGS = [
    {
        "spec": "TS 23.501",
        "title": "5G; System architecture for the 5G System (5GS)",
        "release": "Rel-18",
        "raw_pdf": RAW_DATA_DIR / "TS_23.501_Rel18.pdf",
        "processed_json": PROCESSED_DATA_DIR / "ts_23_501_rel18.json",
        "start_page": 30
    },
    {
        "spec": "TS 23.502",
        "title": "5G; Procedures for the 5G System (5GS)",
        "release": "Rel-18",
        "raw_pdf": RAW_DATA_DIR / "TS_23.502_Rel18.pdf",
        "processed_json": PROCESSED_DATA_DIR / "ts_23_502_rel18.json",
        "start_page": 30
    }
]

# Chunking Parameters
MAX_CHUNK_WORDS = 500
CHUNK_OVERLAP_WORDS = 75

# Qdrant Vector Database Settings (Hosted / Cloud)
QDRANT_URL = os.getenv("QDRANT_URL", "")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY", "")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "mavenir")

# Fast, Lightweight Neural Embeddings (130 MB, 384-dim, 10-second indexing)
EMBEDDING_MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384
RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"

# Retrieval Hyperparameters
DENSE_TOP_K = 20
BM25_TOP_K = 20
RRF_K = 60
RERANK_TOP_K = 5

# Step 3: LLM Generation Settings (Google Gemini 3.6 Flash)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash")

# Step 3: Calibrated Evidence Sufficiency Threshold
EVIDENCE_SUFFICIENCY_THRESHOLD = 0.15
