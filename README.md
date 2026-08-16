# 📡 3GPP Release 18 Grounded Telecom RAG Assistant

> **A production-grade, zero-hallucination Retrieval-Augmented Generation (RAG) system for 3GPP 5G Specifications (TS 23.501 & TS 23.502) featuring exact physical PDF page provenance, neural cross-encoder re-ranking, and sentence-level NLI entailment verification.**

---

## ⚡ Overview at a Glance

```
[User Query] 
     │
     ▼
[Telecom Tokenizer] ──► Preserves 5QI, QFI, S-NSSAI, AMF, UPF, §5.7.1.1
     │
     ├──────────────► [Okapi BM25 Lexical Search] (Top-20)
     └──────────────► [Hosted Qdrant Cloud Vector Search] (bge-small-en-v1.5, Top-20)
                             │
                             ▼
              [Reciprocal Rank Fusion (RRF k=60)]
                             │
                             ▼
              [Neural Cross-Encoder Re-Ranking] (ms-marco-MiniLM-L-6-v2) ──► Top-5 Clauses
                             │
                             ▼
              [Evidence Sufficiency Gate] (Score >= 0.15 + 50% Term Coverage)
                             │
                             ▼
              [Grounded Generation] (Gemini 3.6 Flash, temp=0.0) ──► 4-Field Citations
                             │
                             ▼
              [Sentence-Level NLI Entailment Auditor] (Gemini Critic)
                             │
                             ▼
              [Zero-Tolerance Guardrail]
                ├── 100% Entailed   ──►  VERIFIED_GROUNDED  (Deliver Answer)
                ├── Boundary/Missing ──►  SAFE_REFUSAL       (Safe Disclaimer)
                └── Unsupported      ──►  UNVERIFIED_SUPPRESSED (Block Hallucination)
```

---

## 🚀 Key Technical Highlights

| Component | Technology | Role & Impact |
| :--- | :--- | :--- |
| **Frontend UI** | **Pure Streamlit (`app.py`)** | 100% Python interactive web interface with metrics and audit accordions. |
| **Vector DB** | **Hosted Qdrant Cloud** | Cloud-native HNSW vector index with metadata payload filtering (**~0 MB local RAM overhead**). |
| **Hybrid Search** | **BM25 + Dense + RRF ($k=60$)** | Fuses keyword acronym matching with deep semantic vector similarity. |
| **Re-ranker** | **`ms-marco-MiniLM-L-6-v2`** | Neural cross-attention re-ranking down to Top-5 evidence clauses (**80 MB, <10ms latency**). |
| **Grounded LLM** | **`gemini-3.6-flash`** | Deterministic generation (`temp=0.0`) with mandatory `[TS XX.XXX \| Rel-18 \| §Y.Y \| PDF p.ZZ]` badges. |
| **Safety Verifier** | **Two-Tier NLI Critic** | Provenance metadata validation + sentence-by-sentence Natural Language Inference audit. |
| **Guardrail** | **Zero-Tolerance Gate** | Suppresses any response with $<100\%$ factual backing, preventing hallucinated specs. |

---

## 🛡️ UI Guardrail Status Badges Explained

When running queries in the Streamlit UI or CLI, the **Zero-Tolerance Safety Guardrail** assigns one of 3 distinct statuses:

| Status Badge | Meaning & Behavior | What You See in the UI |
| :--- | :--- | :--- |
| 🟢 **`VERIFIED_GROUNDED`** | **100% Entailed**: Every factual claim is verified true against the retrieved 3GPP excerpts. | Complete technical response with clickable citation badges and sentence audit logs. |
| 🟡 **`SAFE_REFUSAL`** | **Safe Boundary Enforced**: The query is out-of-domain or asks for details outside TS 23.501/502 (e.g., cryptographic keys in TS 33.501). The system **safely refuses to hallucinate** missing details. | Verified architectural facts + explicit 3GPP standard boundary disclaimer. |
| 🔴 **`UNVERIFIED_SUPPRESSED`** | **Hallucination Blocked**: The LLM produced an unverified statement or mismatched citation. | Output is **blocked**; raw authoritative 3GPP standard excerpts are displayed instead. |

---

## 🏃 Quickstart

### 1. Environment Setup
Add your credentials to `.env`:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
QDRANT_URL=https://your-cluster-id.us-west-2-0.aws.cloud.qdrant.io
QDRANT_API_KEY=your_qdrant_api_key_here
QDRANT_COLLECTION_NAME=mavenir
```

### 2. Launch the Streamlit Web UI
```bash
streamlit run app.py
```
👉 Open your browser at **[http://localhost:8501](http://localhost:8501)**

---

## 💻 CLI Usage

Ask any question directly from your terminal:
```bash
# Query QoS Flow identification
python3 run_query.py "How is the 5G QoS Flow identified and what are 5QI characteristics?"

# Query Registration Procedures
python3 run_query.py "Explain the 5G Registration Procedure step by step"

# Query Handover Trigger Conditions
python3 run_query.py "What are the trigger conditions for Xn-based handover between gNBs?"
```

---

## 📁 Repository Structure

```
├── src/
│   ├── config.py          # Central hyperparameters & cloud credentials
│   ├── ingestion.py       # PDF parser & clause extractor with page tracking
│   ├── embeddings.py      # Neural embedding interface (bge-small-en-v1.5)
│   ├── vector_store.py    # Qdrant Cloud Vector Database client
│   ├── retrieval.py       # TelecomTokenizer, BM25Searcher, HybridRetriever (RRF)
│   ├── reranker.py        # Neural Cross-Encoder re-ranker
│   ├── generation.py      # EvidenceSufficiencyGate & StrictlyGroundedGenerator
│   ├── verification.py    # ClaimExtractor, ProvenanceChecker, NLI Verifier
│   └── rag_engine.py      # Unified end-to-end pipeline orchestrator
├── app.py                 # 100% Pure Streamlit Web Application
├── run_query.py           # Interactive CLI query runner
└── README.md              # Project documentation
```
