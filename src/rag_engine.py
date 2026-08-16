"""
Telecom 3GPP RAG Pipeline Orchestrator.
Unifies Hybrid Retrieval, Neural Re-Ranking, Grounded Generation, and NLI Verification.
"""

from typing import List, Dict, Any, Optional
from src.retrieval import HybridRetriever
from src.reranker import CrossEncoderReranker
from src.generation import StrictlyGroundedGenerator
from src.verification import ClaimVerificationEngine
from src.config import RERANK_TOP_K


class TelecomRAGPipeline:
    """
    Unified Orchestrator for Telecom 3GPP Release 18 RAG.
    """

    def __init__(self):
        print("[TelecomRAGPipeline] Initializing pipeline components...")
        self.retriever = HybridRetriever()
        self.reranker = CrossEncoderReranker(top_k=RERANK_TOP_K)
        self.generator = StrictlyGroundedGenerator()
        self.verifier = ClaimVerificationEngine()
        print("[TelecomRAGPipeline] Pipeline initialized successfully.")

    def query(
        self,
        user_query: str,
        spec_filter: Optional[str] = None,
        release_filter: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Executes the complete 3GPP RAG pipeline for a given user query.
        """
        # 1. Hybrid Retrieval (BM25 + Qdrant Cloud + RRF)
        candidates = self.retriever.retrieve_candidates(
            query=user_query,
            spec_filter=spec_filter,
            release_filter=release_filter,
            max_candidates=30
        )

        # 2. Neural Cross-Encoder Re-Ranking
        top_evidence = self.reranker.rerank(user_query, candidates)

        # 3. Grounded Generation & Sufficiency Gate
        gen_result = self.generator.generate_response(user_query, top_evidence)

        # 4. Sentence-Level NLI Verification & Guardrail
        audit_result = self.verifier.audit_and_guard(
            query=user_query,
            generated_answer=gen_result["answer"],
            evidence_chunks=top_evidence,
            is_refusal=gen_result.get("is_refusal", False)
        )

        return {
            "query": user_query,
            "answer": audit_result["final_answer"],
            "guardrail_status": audit_result["guardrail_status"],
            "is_safe": audit_result["is_safe"],
            "is_refusal": gen_result.get("is_refusal", False),
            "top_rerank_score": gen_result.get("top_rerank_score", 0.0),
            "faithfulness_score": audit_result["faithfulness_score"],
            "citation_coverage": audit_result["citation_coverage"],
            "provenance_accuracy": audit_result["provenance_accuracy"],
            "unsupported_claims_count": audit_result["unsupported_claims_count"],
            "claims": audit_result["claims"],
            "evidence_chunks": top_evidence
        }
