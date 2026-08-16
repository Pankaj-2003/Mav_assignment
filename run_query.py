"""
Interactive CLI Runner for Telecom 3GPP RAG System (Release 18).

Usage:
  python3 run_query.py "How is the 5G QoS Flow identified and what are 5QI characteristics?"
"""

import sys
from src.rag_engine import TelecomRAGPipeline


def main():
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = "How is the 5G QoS Flow identified and what are 5QI characteristics?"

    print("=" * 85)
    print(f"TELECOM 3GPP RAG PIPELINE - RELEASE 18 (TS 23.501, TS 23.502)")
    print(f"Query: \"{query}\"")
    print("=" * 85)

    pipeline = TelecomRAGPipeline()
    result = pipeline.query(query)

    print("\n" + "-" * 85)
    print(f"TOP-5 RETRIEVED 3GPP EVIDENCE CLAUSES (Max Score: {result['top_rerank_score']:.4f})")
    print("-" * 85)
    for i, c in enumerate(result["evidence_chunks"], 1):
        pages = f"p.{c['pdf_page_start']}" if c['pdf_page_start'] == c['pdf_page_end'] else f"pp.{c['pdf_page_start']}–{c['pdf_page_end']}"
        print(f"  {i}. [{c.get('chunk_id', 'chunk')}] {c['spec']} §{c['clause']} \"{c['title']}\" (PDF {pages}) [Score: {c.get('rerank_score', 0.0):.4f}]")

    print("\n" + "-" * 85)
    print(f"VERIFIED GROUNDED ANSWER (Guardrail Status: {result['guardrail_status']})")
    print("-" * 85)
    print(result["answer"])

    print("\n" + "-" * 85)
    print("SAFETY & GROUNDEDNESS METRICS")
    print("-" * 85)
    print(f"• Faithfulness Score:      {result['faithfulness_score']}%")
    print(f"• Citation Coverage:       {result['citation_coverage']}%")
    print(f"• Provenance Accuracy:     {result['provenance_accuracy']}%")
    print(f"• Unsupported Claims:      {result['unsupported_claims_count']}")
    print(f"• End-to-End Safety:       {'SAFE' if result['is_safe'] else 'UNVERIFIED / SUPPRESSED'}")

    if result["claims"]:
        print("\n" + "-" * 85)
        print("SENTENCE-LEVEL CLAIM AUDIT")
        print("-" * 85)
        for c in result["claims"]:
            status_icon = "✓ SUPPORTED" if (c.get("verdict") == "SUPPORTED" and c.get("provenance_valid", False)) else "✗ UNSUPPORTED"
            print(f"[{status_icon}] Claim {c['claim_id']}: \"{c['statement'][:75]}...\"")
            print(f"    ↳ NLI Reason: {c.get('nli_reason', 'Verified against standard excerpts.')}")

    print("\n" + "=" * 85)


if __name__ == "__main__":
    main()
