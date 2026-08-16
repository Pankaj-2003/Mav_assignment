"""
Streamlit Web Application for 3GPP Release 18 Grounded Telecom RAG.
100% Pure Python Streamlit interface with zero external HTML/JS dependencies.
"""

import streamlit as st
import time
from src.rag_engine import TelecomRAGPipeline
from src.config import (
    GEMINI_MODEL,
    EMBEDDING_MODEL_NAME,
    RERANKER_MODEL_NAME,
    EVIDENCE_SUFFICIENCY_THRESHOLD,
    QDRANT_URL
)

# 1. Page Configuration
st.set_page_config(
    page_title="3GPP Release 18 Telecom RAG Assistant",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 2. Pipeline Singleton Caching
@st.cache_resource(show_spinner="Initializing 3GPP RAG Pipeline & Connecting to Qdrant Cloud...")
def get_pipeline():
    return TelecomRAGPipeline()

pipeline = get_pipeline()

# 3. Sidebar Configuration
with st.sidebar:
    st.title("📡 3GPP RAG Assistant")
    st.caption("Release 18 Technical Specifications")
    st.divider()

    st.subheader("⚙️ System Specs")
    st.info(f"**LLM**: `{GEMINI_MODEL}`")
    st.info(f"**Dense Embeddings**: `{EMBEDDING_MODEL_NAME}`")
    st.info(f"**Cross-Encoder**: `{RERANKER_MODEL_NAME}`")
    if QDRANT_URL:
        st.success(f"**Vector DB**: Hosted Qdrant Cloud")
    else:
        st.warning(f"**Vector DB**: Embedded Local Storage")
    st.info(f"**Sufficiency Gate**: `≥ {EVIDENCE_SUFFICIENCY_THRESHOLD}`")

    st.divider()
    st.subheader("📚 Corpus Scope")
    st.markdown("""
    * **TS 23.501**: System Architecture (Rel-18)
    * **TS 23.502**: System Procedures (Rel-18)
    * **2,471 Clauses** with exact PDF page ranges
    """)

    st.divider()
    spec_filter = st.selectbox(
        "Filter Specification",
        options=["All Specifications", "TS 23.501", "TS 23.502"]
    )
    actual_filter = None if spec_filter == "All Specifications" else spec_filter

# 4. Main Page Header
st.title("📡 3GPP Standards Grounded Assistant")
st.markdown("Strictly grounded telecom technical responses backed by 3GPP Release 18 with exact physical PDF page provenance and zero-tolerance NLI claim verification.")

# 5. Quick Test Queries
st.subheader("💡 Quick Test Queries")
q_col1, q_col2, q_col3 = st.columns(3)

test_query = None
with q_col1:
    if st.button("QoS Flow & 5QI Characteristics", use_container_width=True):
        test_query = "How is the 5G QoS Flow identified and what are 5QI characteristics?"
with q_col2:
    if st.button("5G Registration Procedure", use_container_width=True):
        test_query = "Explain the 5G Registration Procedure and list key steps"
with q_col3:
    if st.button("Xn-based Handover Triggers", use_container_width=True):
        test_query = "What are the trigger conditions for Xn-based handover between gNBs in 5GS?"

# 6. Query Input Bar
user_query = st.text_input(
    "Ask a 3GPP Release 18 Architecture or Procedure Question:",
    value=test_query if test_query else "",
    placeholder="e.g., How does SUPI concealment work with SUCI for subscriber privacy?"
)

if st.button("🚀 Query Standards", type="primary") or user_query:
    if not user_query.strip():
        st.warning("Please enter a question or click one of the quick test queries above.")
    else:
        with st.spinner("Retrieving from Qdrant Cloud, Re-ranking with Cross-Encoder, and Auditing Claims..."):
            t0 = time.time()
            result = pipeline.query(user_query, spec_filter=actual_filter)
            latency = time.time() - t0

        st.divider()

        # 7. Metrics Strip
        m1, m2, m3, m4, m5 = st.columns(5)
        with m1:
            status = result["guardrail_status"]
            if status == "VERIFIED_GROUNDED":
                st.metric("Guardrail Status", "VERIFIED", delta="Safe", delta_color="normal")
            elif status == "SAFE_REFUSAL":
                st.metric("Guardrail Status", "REFUSAL", delta="Safe Disclaimer", delta_color="off")
            else:
                st.metric("Guardrail Status", "SUPPRESSED", delta="Unverified Claim", delta_color="inverse")
        with m2:
            st.metric("Faithfulness", f"{result['faithfulness_score']}%")
        with m3:
            st.metric("Citation Coverage", f"{result['citation_coverage']}%")
        with m4:
            st.metric("Provenance Match", f"{result['provenance_accuracy']}%")
        with m5:
            st.metric("Top Re-rank Score", f"{result['top_rerank_score']:.3f}")

        st.divider()

        # 8. Verified Grounded Answer Box
        st.subheader("📝 Verified Grounded Response")
        if result["guardrail_status"] == "VERIFIED_GROUNDED":
            st.success(f"**Guardrail Evaluation**: `VERIFIED_GROUNDED` (Response time: {latency:.2f}s)")
        elif result["guardrail_status"] == "SAFE_REFUSAL":
            st.info(f"**Guardrail Evaluation**: `SAFE_REFUSAL` (Safe boundary disclaimer enforced)")
        else:
            st.error(f"**Guardrail Evaluation**: `UNVERIFIED_SUPPRESSED` (Hallucinated claim blocked)")

        st.markdown(result["answer"])

        # 9. Top-5 Retrieved 3GPP Technical Excerpts
        st.divider()
        st.subheader("📑 Top-5 Retrieved 3GPP Technical Excerpts (Exact PDF Page Spans)")
        for i, c in enumerate(result["evidence_chunks"], 1):
            page_text = (
                f"Page {c['pdf_page_start']}"
                if c['pdf_page_start'] == c['pdf_page_end']
                else f"Pages {c['pdf_page_start']}–{c['pdf_page_end']}"
            )
            score_val = c.get("rerank_score", 0.0)
            with st.expander(f"**Excerpt {i}: [{c['spec']} §{c['clause']}] \"{c['title']}\"** (PDF {page_text}) — Score: `{score_val:.4f}`"):
                st.markdown(f"**Specification**: `{c['spec']}` | **Release**: `{c['release']}` | **Clause**: `{c['clause']}` | **Physical PDF**: `{page_text}`")
                st.text(c["content"])

        # 10. Sentence-Level NLI Verification Audit
        st.divider()
        st.subheader("🛡️ Sentence-Level NLI Verification Audit")
        if not result["claims"]:
            st.info("No discrete factual claims to audit (Safe Refusal / Out-of-Scope).")
        else:
            for claim in result["claims"]:
                cid = claim["claim_id"]
                verdict = claim.get("verdict", "UNSUPPORTED")
                prov_ok = claim.get("provenance_valid", False)
                reason = claim.get("nli_reason", "")

                if verdict == "SUPPORTED" and prov_ok:
                    badge = "✅ **SUPPORTED**"
                    st.success(f"{badge} — **Claim {cid}**: \"{claim['statement']}\"\n\n↳ *NLI Reason*: {reason}")
                else:
                    badge = "❌ **UNSUPPORTED**"
                    st.error(f"{badge} — **Claim {cid}**: \"{claim['statement']}\"\n\n↳ *NLI Reason*: {reason}")
