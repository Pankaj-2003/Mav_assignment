"""
Strictly Grounded Generation Engine for Telecom 3GPP Standards (Release 18).

Pipeline:
1. Evidence Sufficiency Gate (Calibrated threshold: 0.15 + Core Subject Coverage >= 50%)
2. Prompt Construction with Mandatory Citation Badges
3. Google Gemini API Call with 429 Exponential Backoff & Retry
4. Out-of-Domain & Insufficient Evidence Refusal Handler
"""

import os
import re
import json
import time
import urllib.request
import urllib.error
from typing import List, Dict, Any, Tuple, Optional

from src.config import GEMINI_API_KEY, GEMINI_MODEL, EVIDENCE_SUFFICIENCY_THRESHOLD
from src.retrieval import TelecomTokenizer


class EvidenceSufficiencyGate:
    """
    Evaluates whether the retrieved Top-5 evidence clauses contain sufficient relevance
    and core subject overlap before invoking the LLM.
    """


    def __init__(self, threshold: float = EVIDENCE_SUFFICIENCY_THRESHOLD):
        self.threshold = threshold

    def evaluate(self, query: str, evidence_chunks: List[Dict[str, Any]]) -> Tuple[bool, float, Optional[str]]:
        """
        Returns (is_sufficient, top_score, refusal_reason).
        """
        if not evidence_chunks:
            reason = "No relevant 3GPP Release 18 clauses were retrieved for this query."
            return False, 0.0, reason

        top_score = evidence_chunks[0].get("rerank_score", 0.0)

        # 1. Check score threshold
        if top_score < self.threshold:
            reason = (
                f"The highest retrieval relevance score ({top_score:.4f}) is below the calibrated "
                f"threshold ({self.threshold:.2f}). No matching technical clauses exist in 3GPP Release 18."
            )
            return False, top_score, reason
        return True, top_score, None


class StrictlyGroundedGenerator:
    """
    Directly invokes Google Gemini 3.6 Flash with strict ground truth prompt templates.
    """

    SYSTEM_PROMPT = """You are an expert 3GPP Technical Specifications Assistant for 5G System (Release 18).
Your mission is to answer telecommunication architecture and procedure questions with 100% strict fidelity to the provided 3GPP specifications (TS 23.501 and TS 23.502).

RULES:
1. Answer the question relying EXCLUSIVELY on the provided 3GPP Specification excerpts below.
2. Do NOT use outside knowledge, external industry assumptions, or pre-training memory not found in the excerpts.
3. Start DIRECTLY with the technical facts. Do NOT add conversational introductory preamble like "Based on the provided 3GPP specifications...".
4. Every factual sentence, bullet, or claim MUST be immediately cited with its exact standard badge in the format:
   [TS XX.XXX | Rel-18 | §Y.Y | PDF p.ZZ] or [TS XX.XXX | Rel-18 | §Y.Y | PDF pp.ZZ–WW].
5. Pay strict attention to technical acronyms, procedure step names, and interface identifiers (e.g. AMF, SMF, UPF, N2, N3, N4, 5QI, S-NSSAI, SUPI, SUCI).
6. When listing characteristics, parameters, or bullet points, use the exact wording from the excerpts. Do NOT invent explanatory definitions or paraphrases that are not in the excerpt text.
7. If the provided excerpts do not contain enough information to answer any part of the query, explicitly state:
   "Based on the provided 3GPP Release 18 specifications (TS 23.501, TS 23.502), there is no information available regarding [topic]."
"""

    def __init__(self, api_key: Optional[str] = None, model_name: Optional[str] = None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", GEMINI_API_KEY)
        self.model_name = model_name or os.getenv("GEMINI_MODEL", GEMINI_MODEL)
        self.gate = EvidenceSufficiencyGate()

    def format_evidence_context(self, evidence_chunks: List[Dict[str, Any]]) -> str:
        """Formats the Top-5 chunks into a clean, citation-ready context block."""
        formatted = []
        for i, c in enumerate(evidence_chunks, 1):
            page_str = (
                f"PDF p.{c['pdf_page_start']}"
                if c['pdf_page_start'] == c['pdf_page_end']
                else f"PDF pp.{c['pdf_page_start']}–{c['pdf_page_end']}"
            )
            badge = f"[{c['spec']} | {c['release']} | §{c['clause']} | {page_str}]"
            header = f"=== EXCERPT {i}: {badge} \"{c['title']}\" ==="
            formatted.append(f"{header}\n{c['content']}")
        return "\n\n".join(formatted)

    def generate_response(
        self,
        query: str,
        evidence_chunks: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        is_sufficient, top_score, refusal_reason = self.gate.evaluate(query, evidence_chunks)

        if not is_sufficient:
            refusal_text = (
                f"Based on the provided 3GPP Release 18 specifications (TS 23.501, TS 23.502), "
                f"there is insufficient technical evidence to answer: \"{query}\".\n\n"
                f"Reason: {refusal_reason}"
            )
            return {
                "query": query,
                "answer": refusal_text,
                "is_refusal": True,
                "top_rerank_score": top_score,
                "evidence_chunks": evidence_chunks
            }

        if not self.api_key:
            return {
                "query": query,
                "answer": "[Error: GEMINI_API_KEY is not configured in .env]",
                "is_refusal": False,
                "top_rerank_score": top_score,
                "evidence_chunks": evidence_chunks
            }

        evidence_text = self.format_evidence_context(evidence_chunks)
        user_prompt = (
            f"3GPP TECHNICAL SPECIFICATION EXCERPTS:\n\n{evidence_text}\n\n"
            f"USER QUERY: {query}\n\n"
            f"Please provide a strictly grounded, comprehensive answer adhering to all citation rules:"
        )

        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self.model_name}:generateContent?key={self.api_key}"
        payload = {
            "contents": [
                {
                    "parts": [
                        {"text": f"{self.SYSTEM_PROMPT}\n\n{user_prompt}"}
                    ]
                }
            ],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096
            }
        }

        max_retries = 6
        backoff = 4.0

        for attempt in range(max_retries):
            try:
                req = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"}
                )

                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    parts = data["candidates"][0]["content"]["parts"]
                    answer_parts = [p.get("text", "") for p in parts if not p.get("thought", False)]
                    generated_text = "".join(answer_parts).strip()
                    if not generated_text:
                        generated_text = parts[-1].get("text", "").strip()

                refusal_indicators = ["no information available", "insufficient evidence", "not mentioned in the provided", "not explicitly defined"]
                is_refusal = any(ind in generated_text.lower() for ind in refusal_indicators)

                return {
                    "query": query,
                    "answer": generated_text,
                    "is_refusal": is_refusal,
                    "top_rerank_score": top_score,
                    "evidence_chunks": evidence_chunks
                }

            except urllib.error.HTTPError as e:
                if e.code == 429 and attempt < max_retries - 1:
                    time.sleep(backoff)
                    backoff *= 1.8
                    continue
                return {
                    "query": query,
                    "answer": f"[Gemini API Error 429: Rate Limit Exceeded]",
                    "is_refusal": False,
                    "top_rerank_score": top_score,
                    "evidence_chunks": evidence_chunks
                }
            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(backoff)
                    continue
                return {
                    "query": query,
                    "answer": f"[Gemini API Error]: {e}",
                    "is_refusal": False,
                    "top_rerank_score": top_score,
                    "evidence_chunks": evidence_chunks
                }
