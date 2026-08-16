"""
Structure-aware 3GPP Specification Ingestion and Chunking Engine.

Ingests full 3GPP Technical Specification PDFs, extracts hierarchical clauses,
tracks PDF page numbers, and generates size-limited chunks with overlap.
"""

import os
import re
import json
import subprocess
from typing import List, Dict, Any, Optional
from pathlib import Path

from src.config import SPEC_CONFIGS, MAX_CHUNK_WORDS, CHUNK_OVERLAP_WORDS


class SpecificationParser:
    """Parses full 3GPP Technical Specifications preserving clause hierarchy and page numbers."""

    HEADER_PATTERN = re.compile(
        r'^\s*3GPP\s+TS\s+(\d+\.\d+)\s+version\s+([0-9\.]+)\s+Release\s+(\d+).*$',
        re.IGNORECASE | re.MULTILINE
    )
    
    # Matches numbered clauses e.g., "4.2.3  Non-roaming reference architecture"
    CLAUSE_PATTERN = re.compile(
        r'^\s*([1-9][0-9]*(?:\.[0-9]+)+)\s+([A-Z][A-Za-z0-9\s\(\)\/\-\,\:\.\'\"\&\+]+?)\s*$',
        re.MULTILINE
    )

    def __init__(self, config: Dict[str, Any]):
        self.spec = config["spec"]
        self.title = config["title"]
        self.release = config["release"]
        self.raw_pdf_path = Path(config["raw_pdf"])
        self.output_json_path = Path(config["processed_json"])
        self.start_page = config.get("start_page", 1)

    def extract_raw_pages(self) -> List[str]:
        """Extracts text page-by-page from the PDF using pdftotext."""
        if not self.raw_pdf_path.exists():
            raise FileNotFoundError(f"Raw PDF not found at {self.raw_pdf_path}")

        cmd = ["pdftotext", "-layout", str(self.raw_pdf_path), "-"]
        try:
            raw_output = subprocess.check_output(cmd, stderr=subprocess.DEVNULL).decode("utf-8", errors="ignore")
        except Exception as e:
            raise RuntimeError(f"Failed to extract text using pdftotext from {self.raw_pdf_path}: {e}")

        pages = raw_output.split("\x0c")  # Form feed separates pages in pdftotext
        return pages

    def detect_version(self, first_few_pages: List[str]) -> str:
        """Dynamically detects document version from PDF page headers."""
        for page in first_few_pages[:20]:
            match = self.HEADER_PATTERN.search(page)
            if match:
                return match.group(2)
        return "18.12.0"  # Verified default fallback

    def _clean_page_text(self, page_text: str) -> List[str]:
        """Strips running headers, ETSI footer notices, and standalone page numbers."""
        lines = page_text.splitlines()
        cleaned = []
        for line in lines:
            line_str = line.strip()
            # Ignore standard 3GPP header & footer lines
            if not line_str:
                cleaned.append("")
                continue
            if "3GPP TS" in line_str and "Release" in line_str:
                continue
            if line_str == "ETSI" or line_str.startswith("ETSI TS"):
                continue
            if re.match(r'^\d+$', line_str):  # Standalone page number
                continue
            cleaned.append(line)
        return cleaned

    def parse_clauses(self, pages: List[str], version: str) -> List[Dict[str, Any]]:
        """Extracts all clauses, their hierarchy, titles, start pages, and accumulated body text."""
        raw_clauses = []
        current_clause = None

        for page_idx, page in enumerate(pages, start=1):
            if page_idx < self.start_page:
                continue

            cleaned_lines = self._clean_page_text(page)
            page_text = "\n".join(cleaned_lines)

            # Check for clause headers on this page
            matches = list(self.CLAUSE_PATTERN.finditer(page_text))
            
            if not matches:
                # Append entire page to current active clause
                if current_clause is not None:
                    current_clause["content_lines"].append(page_text)
                    current_clause["pdf_page_end"] = page_idx
                continue

            # Process text segments between detected clause headers
            last_pos = 0
            for m in matches:
                start_pos, end_pos = m.span()
                clause_no = m.group(1).strip()
                clause_title = m.group(2).strip()

                # Filter false positives (Table / Figure captions / Notes)
                if clause_title.startswith(("Figure", "Table", "NOTE", "Void", "ETSI", "Annex")):
                    continue

                # Text before this match belongs to previous clause
                text_before = page_text[last_pos:start_pos].strip()
                if current_clause is not None and text_before:
                    current_clause["content_lines"].append(text_before)
                    current_clause["pdf_page_end"] = page_idx

                # Save completed previous clause
                if current_clause is not None and current_clause["content_lines"]:
                    raw_clauses.append(current_clause)

                # Determine parent clause (e.g. 5.2.2.1 -> parent is 5.2.2)
                clause_parts = clause_no.split(".")
                parent_clause = ".".join(clause_parts[:-1]) if len(clause_parts) > 1 else ""

                # Initialize new clause
                current_clause = {
                    "spec": self.spec,
                    "release": self.release,
                    "version": version,
                    "clause": clause_no,
                    "parent_clause": parent_clause,
                    "title": clause_title,
                    "pdf_page_start": page_idx,
                    "pdf_page_end": page_idx,
                    "content_lines": []
                }
                last_pos = end_pos

            # Text after the last match on this page belongs to the current clause
            remaining_text = page_text[last_pos:].strip()
            if current_clause is not None and remaining_text:
                current_clause["content_lines"].append(remaining_text)
                current_clause["pdf_page_end"] = page_idx

        # Save last active clause
        if current_clause is not None and current_clause["content_lines"]:
            raw_clauses.append(current_clause)

        return raw_clauses

    def chunk_clauses(self, raw_clauses: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Applies structure-aware size-limited chunking with overlap:
        - If clause <= MAX_CHUNK_WORDS -> 1 chunk
        - If clause > MAX_CHUNK_WORDS -> split into sub-chunks with CHUNK_OVERLAP_WORDS overlap
        """
        chunks = []
        spec_id_clean = self.spec.replace(" ", "").replace(".", "")

        for clause_data in raw_clauses:
            full_text = "\n".join(clause_data["content_lines"]).strip()
            words = full_text.split()
            
            if not words:
                continue

            clause_no = clause_data["clause"]

            if len(words) <= MAX_CHUNK_WORDS:
                chunk_id = f"{spec_id_clean}-{self.release}-{clause_no}-01"
                chunks.append({
                    "chunk_id": chunk_id,
                    "spec": clause_data["spec"],
                    "release": clause_data["release"],
                    "version": clause_data["version"],
                    "clause": clause_no,
                    "parent_clause": clause_data["parent_clause"],
                    "title": clause_data["title"],
                    "pdf_page_start": clause_data["pdf_page_start"],
                    "pdf_page_end": clause_data["pdf_page_end"],
                    "content": full_text
                })
            else:
                # Split with overlap
                start = 0
                sub_idx = 1
                while start < len(words):
                    end = min(start + MAX_CHUNK_WORDS, len(words))
                    sub_words = words[start:end]
                    chunk_id = f"{spec_id_clean}-{self.release}-{clause_no}-{sub_idx:02d}"
                    chunks.append({
                        "chunk_id": chunk_id,
                        "spec": clause_data["spec"],
                        "release": clause_data["release"],
                        "version": clause_data["version"],
                        "clause": clause_no,
                        "parent_clause": clause_data["parent_clause"],
                        "title": clause_data["title"],
                        "pdf_page_start": clause_data["pdf_page_start"],
                        "pdf_page_end": clause_data["pdf_page_end"],
                        "content": " ".join(sub_words)
                    })
                    if end >= len(words):
                        break
                    start += (MAX_CHUNK_WORDS - CHUNK_OVERLAP_WORDS)
                    sub_idx += 1

        return chunks

    def process(self) -> List[Dict[str, Any]]:
        """Executes end-to-end ingestion and writes output JSON."""
        print(f"[{self.spec}] Extracting raw pages from {self.raw_pdf_path.name}...")
        pages = self.extract_raw_pages()
        print(f"[{self.spec}] Extracted {len(pages)} total pages.")

        version = self.detect_version(pages)
        print(f"[{self.spec}] Detected Version: {version}")

        print(f"[{self.spec}] Parsing clauses and subclauses...")
        raw_clauses = self.parse_clauses(pages, version)
        print(f"[{self.spec}] Found {len(raw_clauses)} structured clauses.")

        print(f"[{self.spec}] Applying size-limited chunking (Max: {MAX_CHUNK_WORDS}w, Overlap: {CHUNK_OVERLAP_WORDS}w)...")
        chunks = self.chunk_clauses(raw_clauses)
        print(f"[{self.spec}] Generated {len(chunks)} searchable chunks.")

        self.output_json_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_json_path, "w", encoding="utf-8") as f:
            json.dump(chunks, f, indent=2, ensure_ascii=False)
        print(f"[{self.spec}] Saved processed corpus to {self.output_json_path}\n")

        return chunks


def run_ingestion():
    """Runs ingestion for all configured 3GPP specifications."""
    all_chunks = {}
    for cfg in SPEC_CONFIGS:
        parser = SpecificationParser(cfg)
        chunks = parser.process()
        all_chunks[cfg["spec"]] = chunks
    return all_chunks


if __name__ == "__main__":
    run_ingestion()
