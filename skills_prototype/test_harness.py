import argparse
import asyncio
import base64
import json
import os
import re
import sys
import time
from typing import Any, Dict, List

import fitz

from skills_prototype.evaluation.evidence_bundle import build_evidence_bundle
from skills_prototype.indexes.checklist_index import load_checklist_index
from skills_prototype.indexes.manual_tree_index import load_manual_tree_index, redact_manual_text
from skills_prototype.llm.reasoner import judge_checklist_item
from skills_prototype.manual.manual_retriever import retrieve_manual_sections
from skills_prototype.tools.pdf_tools import read_page_ocr, read_page_vlm


SENSITIVE_PATTERNS = [
    r"(?i)\bpassword\b",
    r"(?i)\bactivation key\b",
    r"(?i)\busername\b",
    r"(?i)\bemail\b",
]


def _pdf_num_pages(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return doc.page_count
    finally:
        doc.close()


def _has_sensitive_text(s: str) -> bool:
    if not s:
        return False
    for p in SENSITIVE_PATTERNS:
        if re.search(p, s):
            return True
    return False


async def run(args: argparse.Namespace) -> None:
    checklist_index = load_checklist_index()
    manual_index = load_manual_tree_index()

    pdf_path = args.pdf_path
    pdf_bytes = open(pdf_path, "rb").read()
    num_pages = _pdf_num_pages(pdf_bytes)

    cache_dir = args.cache_dir
    os.makedirs(cache_dir, exist_ok=True)
    pdf_sha256 = None
    if args.use_cache:
        import hashlib

        pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()

    ocr_by_page: Dict[int, str] = {}
    vlm_by_page: Dict[int, Dict[str, Any]] = {}

    for p in range(1, num_pages + 1):
        print(f"OCR page {p}/{num_pages}...")
        ocr_res = await asyncio.to_thread(
            read_page_ocr,
            pdf_bytes,
            p,
            cache_dir=cache_dir if args.use_cache else None,
            pdf_sha256=pdf_sha256,
        )
        ocr_by_page[p] = ocr_res.get("ocr_text") or ""

        print(f"VLM page {p}/{num_pages}...")
        vlm_res = await asyncio.to_thread(
            read_page_vlm,
            pdf_bytes,
            p,
            cache_dir=cache_dir if args.use_cache else None,
            pdf_sha256=pdf_sha256,
            openai_model=args.openai_vlm_model,
        )
        vlm_by_page[p] = vlm_res.get("vlm") or {}

    counts = {"PASS": 0, "FAIL": 0, "NEEDS_REVIEW": 0, "UNVERIFIED": 0}
    total_items = len(checklist_index.items)

    for i, item in enumerate(checklist_index.items, start=1):
        print(f"Evaluating {i}/{total_items}: {item.excel_citation()}")

        evidence_bundle = build_evidence_bundle(
            checklist_requirement_text=item.requirement_text,
            ocr_by_page=ocr_by_page,
            vlm_by_page=vlm_by_page,
        )

        if not evidence_bundle.evidence_pdf_pages:
            verdict = {
                "status": "UNVERIFIED",
                "evidence_pages_used": [],
                "missing_or_contradictions": [],
                "matched_requirement_clauses": [],
                "confidence": 0.0,
            }
        else:
            if evidence_bundle.low_support:
                verdict = {
                    "status": "NEEDS_REVIEW",
                    "evidence_pages_used": evidence_bundle.evidence_pdf_pages[:1],
                    "missing_or_contradictions": ["Ambiguous evidence for PASS/FAIL."],
                    "matched_requirement_clauses": evidence_bundle.matched_phrases[:3],
                    "confidence": 0.35,
                }
            else:
                verdict = judge_checklist_item(
                    requirement_text=item.requirement_text,
                    evidence=evidence_bundle,
                )

        status = (verdict.get("status") or "").upper()
        if status in counts:
            counts[status] += 1
        else:
            raise RuntimeError(f"Unexpected verdict status: {status}")

        # No hallucination invariant: PASS/FAIL requires evidence pages.
        if status in {"PASS", "FAIL"}:
            if not evidence_bundle.evidence_pdf_pages:
                raise AssertionError(f"Hallucinated {status} with empty evidence: {item.excel_citation()}")
            used_pages = verdict.get("evidence_pages_used") or []
            if not used_pages:
                raise AssertionError(f"{status} without evidence_pages_used: {item.excel_citation()}")

        # Redaction invariant: manual excerpts should not leak sensitive strings.
        if status in {"FAIL", "NEEDS_REVIEW"}:
            missing = verdict.get("missing_or_contradictions") or []
            query = f"{item.requirement_text}\n\nWhat to fix/verify:\n{missing}"
            manual_nodes = retrieve_manual_sections(manual_index, query, top_k=3)
            for n in manual_nodes:
                excerpt = n.get("text_excerpt") or ""
                excerpt = redact_manual_text(excerpt)
                if _has_sensitive_text(excerpt):
                    raise AssertionError(
                        f"Sensitive text leaked from manual excerpt for {item.excel_citation()}: {n.get('manual_citation')}"
                    )

    print("\n=== TEST SUMMARY ===")
    print(json.dumps(counts, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf-path", required=True, help="Path to a local PDF to run the prototype on")
    parser.add_argument("--cache-dir", default=os.path.join(os.path.dirname(__file__), ".cache"))
    parser.add_argument("--use-cache", action="store_true", default=False)
    parser.add_argument("--openai-vlm-model", default="gpt-4.1-mini")
    args = parser.parse_args()

    asyncio.run(run(args))


if __name__ == "__main__":
    main()

