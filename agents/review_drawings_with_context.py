import argparse
import asyncio
from pathlib import Path
from typing import Any, Dict, List

import fitz

from agents.review_pipeline_contracts import (
    DrawingReviewItem,
    read_key_items,
    read_retrieval_context,
    write_drawing_review,
)
from skills_prototype.evaluation.evidence_bundle import build_evidence_bundle
from skills_prototype.llm.reasoner import judge_checklist_item
from skills_prototype.tools.pdf_tools import read_page_ocr, read_page_vlm


def _pdf_num_pages(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return doc.page_count
    finally:
        doc.close()


def _status_from_verdict(verdict: Dict[str, Any], has_evidence: bool) -> str:
    status = str(verdict.get("status") or "").upper()
    if status in {"PASS", "FAIL", "NEEDS_REVIEW", "UNVERIFIED"}:
        return status
    return "NEEDS_REVIEW" if has_evidence else "UNVERIFIED"


async def review_drawings(
    pdf_path: str,
    key_items_path: str,
    retrieval_context_path: str,
    output_path: str,
    cache_dir: str,
) -> int:
    pdf_bytes = Path(pdf_path).read_bytes()
    pages = _pdf_num_pages(pdf_bytes)

    ocr_by_page: Dict[int, str] = {}
    vlm_by_page: Dict[int, Dict[str, Any]] = {}
    for page in range(1, pages + 1):
        ocr = await asyncio.to_thread(read_page_ocr, pdf_bytes, page, cache_dir=cache_dir)
        vlm = await asyncio.to_thread(read_page_vlm, pdf_bytes, page, cache_dir=cache_dir)
        ocr_by_page[page] = ocr.get("ocr_text") or ""
        vlm_by_page[page] = vlm.get("vlm") or {}

    key_items = read_key_items(key_items_path)
    context_rows = {r.key_item_id: r for r in read_retrieval_context(retrieval_context_path)}

    out: List[DrawingReviewItem] = []
    for item in key_items:
        context_row = context_rows.get(item.item_id)
        retrieval_context = context_row.merged_context if context_row else ""
        requirement = f"{item.item_text}\n\nContext from indexes:\n{retrieval_context[:2200]}"

        evidence = build_evidence_bundle(
            checklist_requirement_text=requirement,
            ocr_by_page=ocr_by_page,
            vlm_by_page=vlm_by_page,
        )
        if not evidence.evidence_pdf_pages:
            verdict = {
                "status": "UNVERIFIED",
                "rationale": "No supporting evidence found in OCR/VLM for this key item.",
                "missing_or_contradictions": [],
                "evidence_pages_used": [],
            }
        else:
            verdict = judge_checklist_item(requirement_text=requirement, evidence=evidence)

        citations = []
        if context_row:
            for hit in context_row.hits[:8]:
                if hit.citation:
                    citations.append(f"[{hit.source_index}] {hit.citation}")

        out.append(
            DrawingReviewItem(
                key_item_id=item.item_id,
                key_item_text=item.item_text,
                status=_status_from_verdict(verdict, bool(evidence.evidence_pdf_pages)),
                evidence_pages=evidence.evidence_pdf_pages,
                rationale=str(verdict.get("rationale") or ""),
                missing_or_contradictions=[str(x) for x in (verdict.get("missing_or_contradictions") or [])],
                supporting_quotes=[q.text[:260].replace("\n", " ") for q in evidence.evidence_quotes[:6]],
                citations=citations,
            )
        )

    write_drawing_review(output_path, out)
    return len(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Review drawing PDF using retrieved index context.")
    parser.add_argument("--pdf-path", required=True, help="Path to drawing PDF.")
    parser.add_argument("--key-items", required=True, help="Path to key_items.json")
    parser.add_argument("--retrieval-context", required=True, help="Path to retrieval_context.json")
    parser.add_argument("--output", required=True, help="Path to drawing_review.json")
    parser.add_argument("--cache-dir", default=str(Path(__file__).resolve().parent / ".cache"))
    args = parser.parse_args()

    count = asyncio.run(
        review_drawings(
            pdf_path=args.pdf_path,
            key_items_path=args.key_items,
            retrieval_context_path=args.retrieval_context,
            output_path=args.output,
            cache_dir=args.cache_dir,
        )
    )
    print(f"Wrote drawing review for {count} key items to: {args.output}")


if __name__ == "__main__":
    main()

