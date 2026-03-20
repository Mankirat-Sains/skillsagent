import asyncio
import base64
import json
import os
import time
from typing import Any, Dict, Generator, Iterable, List, Optional, Tuple

import fitz

from skills_prototype.evaluation.evidence_bundle import build_evidence_bundle
from skills_prototype.indexes.checklist_index import ChecklistIndex, ChecklistItem
from skills_prototype.indexes.manual_tree_index import ManualTreeIndex, redact_manual_text
from skills_prototype.llm.reasoner import judge_checklist_item
from skills_prototype.manual.manual_retriever import retrieve_manual_sections
from skills_prototype.tools.pdf_tools import read_page_ocr, read_page_vlm


def _pdf_num_pages(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return doc.page_count
    finally:
        doc.close()


def _sse_event(payload: Dict[str, Any]) -> Dict[str, Any]:
    return payload


def _make_ascii_flow_diagram() -> str:
    return "\n".join(
        [
            "```text",
            "[Upload PDF]",
            "   |",
            "   v",
            "[OCR all pages]",
            "   +",
            "[VLM all pages (structured extraction)]",
            "   |",
            "   v",
            "[For EVERY Excel checklist item:]",
            "   |",
            "   +--> [Evidence found?]",
            "          |",
            "          +--> No evidence -> UNVERIFIED",
            "          |",
            "          +--> Evidence -> PASS / FAIL / NEEDS REVIEW (evidence-guarded)",
            "   |",
            "   +--> FAIL/NEEDS -> retrieve manual next-actions",
            "   v",
            "[Stream report (SSE)]",
            "```",
        ]
    )


def _detect_components(ocr_by_page: Dict[int, str], vlm_by_page: Dict[int, Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Evidence-based component detection: keyword hits in OCR and VLM extracted snippets.
    keywords = {
        "FOUNDATION": ["foundation", "footing", "weeping", "damp", "basement", "pile cap"],
        "WALLS": ["wall", "shear wall", "plywood", "osb", "stud", "post"],
        "ROOF_AND_FLOOR": ["roof", "floor", "truss", "rafter", "joist", "ceiling"],
        "LFRS": ["lateral", "bracing", "shear wall", "x-brace", "diaphragm"],
        "HELICAL_PILES": ["helical", "pile", "torque", "pier", "screw pile"],
        "WELDING": ["weld", "fillet", "welding"],
        "TORQUE_REVIEW": ["torque report", "torque", "hp", "helical report letter"],
        "TRUSS_REVIEW": ["truss review letter", "truss"],
    }

    detected: List[Dict[str, Any]] = []
    for comp, kws in keywords.items():
        pages: List[int] = []
        for p, ocr in ocr_by_page.items():
            if not ocr:
                continue
            ocr_norm = ocr.lower()
            if any(kw in ocr_norm for kw in kws):
                pages.append(p)

        if not pages:
            # try VLM snippets
            for p, vlm in vlm_by_page.items():
                for snip in (vlm.get("extracted_text_snippets", []) or []):
                    t = (snip or {}).get("text") or ""
                    if any(kw in (t.lower()) for kw in kws):
                        pages.append(p)
                        break

        pages = sorted(set(pages))
        if not pages:
            continue
        # Confidence based on how many pages hit.
        confidence = min(1.0, 0.35 + 0.15 * len(pages))
        detected.append({"component": comp, "confidence": round(confidence, 2), "evidence_pdf_pages": pages})

    detected.sort(key=lambda d: d["confidence"], reverse=True)
    return detected


def _render_component_section(detected: List[Dict[str, Any]]) -> str:
    if not detected:
        return "## Detected Structural Systems\n\n_No components confidently detected from OCR/VLM keywords._\n"

    lines: List[str] = ["## Detected Structural Systems", ""]
    for d in detected:
        comp = d["component"]
        pages = ", ".join(str(p) for p in d["evidence_pdf_pages"][:10])
        more = "" if len(d["evidence_pdf_pages"]) <= 10 else f" (+{len(d['evidence_pdf_pages'])-10} more pages)"
        lines.append(f"- **{comp}** (confidence {d['confidence']}) — evidence on PDF pages: {pages}{more}")
    lines.append("")
    return "\n".join(lines)


def _render_item_block(
    item: ChecklistItem,
    *,
    verdict: Dict[str, Any],
    evidence_bundle: Any,
    manual_nodes: Optional[List[Dict[str, Any]]] = None,
) -> str:
    status = verdict.get("status") or "NEEDS_REVIEW"
    evidence_pages = evidence_bundle.evidence_pdf_pages or []

    req_text = (item.requirement_text or "").strip().replace("\n", " ")
    if len(req_text) > 400:
        req_text = req_text[:400] + "..."

    lines: List[str] = []
    lines.append(f"### {item.sheet_name} / {item.subsection_name} / {item.item_name}")
    lines.append(f"- **Excel citation:** {item.excel_citation()}")
    lines.append(f"- **Status:** **{status}**")
    if evidence_pages:
        lines.append(f"- **Evidence pages:** {', '.join(str(p) for p in evidence_pages)}")
    else:
        lines.append(f"- **Evidence pages:** (none found)")

    lines.append(f"- **Requirement (from Excel):** {req_text}")

    # Evidence snippets (short)
    quotes = evidence_bundle.evidence_quotes or []
    if quotes:
        lines.append("")
        lines.append("**Matched evidence snippets:**")
        for q in quotes[:6]:
            lines.append(f"- (PDF page {q.page_number}) {q.text[:180].replace(chr(10), ' ')}")

    # Numeric evidence summary
    if getattr(evidence_bundle, "matched_numeric_tokens", None):
        nums = evidence_bundle.matched_numeric_tokens or []
        if nums:
            lines.append("")
            lines.append("**Numeric evidence (verbatim tokens spotted):**")
            for tok in nums[:10]:
                lines.append(f"- {tok}")

    missing = verdict.get("missing_or_contradictions") or []
    if missing and isinstance(missing, list):
        lines.append("")
        lines.append("**What is missing / contradictory (evidence-based):**")
        for m in missing[:8]:
            lines.append(f"- {m}")

    if manual_nodes and len(manual_nodes) > 0 and status in {"FAIL", "NEEDS_REVIEW"}:
        lines.append("")
        lines.append("**Manual next-actions (from training manual):**")
        for n in manual_nodes:
            cite = n.get("manual_citation") or "(Manual page unknown)"
            excerpt = redact_manual_text((n.get("text_excerpt") or "").strip())
            if excerpt:
                lines.append(f"- {cite} — {excerpt[:260].replace(chr(10), ' ')}")
            else:
                lines.append(f"- {cite}")

    lines.append("")
    return "\n".join(lines)


async def stream_process_pdf(
    *,
    pdf_bytes: bytes,
    pdf_name: Optional[str],
    checklist_index: ChecklistIndex,
    manual_index: ManualTreeIndex,
    cache_dir: str,
) -> Generator[Dict[str, Any], None, None]:
    started = time.time()
    num_pages = _pdf_num_pages(pdf_bytes)

    # Emit intro + diagram
    yield {"type": "thinking", "message": "Rendering + extracting OCR/VLM evidence across all pages...", "ts": time.time()}

    cache_dir_path = cache_dir
    os.makedirs(cache_dir_path, exist_ok=True)

    pdf_sha256 = None
    try:
        # Compute once for cache naming.
        import hashlib

        pdf_sha256 = hashlib.sha256(pdf_bytes).hexdigest()
    except Exception:
        pdf_sha256 = None

    ocr_by_page: Dict[int, str] = {}
    vlm_by_page: Dict[int, Dict[str, Any]] = {}

    for p in range(1, num_pages + 1):
        yield {"type": "thinking", "message": f"OCR extracting page {p}/{num_pages}...", "ts": time.time()}
        ocr_res = await asyncio.to_thread(
            read_page_ocr,
            pdf_bytes,
            p,
            cache_dir=cache_dir_path,
            pdf_sha256=pdf_sha256,
        )
        ocr_by_page[p] = ocr_res.get("ocr_text") or ""

        yield {"type": "thinking", "message": f"VLM extracting page {p}/{num_pages}...", "ts": time.time()}
        vlm_res = await asyncio.to_thread(
            read_page_vlm,
            pdf_bytes,
            p,
            cache_dir=cache_dir_path,
            pdf_sha256=pdf_sha256,
        )
        vlm_by_page[p] = vlm_res.get("vlm") or {}

    detected_components = _detect_components(ocr_by_page, vlm_by_page)

    yield {
        "type": "token",
        "content": (
            f"# Document Review Report\n\n- PDF name: {pdf_name or '(unknown)'}\n"
            f"- PDF pages: {num_pages}\n"
            f"- Checklist items evaluated: {len(checklist_index.items)}\n"
        ),
        "ts": time.time(),
    }

    yield {"type": "token", "content": _make_ascii_flow_diagram(), "ts": time.time()}
    yield {"type": "token", "content": _render_component_section(detected_components), "ts": time.time()}

    # Iterate EVERY checklist item
    for idx, item in enumerate(checklist_index.items, start=1):
        yield {"type": "thinking", "message": f"Evaluating checklist item {idx}/{len(checklist_index.items)}...", "ts": time.time()}

        evidence_bundle = build_evidence_bundle(
            checklist_requirement_text=item.requirement_text,
            ocr_by_page=ocr_by_page,
            vlm_by_page=vlm_by_page,
        )

        # Determine verdict (no hallucination)
        if not evidence_bundle.evidence_pdf_pages:
            verdict = {
                "status": "UNVERIFIED",
                "rationale": "No supporting evidence found in OCR/VLM across all processed pages.",
                "evidence_pages_used": [],
                "matched_requirement_clauses": [],
                "missing_or_contradictions": [],
                "confidence": 0.0,
            }
            manual_nodes = None
        else:
            # Evidence present (including low-support): run LLM verdict generation.
            verdict = judge_checklist_item(
                requirement_text=item.requirement_text,
                evidence=evidence_bundle,
            )

            if verdict.get("status") in {"FAIL", "NEEDS_REVIEW"}:
                missing = verdict.get("missing_or_contradictions") or []
                missing_str = " ".join(missing[:5]) if isinstance(missing, list) else str(missing)
                manual_query = f"{item.requirement_text}\n\nWhat to fix/verify:\n{missing_str}\n"
                manual_nodes = retrieve_manual_sections(manual_index, manual_query, top_k=3)
            else:
                manual_nodes = None

        block = _render_item_block(item, verdict=verdict, evidence_bundle=evidence_bundle, manual_nodes=manual_nodes)
        yield {"type": "token", "content": block, "ts": time.time()}

    elapsed_s = time.time() - started
    yield {
        "type": "complete",
        "skill_used": "generic_component_review",
        "elapsed_s": round(elapsed_s, 3),
        "ts": time.time(),
    }


__all__ = ["stream_process_pdf"]

