import json
import os
from typing import Any, Dict, List

from openai import OpenAI
from skills_prototype.evaluation.evidence_bundle import EvidenceBundle


def _parse_json_from_text(text: str) -> Dict[str, Any]:
    raw = text.strip()
    # Some models may wrap JSON in markdown; try to extract the first JSON object.
    if raw.startswith("{") and raw.endswith("}"):
        return json.loads(raw)
    import re

    m = re.search(r"\{[\s\S]*\}", raw)
    if not m:
        raise ValueError("No JSON object found in model response")
    return json.loads(m.group(0))


def _enforce_verdict_guardrails(*, requirement_text: str, evidence: EvidenceBundle, verdict: Dict[str, Any]):
    """
    Enforce never-hallucinate guardrails by overriding verdict fields
    if evidence is missing or the model output is inconsistent.
    """
    evidence_pages = evidence.evidence_pdf_pages or []
    status = str(verdict.get("status") or "").strip().upper()

    # Canonical statuses
    allowed = {"PASS", "FAIL", "NEEDS_REVIEW", "UNVERIFIED"}

    if status not in allowed:
        status = "NEEDS_REVIEW"

    # Hard rule: never PASS/FAIL without evidence pages.
    if not evidence_pages and status in {"PASS", "FAIL"}:
        status = "UNVERIFIED"

    # If evidence is low support, downgrade PASS/FAIL to NEEDS_REVIEW.
    if evidence.low_support and status in {"PASS", "FAIL"}:
        status = "NEEDS_REVIEW"

    # Ensure evidence_pages_used is a subset of evidence_pages.
    used = verdict.get("evidence_pages_used")
    if not isinstance(used, list):
        used = evidence_pages
    # Normalize to ints
    used_ints: List[int] = []
    for u in used:
        try:
            ui = int(u)
            if ui in evidence_pages:
                used_ints.append(ui)
        except Exception:
            pass
    if not used_ints and evidence_pages:
        used_ints = evidence_pages[:1]

    verdict["status"] = status
    verdict["evidence_pages_used"] = sorted(set(used_ints))

    # Ensure missing_or_contradictions exists for FAIL/NEEDS_REVIEW.
    if status in {"FAIL", "NEEDS_REVIEW"} and not verdict.get("missing_or_contradictions"):
        verdict["missing_or_contradictions"] = ["Insufficient evidence to conclusively verify this requirement."]

    verdict["matched_requirement_clauses"] = verdict.get("matched_requirement_clauses") or []
    verdict["rationale"] = verdict.get("rationale") or ""
    verdict["confidence"] = verdict.get("confidence") or 0.0
    return verdict


def _call_openai_verdict_model(
    *,
    requirement_text: str,
    evidence: EvidenceBundle,
    openai_model: str,
) -> Dict[str, Any]:
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set.")

    client = OpenAI(api_key=api_key)

    evidence_payload = {
        "evidence_pdf_pages": evidence.evidence_pdf_pages,
        "evidence_quotes": [
            {"source": q.source, "page_number": q.page_number, "text": q.text} for q in evidence.evidence_quotes
        ],
        "support_score": evidence.support_score,
        "low_support": evidence.low_support,
    }

    system = (
        "You are an evidence-grounded checklist adjudicator. "
        "You MUST only use the provided evidence. "
        "If the evidence does not clearly support verification, output NEEDS_REVIEW or UNVERIFIED. "
        "You are not allowed to invent evidence. "
        "Return JSON only. The response must be a valid JSON object."
    )

    user = {
        "requirement_text": requirement_text,
        "evidence_bundle": evidence_payload,
        "output_rules": {
            "status_allowed": ["PASS", "FAIL", "NEEDS_REVIEW", "UNVERIFIED"],
            "no_hallucination": True,
            "page_citation_rule": "Only use evidence_pdf_pages provided; evidence_pages_used must be subset.",
            "output_format": "json_object",
        },
        "task": "Decide whether the drawing evidence satisfies the checklist requirement and respond in JSON.",
    }

    prompt = json.dumps(user, ensure_ascii=False)

    completion = client.chat.completions.create(
        model=openai_model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": prompt},
        ],
        temperature=0,
        max_tokens=1200,
        response_format={"type": "json_object"},
    )

    raw = completion.choices[0].message.content or ""
    verdict = _parse_json_from_text(raw)
    return verdict


def judge_checklist_item(
    *,
    requirement_text: str,
    evidence: EvidenceBundle,
    openai_model: str | None = None,
) -> Dict[str, Any]:
    """
    Produces a strict verdict JSON for a checklist item.
    Guardrails guarantee no PASS/FAIL without evidence.
    """
    model_id = openai_model or os.environ.get("OPENAI_REASONING_MODEL") or os.environ.get("OPENAI_VLM_MODEL") or "gpt-4.1-mini"

    verdict: Dict[str, Any] = _call_openai_verdict_model(
        requirement_text=requirement_text,
        evidence=evidence,
        openai_model=model_id,
    )

    # Normalize + enforce guardrails
    verdict = _enforce_verdict_guardrails(
        requirement_text=requirement_text, evidence=evidence, verdict=verdict
    )

    # Normalize missing_or_contradictions to an array
    moc = verdict.get("missing_or_contradictions")
    if moc is None:
        verdict["missing_or_contradictions"] = []
    elif isinstance(moc, str):
        verdict["missing_or_contradictions"] = [moc]
    elif not isinstance(moc, list):
        verdict["missing_or_contradictions"] = [str(moc)]

    # Ensure matched_requirement_clauses is a list
    mrc = verdict.get("matched_requirement_clauses")
    if mrc is None:
        verdict["matched_requirement_clauses"] = []
    elif isinstance(mrc, str):
        verdict["matched_requirement_clauses"] = [mrc]
    elif not isinstance(mrc, list):
        verdict["matched_requirement_clauses"] = [str(mrc)]

    return verdict


__all__ = ["judge_checklist_item"]

