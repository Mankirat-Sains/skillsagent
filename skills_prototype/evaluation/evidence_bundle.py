import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "")).strip().lower()


def extract_requirement_phrases(requirement_text: str) -> List[str]:
    """
    Extract candidate phrases from the checklist requirement to search for in OCR/VLM evidence.
    This is used ONLY for evidence discovery, not for verdict decisions.
    """
    text = requirement_text or ""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    candidates: List[str] = []

    # Numeric-heavy lines often contain the real constraint.
    for ln in lines:
        if re.search(r"\d", ln):
            candidates.append(ln)

    # Also add meaningful substrings from non-numeric lines.
    for ln in lines:
        if not re.search(r"\d", ln):
            # Keep longer tokens/segments that are likely to be meaningful notes.
            # Keep a conservative set of punctuation; put '-' at end so it's literal.
            cleaned = re.sub(r"[^a-zA-Z0-9@\"'./+() -]+", " ", ln)
            cleaned = _norm(cleaned)
            tokens = [t for t in cleaned.split(" ") if len(t) >= 4]
            # Prefer adding up to a few top tokens, not the whole line (less brittle).
            for t in tokens[:6]:
                candidates.append(t)

    # Deduplicate while preserving order
    seen = set()
    out: List[str] = []
    for c in candidates:
        c2 = _norm(c)
        if not c2 or c2 in seen:
            continue
        seen.add(c2)
        out.append(c.strip())
    return out


def _find_snippet(ocr_text: str, needle: str, *, max_chars: int = 220) -> Optional[str]:
    """
    Find a snippet from ocr_text around the first occurrence of needle (case-insensitive).
    """
    if not ocr_text or not needle:
        return None

    ocr_norm = ocr_text.lower()
    needle_norm = needle.lower()
    idx = ocr_norm.find(needle_norm)
    if idx < 0:
        return None

    start = max(0, idx - max_chars // 2)
    end = min(len(ocr_text), idx + len(needle) + max_chars // 2)
    snippet = ocr_text[start:end].strip()
    return snippet


def _extract_numeric_tokens(requirement_text: str) -> List[str]:
    """
    Extract numeric tokens like '24"', '10 psf', '25m', '200 sqm' from requirement text.
    Used to match extracted numbers from VLM or digits in OCR.
    """
    txt = requirement_text or ""
    # Capture patterns like 10 psf, 25m, 4'-0", 1/2", etc.
    # Keep it conservative (no heavy parsing into floats).
    patterns = [
        r"\b\d+\s*psf\b",
        r"\b\d+\s*kpa\b",
        r"\b\d+\s*kn\b",
        r"\b\d+\s*lbs\b",
        r"\b\d+\s*kN\b",
        r"\b\d+\s*m\b",
        r"\b\d+\s*sqm\b",
        r"\b\d+\s*ft\b",
        r"\b\d+\s*in\b",
        r"\b\d+['’]\s*-\s*\d+\"?\b",
        r"\b\d+[-–]\s*\d+\"?\b",
        r"\b\d+/\d+\"",
        r"\b\d+\"",
        r"\b\d+\s*o\.c\.\b",
        r"\b\d+\s*o\.c\.\b",
        r"\b@\s*\d+\"",
        r"\b\d+\s*oc\b",
        r"\b\d+\s*o\.c\b",
        r"\b\d+(\.\d+)?\b",
    ]

    found: List[str] = []
    for p in patterns:
        for m in re.finditer(p, txt, flags=re.IGNORECASE):
            token = m.group(0).strip()
            if token and token not in found:
                found.append(token)
    return found


@dataclass(frozen=True)
class EvidenceQuote:
    source: str  # "ocr" or "vlm"
    page_number: int
    text: str


@dataclass(frozen=True)
class EvidenceBundle:
    requirement_text: str
    evidence_pdf_pages: List[int]
    evidence_quotes: List[EvidenceQuote]
    support_score: float
    low_support: bool

    # Extra debug fields (kept small)
    matched_phrases: List[str]
    matched_numeric_tokens: List[str]


def build_evidence_bundle(
    *,
    checklist_requirement_text: str,
    ocr_by_page: Dict[int, str],
    vlm_by_page: Dict[int, Dict[str, Any]],
    max_quotes: int = 6,
) -> EvidenceBundle:
    """
    Evidence discovery for one checklist item.

    Important: this returns evidence candidates only (it does not decide PASS/FAIL).
    """
    requirement_text = checklist_requirement_text or ""
    requirement_phrases = extract_requirement_phrases(requirement_text)
    numeric_tokens = _extract_numeric_tokens(requirement_text)

    matched_phrases: List[str] = []
    matched_numeric_tokens: List[str] = []
    quotes: List[EvidenceQuote] = []
    pages_with_evidence: set[int] = set()

    # 1) OCR phrase matching
    if requirement_phrases:
        for page_number, ocr_text in ocr_by_page.items():
            if not ocr_text:
                continue
            ocr_norm = _norm(ocr_text)
            for phrase in requirement_phrases:
                phrase_norm = _norm(phrase)
                if not phrase_norm:
                    continue
                if phrase_norm in ocr_norm:
                    matched_phrases.append(phrase)
                    pages_with_evidence.add(page_number)
                    snippet = _find_snippet(ocr_text, phrase)
                    if snippet and len(quotes) < max_quotes:
                        quotes.append(EvidenceQuote(source="ocr", page_number=page_number, text=snippet))
                    # Avoid excessive work if we already have evidence for this page.
                    if len(quotes) >= max_quotes:
                        break
            if len(quotes) >= max_quotes:
                break

    # 2) OCR digit/numeric-token matching (more tolerant)
    if numeric_tokens:
        for page_number, ocr_text in ocr_by_page.items():
            if not ocr_text:
                continue
            ocr_norm = ocr_text.lower()
            for tok in numeric_tokens:
                tok_norm = tok.lower()
                if tok_norm in ocr_norm:
                    matched_numeric_tokens.append(tok)
                    pages_with_evidence.add(page_number)
                    if len(quotes) < max_quotes:
                        snippet = _find_snippet(ocr_text, tok)
                        if snippet:
                            quotes.append(
                                EvidenceQuote(source="ocr", page_number=page_number, text=snippet)
                            )
                    if len(quotes) >= max_quotes:
                        break
            if len(quotes) >= max_quotes:
                break

    # 3) VLM structured matching
    for page_number, vlm in vlm_by_page.items():
        if not vlm:
            continue
        extracted_numbers = vlm.get("extracted_numbers", []) or []
        extracted_text_snippets = vlm.get("extracted_text_snippets", []) or []
        detected_callouts = vlm.get("detected_callouts", []) or []

        # Text snippet matches
        for snip in extracted_text_snippets:
            t = (snip or {}).get("text")
            if not t:
                continue
            sn = _norm(t)
            if requirement_phrases:
                if any(_norm(p) and _norm(p) in sn for p in requirement_phrases[:10]):
                    pages_with_evidence.add(page_number)
                    if len(quotes) < max_quotes:
                        quotes.append(EvidenceQuote(source="vlm", page_number=page_number, text=t))

        # Numeric matches
        for num in extracted_numbers:
            raw = (num or {}).get("raw") or ""
            if not raw:
                continue
            raw_norm = _norm(raw)
            if numeric_tokens and any(_norm(tok) in raw_norm for tok in numeric_tokens):
                pages_with_evidence.add(page_number)
                if raw not in matched_numeric_tokens:
                    matched_numeric_tokens.append(raw)
                if len(quotes) < max_quotes:
                    ctx = (num or {}).get("context") or raw
                    quotes.append(EvidenceQuote(source="vlm", page_number=page_number, text=ctx))

        # Callout matches (e.g., TYP / o.c. / U.N.O.)
        for callout in detected_callouts:
            ctx = (callout or {}).get("context") or ""
            ctx_norm = _norm(ctx)
            if re.search(r"\bTYP\b", requirement_text, flags=re.IGNORECASE) and re.search(
                r"\bTYP\b", ctx_norm, flags=re.IGNORECASE
            ):
                pages_with_evidence.add(page_number)
                if len(quotes) < max_quotes:
                    quotes.append(EvidenceQuote(source="vlm", page_number=page_number, text=ctx))

    evidence_pdf_pages = sorted(pages_with_evidence)

    # Simple support score: how many matched phrases / numeric tokens we found.
    # Keep it conservative to avoid false PASS.
    support_score = 0.0
    if requirement_text.strip():
        denom = max(1, min(len(requirement_phrases) + len(numeric_tokens), 20))
        support_score = min(1.0, (len(set(matched_phrases)) + len(set(matched_numeric_tokens))) / denom)

    low_support = support_score < 0.25

    # Dedup matched lists
    matched_phrases_dedup = []
    seenp = set()
    for p in matched_phrases:
        pn = _norm(p)
        if pn and pn not in seenp:
            seenp.add(pn)
            matched_phrases_dedup.append(p)

    matched_numeric_tokens_dedup = []
    seenn = set()
    for t in matched_numeric_tokens:
        tn = _norm(t)
        if tn and tn not in seenn:
            seenn.add(tn)
            matched_numeric_tokens_dedup.append(t)

    return EvidenceBundle(
        requirement_text=requirement_text,
        evidence_pdf_pages=evidence_pdf_pages,
        evidence_quotes=quotes,
        support_score=support_score,
        low_support=low_support,
        matched_phrases=matched_phrases_dedup[:10],
        matched_numeric_tokens=matched_numeric_tokens_dedup[:10],
    )


__all__ = [
    "EvidenceBundle",
    "EvidenceQuote",
    "build_evidence_bundle",
    "extract_requirement_phrases",
]

