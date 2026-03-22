import json
import os
from pathlib import Path
from typing import Any, Dict, List

from langchain_core.tools import tool
from openai import OpenAI

from skills_prototype.tools.pdf_tools import read_page_vlm
from skills_react.config import DEFAULT_CACHE_DIR, DEFAULT_VLM_MODEL
from skills_react.registry.skill_loader import load_skill_instructions, load_skill_registry


def _reduce_vlm(page_number: int, vlm: Dict[str, Any]) -> Dict[str, Any]:
    snippets = vlm.get("extracted_text_snippets") or []
    numbers = vlm.get("extracted_numbers") or []
    callouts = vlm.get("detected_callouts") or []
    components = vlm.get("detected_component_signals") or []
    return {
        "page_number": page_number,
        "summary": (vlm.get("raw_observation_summary") or "")[:1000],
        "snippets": snippets[:20],
        "numbers": numbers[:30],
        "callouts": callouts[:20],
        "components": components[:20],
    }


def _keyword_fallback(registry_rows: List[Dict[str, Any]], pages: List[Dict[str, Any]]) -> Dict[str, Any]:
    skills: List[Dict[str, Any]] = []
    full_text_by_page: Dict[int, str] = {}
    for page in pages:
        page_num = int(page["page_number"])
        snippets = " ".join((s or {}).get("text", "") for s in (page.get("snippets") or []))
        summary = page.get("summary", "")
        full_text_by_page[page_num] = f"{summary} {snippets}".lower()

    for row in registry_rows:
        kws = [k.lower() for k in (row.get("trigger_keywords") or [])]
        matched_pages = sorted(
            p for p, txt in full_text_by_page.items() if any(k in txt for k in kws)
        )
        if not matched_pages:
            continue
        skills.append(
            {
                "skill_name": row["skill_name"],
                "page_numbers": matched_pages,
                "sheet_context": f"Matched trigger keywords for {row['skill_name']} on pages {matched_pages}",
                "confidence": 0.5,
            }
        )
    return {"skills": skills, "method": "keyword_fallback"}


def _build_selector_prompt(registry_rows: List[Dict[str, Any]], reduced_pages: List[Dict[str, Any]]) -> str:
    readable_skills = []
    for row in registry_rows:
        readable_skills.append(
            {
                "skill_name": row.get("skill_name", ""),
                "description": row.get("description", ""),
                "instruction_excerpt": row.get("instruction_excerpt", ""),
            }
        )
    return json.dumps(
        {
            "task": "Select subsidiary structural-review skills relevant to this PDF.",
            "selector_intent": (
                "Classify pages into the most relevant review skill(s) using semantic understanding of each "
                "skill description and instruction excerpt. Do not rely on exact keyword matching."
            ),
            "rules": [
                "Use only provided VLM evidence and skill definitions.",
                "Return all applicable skills with supporting page numbers.",
                "If uncertain, include skill with lower confidence and explain in sheet_context.",
                "Do not invent skill names.",
                "Prefer semantic matching against skill descriptions and instruction excerpts over literal token matching.",
                "Only select a skill when the page evidence aligns with what the skill is meant to validate.",
            ],
            "decision_policy": {
                "primary_signal": "semantic_alignment_with_skill_description_and_instruction_excerpt",
                "secondary_signal": "trigger_keywords_if_present",
                "confidence_guidance": {
                    "high": "strong alignment with explicit evidence and expected checks for that skill",
                    "medium": "partial alignment with plausible but incomplete evidence",
                    "low": "weak alignment or uncertain evidence",
                },
            },
            "output_schema": {
                "skills": [
                    {
                        "skill_name": "string from provided skill list",
                        "page_numbers": [1],
                        "sheet_context": "brief explanation of what was seen and why this skill applies",
                        "confidence": 0.0,
                    }
                ],
                "reasoning": "brief rationale",
            },
            "available_skills_readable": readable_skills,
            "available_skills": registry_rows,
            "page_evidence": reduced_pages,
            "critical_requirement": (
                "You MUST choose only from available_skills_readable / available_skills. "
                "Base the decision on each skill description and instruction_excerpt."
            ),
        },
        ensure_ascii=False,
    )


@tool
def select_subordinate_skills(pdf_path: str, max_pages: int = 10) -> str:
    """
    Mandatory first step for the ReAct agent.
    Uses VLM evidence from the PDF to choose which subsidiary skills should run.
    """
    pdf_bytes = Path(pdf_path).read_bytes()
    cache_dir = str(DEFAULT_CACHE_DIR)
    Path(cache_dir).mkdir(parents=True, exist_ok=True)

    registry = load_skill_registry()
    registry_rows: List[Dict[str, Any]] = []
    for skill in registry.values():
        instruction_excerpt = ""
        try:
            full_instructions = load_skill_instructions(skill.skill_name)
            instruction_excerpt = (full_instructions or "").strip()[:700]
        except Exception:
            # Keep selector resilient even if one skill's instructions cannot be loaded.
            instruction_excerpt = ""

        row = skill.as_prompt_row()
        row["instruction_excerpt"] = instruction_excerpt
        registry_rows.append(row)

    import fitz

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        total_pages = doc.page_count
    finally:
        doc.close()
    page_cap = min(total_pages, max_pages if max_pages > 0 else total_pages)

    reduced_pages: List[Dict[str, Any]] = []
    for page in range(1, page_cap + 1):
        vlm_res = read_page_vlm(
            pdf_bytes,
            page,
            cache_dir=cache_dir,
            openai_model=DEFAULT_VLM_MODEL,
        )
        reduced_pages.append(_reduce_vlm(page, vlm_res.get("vlm") or {}))

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        return json.dumps(_keyword_fallback(registry_rows, reduced_pages))

    client = OpenAI(api_key=api_key)
    prompt = _build_selector_prompt(registry_rows, reduced_pages)
    completion = client.chat.completions.create(
        model=DEFAULT_VLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=2400,
    )
    raw = completion.choices[0].message.content or "{}"
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = _keyword_fallback(registry_rows, reduced_pages)

    skills = parsed.get("skills") or []
    cleaned: List[Dict[str, Any]] = []
    valid_names = set(registry.keys())
    for s in skills:
        name = (s.get("skill_name") or "").strip()
        if name not in valid_names:
            continue
        pages = sorted({int(p) for p in (s.get("page_numbers") or []) if str(p).isdigit()})
        if not pages:
            continue
        cleaned.append(
            {
                "skill_name": name,
                "page_numbers": pages,
                "sheet_context": (s.get("sheet_context") or "").strip(),
                "confidence": float(s.get("confidence", 0.5)),
            }
        )

    if not cleaned:
        fallback = _keyword_fallback(registry_rows, reduced_pages)
        cleaned = fallback.get("skills", [])

    return json.dumps(
        {
            "skills": cleaned,
            "total_pages_scanned": page_cap,
            "method": "llm_selector",
        }
    )


__all__ = ["select_subordinate_skills"]

