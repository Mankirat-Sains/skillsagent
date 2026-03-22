import json
import os
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool
from openai import OpenAI

from skills_react.config import DEFAULT_REASONING_MODEL
from skills_react.registry.skill_loader import load_skill_instructions


def _normalize_images(sheet_images_base64: Optional[str]) -> List[Dict[str, Any]]:
    if not sheet_images_base64:
        return []
    try:
        data = json.loads(sheet_images_base64)
    except Exception:
        return []
    if isinstance(data, dict):
        data = data.get("images") or []
    out: List[Dict[str, Any]] = []
    for row in data:
        if not isinstance(row, dict):
            continue
        b64 = row.get("base64")
        page = row.get("page_number")
        if not b64:
            continue
        out.append({"page_number": page, "base64": b64})
    return out


def _helical_output_schema() -> Dict[str, Any]:
    return {
        "overall_verdict": "pass|fail|needs_review",
        "confidence": 0.0,
        "vetter_summary": "string",
        "pile_reviews": [
            {
                "pile_id": "string",
                "tributary_area_sf": None,
                "load_basis_psf": None,
                "applied_load_lb": None,
                "drawing_pile": "string",
                "required_pile": "string",
                "required_torque": None,
                "result": "pass|fail|needs_review",
                "reasoning": "string",
                "evidence_pages": [1],
            }
        ],
        "gaps_or_uncertainties": [],
    }


def _generic_output_schema() -> Dict[str, Any]:
    return {
        "overall_verdict": "pass|fail|needs_review",
        "confidence": 0.0,
        "summary": "string",
        "checks": [
            {
                "check_name": "string",
                "status": "pass|fail|needs_review|unverified",
                "reasoning": "string",
                "evidence_pages": [1],
            }
        ],
        "gaps_or_uncertainties": [],
    }


@tool
def execute_skill(
    skill_name: str,
    skill_context: str,
    sheet_images_base64: Optional[str] = None,
) -> str:
    """
    Execute one skill using instruction text + provided context + actual sheet images.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY missing. Skill execution requires model access.")

    instructions = load_skill_instructions(skill_name)
    images = _normalize_images(sheet_images_base64)
    output_schema = _helical_output_schema() if skill_name == "helical_pile" else _generic_output_schema()

    user_payload = {
        "skill_name": skill_name,
        "skill_context": skill_context,
        "rules": [
            "Use only the provided instructions, context, and attached sheet images.",
            "If evidence is not clear, mark needs_review or unverified.",
            "Do not invent values.",
        ],
        "output_schema": output_schema,
    }

    content: List[Dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Apply the skill instructions to the sheet images and return JSON only.\n\n"
                f"SKILL INSTRUCTIONS:\n{instructions}\n\n"
                f"CONTEXT JSON:\n{json.dumps(user_payload, ensure_ascii=False)}"
            ),
        }
    ]
    for img in images:
        b64 = img["base64"]
        content.append({"type": "text", "text": f"Sheet page_number: {img.get('page_number')}"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    client = OpenAI(api_key=api_key)
    completion = client.chat.completions.create(
        model=DEFAULT_REASONING_MODEL,
        messages=[{"role": "user", "content": content}],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=3500,
    )
    raw = completion.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    parsed["_meta"] = {
        "skill_name": skill_name,
        "images_used": len(images),
        "reasoning_model": DEFAULT_REASONING_MODEL,
    }
    return json.dumps(parsed, ensure_ascii=False)


__all__ = ["execute_skill"]

