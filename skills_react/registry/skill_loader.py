import json
from pathlib import Path
from typing import Dict, List

from skills_react.config import DEFAULT_CHECKLIST_PATH
from skills_react.registry.skills_registry import SKILLS_REGISTRY, SkillDefinition


def load_skill_registry() -> Dict[str, SkillDefinition]:
    return SKILLS_REGISTRY


def _load_checklist_payload(path: str | None = None) -> Dict[str, object]:
    checklist_path = Path(path) if path else Path(DEFAULT_CHECKLIST_PATH)
    return json.loads(checklist_path.read_text(encoding="utf-8"))


def _build_checklist_instructions(sheet_name: str, subsection_name: str) -> str:
    payload = _load_checklist_payload()
    sheets = payload.get("sheets", [])
    for sheet in sheets:
        if (sheet.get("sheet_name") or "").strip() != sheet_name.strip():
            continue
        for subsection in sheet.get("subsections", []):
            if (subsection.get("subsection_name") or "").strip() != subsection_name.strip():
                continue
            lines: List[str] = []
            lines.append(f"Skill Source: review_checklist.json")
            lines.append(f"Sheet: {sheet_name}")
            lines.append(f"Subsection: {subsection_name}")
            lines.append("")
            lines.append("Use this checklist exactly. For each item return PASS/FAIL/NEEDS_REVIEW, reasoning, and evidence pages.")
            lines.append("")
            for idx, item in enumerate(subsection.get("items", []), start=1):
                name = (item.get("item") or "").strip()
                summary = (item.get("summary") or "").strip()
                notes = (item.get("notes_verbatim") or "").strip()
                lines.append(f"{idx}. {name}")
                if summary:
                    lines.append(f"   Summary: {summary}")
                if notes:
                    lines.append(f"   Requirement: {notes}")
                lines.append("")
            return "\n".join(lines).strip()
    raise ValueError(f"Could not locate checklist section: sheet={sheet_name} subsection={subsection_name}")


def load_skill_instructions(skill_name: str) -> str:
    registry = load_skill_registry()
    skill = registry.get(skill_name)
    if not skill:
        raise ValueError(f"Unknown skill: {skill_name}")

    if skill.instructions_path:
        return Path(skill.instructions_path).read_text(encoding="utf-8")

    if skill.instructions_source == "review_checklist":
        if not skill.sheet or not skill.subsection:
            raise ValueError(f"Skill missing checklist mapping: {skill_name}")
        return _build_checklist_instructions(skill.sheet, skill.subsection)

    raise ValueError(f"No instruction source configured for skill: {skill_name}")


__all__ = ["load_skill_registry", "load_skill_instructions"]

