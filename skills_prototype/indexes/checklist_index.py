import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class ChecklistItem:
    sheet_name: str
    subsection_name: str
    item_name: str
    requirement_text: str
    item_summary: Optional[str] = None

    def checklist_id(self) -> str:
        # Stable ID used for report keys.
        return f"checklist::{self.sheet_name}::{self.subsection_name}::{self.item_name}"

    def excel_citation(self) -> str:
        return f"Excel: {self.sheet_name} / {self.subsection_name} / {self.item_name}"


@dataclass(frozen=True)
class ChecklistIndex:
    items: List[ChecklistItem]


def _workspace_root() -> Path:
    # skills_prototype/indexes/checklist_index.py -> skills_prototype -> repo root
    return Path(__file__).resolve().parents[2]


def load_checklist_index(path: Optional[str] = None) -> ChecklistIndex:
    """
    Loads and flattens `docs/review_checklist.json` into a list of checklist items.
    """
    if path is None:
        path_obj = _workspace_root() / "docs" / "review_checklist.json"
    else:
        path_obj = Path(path)

    data: Dict[str, Any] = json.loads(path_obj.read_text(encoding="utf-8"))

    items: List[ChecklistItem] = []
    for sheet in data.get("sheets", []):
        sheet_name = sheet.get("sheet_name")
        for subsection in sheet.get("subsections", []):
            subsection_name = subsection.get("subsection_name")
            for item in subsection.get("items", []):
                item_name = item.get("item")
                requirement_text = item.get("notes_verbatim") or ""
                if not sheet_name or not subsection_name or not item_name:
                    continue

                items.append(
                    ChecklistItem(
                        sheet_name=sheet_name,
                        subsection_name=subsection_name,
                        item_name=item_name,
                        requirement_text=requirement_text.strip(),
                        item_summary=item.get("summary"),
                    )
                )

    if not items:
        raise RuntimeError(f"No checklist items found in {path_obj}")

    return ChecklistIndex(items=items)


__all__ = ["ChecklistItem", "ChecklistIndex", "load_checklist_index"]

