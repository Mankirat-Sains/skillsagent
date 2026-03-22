from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from skills_react.config import DEFAULT_SKILL_PATH


@dataclass(frozen=True)
class SkillDefinition:
    skill_name: str
    description: str
    trigger_keywords: List[str]
    instructions_path: Optional[str] = None
    instructions_source: Optional[str] = None
    sheet: Optional[str] = None
    subsection: Optional[str] = None

    def as_prompt_row(self) -> Dict[str, object]:
        return {
            "skill_name": self.skill_name,
            "description": self.description,
            "trigger_keywords": self.trigger_keywords,
        }


def _skill_path() -> str:
    return str(Path(DEFAULT_SKILL_PATH))


SKILLS_REGISTRY: Dict[str, SkillDefinition] = {
    "helical_pile": SkillDefinition(
        skill_name="helical_pile",
        description="Helical pile review: tributary area, applied load, pile designation, and torque checks.",
        trigger_keywords=["helical", "pile", "screw pile", "torque", "pier", "hp", "p1", "p2", "p3"],
        instructions_path=_skill_path(),
    ),
    "floating_slab": SkillDefinition(
        skill_name="floating_slab",
        description="Floating slab review: thickened edges, insulation, slab reinforcement, and load/span limits.",
        trigger_keywords=["floating slab", "thickened edge", "slab on grade", "radiant", "insulation", "wwm"],
        instructions_source="review_checklist",
        sheet="Foundation",
        subsection="FLOATING SLABS",
    ),
    "foundation_wall": SkillDefinition(
        skill_name="foundation_wall",
        description="Foundation wall review: rebar, dowels, damp-proofing, and unsupported wall checks.",
        trigger_keywords=["foundation wall", "damp-proofing", "weeping tile", "dowel", "15m", "wall to footing"],
        instructions_source="review_checklist",
        sheet="Foundation",
        subsection="FOUNDATION WALL",
    ),
}


__all__ = ["SkillDefinition", "SKILLS_REGISTRY"]

