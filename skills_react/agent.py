from langchain.agents import create_agent
from langchain_openai import ChatOpenAI

from skills_react.config import DEFAULT_AGENT_MODEL
from skills_react.tools import (
    crop_page_region,
    execute_skill,
    extract_sheet_images,
    select_subordinate_skills,
)


SKILL_AGENT_SYSTEM_PROMPT = """You are a structural drawing review ReAct agent.

You MUST follow this tool order:
1) Call `select_subordinate_skills` FIRST using the given PDF path.
2) For each selected skill, call `extract_sheet_images` with the skill's page_numbers.
3) If an image is blurry/unclear, call `crop_page_region` for that page and region.
4) Call `execute_skill` for each selected skill with:
   - skill_name
   - skill_context (from selector)
   - sheet_images_base64 (from image extraction/crops)
5) Consolidate all skill outputs into a single final JSON summary.

Rules:
- Do not invent skill names.
- Use only skills returned by `select_subordinate_skills`.
- Use actual sheet images for execution, not only text.
"""


def build_react_agent():
    model = ChatOpenAI(model=DEFAULT_AGENT_MODEL, temperature=0)
    return create_agent(
        model=model,
        tools=[
            select_subordinate_skills,
            extract_sheet_images,
            crop_page_region,
            execute_skill,
        ],
        system_prompt=SKILL_AGENT_SYSTEM_PROMPT,
    )


__all__ = ["build_react_agent", "SKILL_AGENT_SYSTEM_PROMPT"]

