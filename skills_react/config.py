import os
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SKILL_PATH = REPO_ROOT / "skills" / "helicalpile.md"
DEFAULT_CHECKLIST_PATH = REPO_ROOT / "docs" / "review_checklist.json"
DEFAULT_CACHE_DIR = REPO_ROOT / "skills_react" / ".cache"

DEFAULT_VLM_MODEL = os.environ.get("OPENAI_VLM_MODEL") or "gpt-4.1-mini"
DEFAULT_REASONING_MODEL = os.environ.get("OPENAI_REASONING_MODEL") or "gpt-4.1-mini"
DEFAULT_AGENT_MODEL = os.environ.get("OPENAI_AGENT_MODEL") or "gpt-4.1-mini"

