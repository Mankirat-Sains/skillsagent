import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import fitz
from openai import OpenAI


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from skills_prototype.tools.pdf_tools import read_page_vlm  # noqa: E402


def _load_env_file(env_path: Path) -> None:
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        raw = line.strip()
        if not raw or raw.startswith("#") or "=" not in raw:
            continue
        key, val = raw.split("=", 1)
        key = key.strip()
        val = val.strip().strip("'").strip('"')
        if key and key not in os.environ:
            os.environ[key] = val


def _pdf_num_pages(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return doc.page_count
    finally:
        doc.close()


def _reduce_page_vlm(page_number: int, vlm: Dict[str, Any]) -> Dict[str, Any]:
    snippets = vlm.get("extracted_text_snippets") or []
    numbers = vlm.get("extracted_numbers") or []
    callouts = vlm.get("detected_callouts") or []
    components = vlm.get("detected_component_signals") or []
    summary = (vlm.get("raw_observation_summary") or "")[:1000]
    return {
        "page_number": page_number,
        "summary": summary,
        "snippets": snippets[:20],
        "numbers": numbers[:30],
        "callouts": callouts[:20],
        "components": components[:20],
    }


def _build_vetter_prompt(skill_text: str, reduced_pages: List[Dict[str, Any]]) -> str:
    evidence = json.dumps(reduced_pages, ensure_ascii=False)
    return (
        "You are a strict structural drawing vetter.\n\n"
        "Follow this skill exactly:\n"
        f"{skill_text}\n\n"
        "You are given VLM evidence extracted from a helical pile review PDF.\n"
        "Use only the provided evidence. If evidence is insufficient, say so.\n"
        "Do not invent values.\n\n"
        "Return JSON only with this schema:\n"
        "{\n"
        '  "overall_verdict": "pass|fail|needs_review",\n'
        '  "confidence": 0.0,\n'
        '  "vetter_summary": "<short plain-English summary>",\n'
        '  "pile_reviews": [\n'
        "    {\n"
        '      "pile_id": "",\n'
        '      "tributary_area_sf": null,\n'
        '      "load_basis_psf": null,\n'
        '      "applied_load_lb": null,\n'
        '      "drawing_pile": "",\n'
        '      "required_pile": "",\n'
        '      "required_torque": null,\n'
        '      "result": "pass|fail|needs_review",\n'
        '      "reasoning": "",\n'
        '      "evidence_pages": []\n'
        "    }\n"
        "  ],\n"
        '  "gaps_or_uncertainties": []\n'
        "}\n\n"
        f"VLM evidence JSON:\n{evidence}\n"
    )


async def run(args: argparse.Namespace) -> None:
    test_dir = Path(__file__).resolve().parent
    _load_env_file(REPO_ROOT / ".env")
    os.environ.setdefault("OPENAI_API_KEY", args.openai_api_key or "")
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY missing. Set env var or put it in .env.")

    pdf_path = Path(args.pdf_path)
    skill_path = Path(args.skill_path)
    cache_dir = test_dir / ".cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    pdf_bytes = pdf_path.read_bytes()
    total_pages = _pdf_num_pages(pdf_bytes)
    page_limit = min(args.max_pages, total_pages) if args.max_pages > 0 else total_pages
    skill_text = skill_path.read_text(encoding="utf-8")

    reduced_pages: List[Dict[str, Any]] = []
    print(f"Processing {page_limit}/{total_pages} pages with VLM...")
    for page in range(1, page_limit + 1):
        print(f"  - Page {page}")
        vlm_res = await asyncio.to_thread(
            read_page_vlm,
            pdf_bytes,
            page,
            cache_dir=str(cache_dir),
            openai_model=args.vlm_model,
        )
        reduced_pages.append(_reduce_page_vlm(page, vlm_res.get("vlm") or {}))

    evidence_out = test_dir / "vlm_evidence.json"
    evidence_out.write_text(json.dumps(reduced_pages, indent=2, ensure_ascii=False), encoding="utf-8")

    client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
    prompt = _build_vetter_prompt(skill_text, reduced_pages)
    completion = client.chat.completions.create(
        model=args.reasoning_model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
        max_tokens=3500,
    )
    raw = completion.choices[0].message.content or "{}"
    parsed = json.loads(raw)
    parsed["_meta"] = {
        "pdf_path": str(pdf_path),
        "skill_path": str(skill_path),
        "pages_processed": page_limit,
        "total_pages": total_pages,
        "vlm_model": args.vlm_model,
        "reasoning_model": args.reasoning_model,
    }

    vetter_out = test_dir / "vetter_response.json"
    vetter_out.write_text(json.dumps(parsed, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Wrote {evidence_out}")
    print(f"Wrote {vetter_out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run helical pile skill + VLM and produce vetter JSON output.")
    parser.add_argument(
        "--pdf-path",
        default=str(REPO_ROOT / "docs" / "Helical Piles" / "26-01-080 Helical Pile Review.pdf"),
    )
    parser.add_argument("--skill-path", default=str(REPO_ROOT / "skills" / "helicalpile.md"))
    parser.add_argument("--max-pages", type=int, default=0, help="0 = all pages")
    parser.add_argument("--vlm-model", default="gpt-4.1-mini")
    parser.add_argument("--reasoning-model", default="gpt-4.1-mini")
    parser.add_argument("--openai-api-key", default="")
    args = parser.parse_args()
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
