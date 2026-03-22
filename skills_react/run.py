import argparse
import json
from pathlib import Path

from skills_react.agent import build_react_agent


def _extract_text_response(result: object) -> str:
    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        messages = result.get("messages") or []
        if messages:
            last = messages[-1]
            content = getattr(last, "content", None)
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
        try:
            return json.dumps(result, ensure_ascii=False, default=str, indent=2)
        except Exception:
            return str(result)
    return str(result)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run ReAct multi-skill PDF reviewer.")
    parser.add_argument("--pdf-path", required=True, help="Path to input PDF.")
    parser.add_argument("--max-pages", type=int, default=10, help="Max pages for skill selection.")
    parser.add_argument("--output", default="", help="Optional output JSON/text path.")
    args = parser.parse_args()

    agent = build_react_agent()
    user_prompt = (
        "Run the structural skills review workflow for this PDF.\n"
        f"pdf_path={args.pdf_path}\n"
        f"max_pages={args.max_pages}\n"
        "You must call select_subordinate_skills first."
    )
    result = agent.invoke({"messages": [{"role": "user", "content": user_prompt}]})
    text = _extract_text_response(result)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text, encoding="utf-8")
        print(f"Wrote {out_path}")
    else:
        print(text)


if __name__ == "__main__":
    main()

