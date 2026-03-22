import json
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

from skills_react.agent import build_react_agent


def _safe_json(text: str) -> Optional[Dict[str, Any]]:
    try:
        return json.loads(text)
    except Exception:
        return None


def _msg_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if text:
                    parts.append(text)
        return "\n".join(parts)
    return str(content)


def _parse_messages(messages: List[Any]) -> Dict[str, Any]:
    timeline: List[Dict[str, Any]] = []
    selected_skills: List[Dict[str, Any]] = []
    final_answer = ""

    for msg in messages:
        msg_type = msg.__class__.__name__
        content = _msg_text(getattr(msg, "content", ""))
        tool_name = getattr(msg, "name", "") or getattr(msg, "tool", "")
        tool_calls = getattr(msg, "tool_calls", None)

        if msg_type == "ToolMessage":
            parsed = _safe_json(content) if content else None
            timeline.append(
                {
                    "type": "tool_result",
                    "tool_name": tool_name or "(unknown_tool)",
                    "content": parsed if parsed is not None else content,
                }
            )
            if (tool_name or "").strip() == "select_subordinate_skills" and isinstance(parsed, dict):
                selected_skills = parsed.get("skills") or []
        else:
            item: Dict[str, Any] = {"type": "agent_message", "message_type": msg_type}
            if tool_calls:
                item["tool_calls"] = tool_calls
            if content:
                item["content"] = content
                final_answer = content
            timeline.append(item)

    return {
        "timeline": timeline,
        "selected_skills": selected_skills,
        "final_answer": final_answer,
    }


def main() -> None:
    st.set_page_config(page_title="Skills ReAct Debug UI", layout="wide")
    st.title("Skills ReAct Debug UI")
    st.caption("Upload a PDF, run the agent, and inspect tool decisions.")

    with st.sidebar:
        st.header("Run Settings")
        max_pages = st.number_input("Max pages for selector", min_value=1, max_value=200, value=10, step=1)
        run_button = st.button("Run Agent", type="primary")

    uploaded = st.file_uploader("Upload a PDF", type=["pdf"])
    if uploaded is None:
        st.info("Upload a PDF to begin.")
        return

    st.success(f"Loaded: {uploaded.name}")
    st.write(f"Size: {len(uploaded.getvalue()) / 1024:.1f} KB")

    if not run_button:
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getvalue())
        tmp_path = Path(tmp.name)

    try:
        with st.spinner("Running ReAct agent..."):
            agent = build_react_agent()
            prompt = (
                "Run the structural skills review workflow for this PDF.\n"
                f"pdf_path={tmp_path}\n"
                f"max_pages={int(max_pages)}\n"
                "You must call select_subordinate_skills first."
            )
            result = agent.invoke({"messages": [{"role": "user", "content": prompt}]})

        messages = result.get("messages") if isinstance(result, dict) else []
        parsed = _parse_messages(messages or [])

        st.subheader("Selected Skills")
        if parsed["selected_skills"]:
            st.json(parsed["selected_skills"])
        else:
            st.warning("No selected skills were detected in tool output.")

        st.subheader("Agent Final Output")
        if parsed["final_answer"]:
            st.markdown(parsed["final_answer"])
        else:
            st.info("No final text answer found.")

        st.subheader("Decision Timeline (Debug)")
        for idx, step in enumerate(parsed["timeline"], start=1):
            with st.expander(f"Step {idx}: {step.get('type')}"):
                st.json(step)

        st.subheader("Raw Result")
        st.write(result)
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


if __name__ == "__main__":
    main()

