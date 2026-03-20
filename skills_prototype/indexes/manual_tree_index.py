import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


def _workspace_root() -> Path:
    # skills_prototype/indexes/manual_tree_index.py -> skills_prototype -> repo root
    return Path(__file__).resolve().parents[2]


def _iter_nodes_recursive(node: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    yield node
    for child in node.get("nodes", []) or []:
        yield from _iter_nodes_recursive(child)


def redact_manual_text(text: str) -> str:
    """
    Redacts credential-like strings found in the training manual.
    We keep the text structure but remove sensitive substrings.
    """
    if not text:
        return text

    # Line-based redaction for the most sensitive patterns.
    sensitive_line_patterns = [
        r"(?i)\bpassword\b",
        r"(?i)\bactivation key\b",
        r"(?i)\busername\b",
        r"(?i)\bemail\b",  # Often includes internal account addresses/aliases.
    ]

    redacted_lines: List[str] = []
    for line in text.splitlines():
        if any(re.search(p, line) for p in sensitive_line_patterns):
            redacted_lines.append("[REDACTED]")
        else:
            redacted_lines.append(line)

    redacted = "\n".join(redacted_lines)

    # Also redact common key/value fields that might not be on their own line.
    redacted = re.sub(r"(?i)(activation\s*key\s*[:=]\s*).+", r"\1[REDACTED]", redacted)
    redacted = re.sub(r"(?i)(password\s*[:=]\s*).+", r"\1[REDACTED]", redacted)
    return redacted


@dataclass(frozen=True)
class ManualTreeIndex:
    roots: List[Dict[str, Any]]
    nodes_by_id: Dict[str, Dict[str, Any]]

    def get_node(self, node_id: str) -> Optional[Dict[str, Any]]:
        return self.nodes_by_id.get(node_id)


def _load_manual_json(path: Path) -> List[Dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RuntimeError("Expected training manual tree JSON to be an array of nodes.")
    return data


def load_manual_tree_index(path: Optional[str] = None) -> ManualTreeIndex:
    """
    Loads `docs/training manual tree.json` and builds `node_id -> node` lookup.
    """
    if path is None:
        path_obj = _workspace_root() / "docs" / "training manual tree.json"
    else:
        path_obj = Path(path)

    roots = _load_manual_json(path_obj)

    nodes_by_id: Dict[str, Dict[str, Any]] = {}
    for root in roots:
        for node in _iter_nodes_recursive(root):
            node_id = node.get("node_id")
            if node_id:
                nodes_by_id[str(node_id)] = node

    if not nodes_by_id:
        raise RuntimeError(f"No manual nodes indexed from {path_obj}")

    return ManualTreeIndex(roots=roots, nodes_by_id=nodes_by_id)


def manual_page_citation(node: Dict[str, Any]) -> str:
    start = node.get("start_index")
    end = node.get("end_index")
    if start is None and end is None:
        return "(Manual page unknown)"
    if start is None:
        return f"(Manual page {end})"
    if end is None or end == start:
        return f"(Manual page {start})"
    return f"(Manual page {start}-{end})"


__all__ = ["ManualTreeIndex", "load_manual_tree_index", "redact_manual_text", "manual_page_citation"]

