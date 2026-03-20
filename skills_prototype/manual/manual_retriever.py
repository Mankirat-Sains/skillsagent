import math
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from skills_prototype.indexes.manual_tree_index import ManualTreeIndex, manual_page_citation, redact_manual_text


STOP_WORDS = {
    "the",
    "and",
    "for",
    "to",
    "of",
    "in",
    "on",
    "with",
    "as",
    "or",
    "it",
    "is",
    "are",
    "be",
    "this",
    "that",
    "by",
    "an",
    "at",
    "from",
    "into",
    "we",
    "you",
    "your",
    "should",
    "must",
    "verify",
    "check",
    "confirm",
    "ensure",
    "note",
    "if",
}


def _tokenize(query: str) -> List[str]:
    q = query or ""
    parts = re.split(r"[^A-Za-z0-9]+", q.lower())
    return [p for p in parts if p and p not in STOP_WORDS and len(p) >= 3]


def _node_text_for_scoring(node: Dict[str, Any]) -> str:
    # Keep it small for scoring and to avoid secrets leaking into logs/prompt.
    title = node.get("title") or ""
    summary = node.get("summary") or ""
    return f"{title}\n{summary}"


def _score_tokens(node: Dict[str, Any], q_tokens: Set[str]) -> float:
    text = _node_text_for_scoring(node).lower()
    if not q_tokens:
        return 0.0
    hit_count = sum(1 for t in q_tokens if t in text)
    # Mild normalization so longer summaries don't dominate.
    denom = math.sqrt(max(1, len(q_tokens)))
    return hit_count / denom


def retrieve_manual_sections(
    manual_index: ManualTreeIndex,
    query: str,
    *,
    max_depth: int = 4,
    beam_width: int = 6,
    top_k: int = 4,
) -> List[Dict[str, Any]]:
    """
    Deterministic manual retrieval for "next actions".

    Beam-search-ish traversal over the manual tree using token overlap.
    This does not call an LLM, and therefore does not hallucinate.
    """
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return []

    # Beam search across children.
    frontier: List[Dict[str, Any]] = list(manual_index.roots)
    visited: Set[str] = set()
    scored: List[Tuple[float, Dict[str, Any]]] = []

    for depth in range(max_depth):
        if not frontier:
            break
        next_frontier: List[Dict[str, Any]] = []

        for node in frontier:
            node_id = str(node.get("node_id") or "")
            if node_id and node_id in visited:
                continue
            if node_id:
                visited.add(node_id)

            children = node.get("nodes") or []
            if not children:
                continue

            # Score each child relative to the query.
            child_scores: List[Tuple[float, Dict[str, Any]]] = []
            for c in children:
                score = _score_tokens(c, q_tokens)
                if score > 0:
                    child_scores.append((score, c))

            # Keep beam_width best children.
            child_scores.sort(key=lambda x: x[0], reverse=True)
            for score, c in child_scores[:beam_width]:
                next_frontier.append(c)
                scored.append((score, c))

        frontier = next_frontier

    # If traversal found nothing, fall back to scanning all indexed nodes.
    if not scored:
        for node in manual_index.nodes_by_id.values():
            score = _score_tokens(node, q_tokens)
            if score > 0:
                scored.append((score, node))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected_nodes = [n for _, n in scored[:top_k]]

    out: List[Dict[str, Any]] = []
    for n in selected_nodes:
        txt = n.get("text") or ""
        # Redact credentials if present.
        redacted = redact_manual_text(txt)
        excerpt = redacted[:2000] if redacted else ""
        out.append(
            {
                "node_id": n.get("node_id"),
                "title": n.get("title"),
                "score": float(_score_tokens(n, q_tokens)),
                "start_index": n.get("start_index"),
                "end_index": n.get("end_index"),
                "manual_citation": manual_page_citation(n),
                "text_excerpt": excerpt,
            }
        )
    return out


__all__ = ["retrieve_manual_sections"]

