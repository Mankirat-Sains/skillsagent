import argparse
import html
import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from agents.review_pipeline_contracts import (
    RetrievalContextItem,
    RetrievalHit,
    read_key_items,
    write_retrieval_context,
)
from skills_prototype.indexes.manual_tree_index import redact_manual_text


def _tokenize(text: str) -> List[str]:
    parts = re.split(r"[^A-Za-z0-9]+", (text or "").lower())
    return [p for p in parts if len(p) >= 3]


def _score(query: str, text: str) -> float:
    q = set(_tokenize(query))
    if not q:
        return 0.0
    t = set(_tokenize(text))
    if not t:
        return 0.0
    return len(q.intersection(t)) / (len(q) ** 0.5)


def _manual_citation(start_index: Optional[int], end_index: Optional[int]) -> str:
    if start_index is None and end_index is None:
        return "(Manual page unknown)"
    if start_index is None:
        return f"(Manual page {end_index})"
    if end_index is None or start_index == end_index:
        return f"(Manual page {start_index})"
    return f"(Manual page {start_index}-{end_index})"


def _as_tree_from_checklist(data: Dict[str, Any]) -> Dict[str, Any]:
    root: Dict[str, Any] = {
        "node_id": "checklist_root",
        "title": data.get("workbook", "review_checklist"),
        "summary": data.get("description", ""),
        "text": data.get("description", ""),
        "start_index": None,
        "end_index": None,
        "nodes": [],
    }
    for s_idx, sheet in enumerate(data.get("sheets", []), start=1):
        sheet_node = {
            "node_id": f"S{s_idx:02d}",
            "title": sheet.get("sheet_name", ""),
            "summary": sheet.get("summary", ""),
            "text": sheet.get("summary", ""),
            "start_index": s_idx,
            "end_index": s_idx,
            "nodes": [],
        }
        for ss_idx, subsection in enumerate(sheet.get("subsections", []), start=1):
            subsection_node = {
                "node_id": f"S{s_idx:02d}-SS{ss_idx:02d}",
                "title": subsection.get("subsection_name", ""),
                "summary": subsection.get("summary", ""),
                "text": subsection.get("summary", ""),
                "start_index": s_idx,
                "end_index": s_idx,
                "nodes": [],
            }
            for i_idx, item in enumerate(subsection.get("items", []), start=1):
                leaf_text = (item.get("notes_verbatim") or "").strip()
                item_summary = (item.get("summary") or "").strip()
                text = f"{item_summary}\n{leaf_text}".strip()
                subsection_node["nodes"].append(
                    {
                        "node_id": f"S{s_idx:02d}-SS{ss_idx:02d}-I{i_idx:03d}",
                        "title": item.get("item", ""),
                        "summary": item_summary,
                        "text": text,
                        "start_index": s_idx,
                        "end_index": s_idx,
                        "nodes": [],
                    }
                )
            sheet_node["nodes"].append(subsection_node)
        root["nodes"].append(sheet_node)
    return root


def _pick_children(query: str, children: List[Dict[str, Any]], top_k: int = 4) -> List[Dict[str, Any]]:
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for child in children:
        blob = f"{child.get('title', '')}\n{child.get('summary', '')}\n{child.get('text', '')[:400]}"
        s = _score(query, blob)
        if s > 0:
            scored.append((s, child))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [node for _, node in scored[:top_k]]


def _flatten_hits(query: str, node: Dict[str, Any], source_index: str, max_depth: int = 4) -> List[RetrievalHit]:
    frontier = [node]
    leaves: List[Dict[str, Any]] = []
    for _ in range(max_depth):
        next_frontier = []
        for cur in frontier:
            children = cur.get("nodes") or []
            if not children:
                leaves.append(cur)
                continue
            next_frontier.extend(_pick_children(query, children))
        if not next_frontier:
            break
        frontier = next_frontier
    if frontier:
        leaves.extend(frontier)

    hits: List[RetrievalHit] = []
    seen = set()
    min_score = 0.55 if source_index == "training_manual_tree" else 0.35
    for n in leaves:
        node_id = str(n.get("node_id", ""))
        if node_id in seen:
            continue
        seen.add(node_id)
        text = (n.get("text") or "").strip()
        title = (n.get("title") or "").strip()
        summary = (n.get("summary") or "").strip()
        combined = f"{title}\n{summary}\n{text}"
        s = _score(query, combined)
        if s < min_score:
            continue
        if source_index == "training_manual_tree":
            text = redact_manual_text(text)
        start_index = n.get("start_index")
        end_index = n.get("end_index")
        citation = _manual_citation(start_index, end_index) if source_index == "training_manual_tree" else f"(Checklist sheet {start_index})"
        hits.append(
            RetrievalHit(
                source_index=source_index,
                node_id=node_id,
                title=title,
                summary=summary,
                text_excerpt=text[:700],
                score=round(float(s), 4),
                start_index=start_index if isinstance(start_index, int) else None,
                end_index=end_index if isinstance(end_index, int) else None,
                citation=citation,
            )
        )
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits[:6]


def _load_manual_tree(path: str) -> Dict[str, Any]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, list):
        if not data:
            return {"node_id": "manual_root", "title": "empty", "summary": "", "text": "", "nodes": []}
        root = data[0]
    else:
        root = data
    root = dict(root)
    root["text"] = html.unescape(root.get("text") or "")
    return root


def retrieve_dual_context(
    key_items_path: str,
    checklist_path: str,
    manual_tree_path: str,
    output_path: str,
) -> int:
    key_items = read_key_items(key_items_path)
    checklist_raw = json.loads(Path(checklist_path).read_text(encoding="utf-8"))
    checklist_tree = _as_tree_from_checklist(checklist_raw)
    manual_tree = _load_manual_tree(manual_tree_path)

    out: List[RetrievalContextItem] = []
    for item in key_items:
        query = item.item_text
        checklist_hits = _flatten_hits(query, checklist_tree, "review_checklist")
        manual_hits = _flatten_hits(query, manual_tree, "training_manual_tree")
        combined_hits = sorted(checklist_hits + manual_hits, key=lambda h: h.score, reverse=True)

        # De-duplicate by source + node id while preserving contradictory evidence across sources.
        deduped: List[RetrievalHit] = []
        seen = set()
        for hit in combined_hits:
            key = (hit.source_index, hit.node_id)
            if key in seen:
                continue
            seen.add(key)
            deduped.append(hit)

        merged_context = "\n\n".join(
            [
                f"[{h.source_index}] {h.title} {h.citation or ''}\n{h.text_excerpt}"
                for h in deduped[:10]
            ]
        )
        out.append(
            RetrievalContextItem(
                key_item_id=item.item_id,
                key_item_text=item.item_text,
                hits=deduped[:10],
                merged_context=merged_context,
            )
        )

    write_retrieval_context(output_path, out)
    return len(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Retrieve dual-index context for key items.")
    parser.add_argument("--key-items", required=True, help="Path to key_items.json")
    parser.add_argument("--checklist", default=str(Path(__file__).resolve().parents[1] / "docs" / "review_checklist.json"))
    parser.add_argument("--manual-tree", default=str(Path(__file__).resolve().parents[1] / "docs" / "training manual tree.json"))
    parser.add_argument("--output", required=True, help="Path to retrieval_context.json")
    args = parser.parse_args()

    count = retrieve_dual_context(
        key_items_path=args.key_items,
        checklist_path=args.checklist,
        manual_tree_path=args.manual_tree,
        output_path=args.output,
    )
    print(f"Wrote retrieval context for {count} key items to: {args.output}")


if __name__ == "__main__":
    main()

