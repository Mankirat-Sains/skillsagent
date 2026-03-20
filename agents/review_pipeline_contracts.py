import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class KeyItem:
    item_id: str
    item_text: str
    confidence: float
    source_pages: List[int]
    source_excerpt: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalHit:
    source_index: str  # "review_checklist" | "training_manual_tree"
    node_id: str
    title: str
    summary: str
    text_excerpt: str
    score: float
    start_index: Optional[int] = None
    end_index: Optional[int] = None
    citation: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalContextItem:
    key_item_id: str
    key_item_text: str
    hits: List[RetrievalHit]
    merged_context: str


@dataclass
class DrawingReviewItem:
    key_item_id: str
    key_item_text: str
    status: str  # PASS | FAIL | NEEDS_REVIEW | UNVERIFIED
    evidence_pages: List[int]
    rationale: str
    missing_or_contradictions: List[str]
    supporting_quotes: List[str]
    citations: List[str]


@dataclass
class FinalReport:
    input_pdf: str
    generated_at_utc: str
    key_items_count: int
    retrieval_items_count: int
    review_items_count: int
    review_counts: Dict[str, int]
    key_items: List[KeyItem]
    retrieval_context: List[RetrievalContextItem]
    drawing_review: List[DrawingReviewItem]


def _write_json(path: str, payload: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def write_key_items(path: str, items: List[KeyItem]) -> None:
    _write_json(path, {"key_items": [asdict(i) for i in items]})


def read_key_items(path: str) -> List[KeyItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    items = data.get("key_items") or []
    return [KeyItem(**item) for item in items]


def write_retrieval_context(path: str, items: List[RetrievalContextItem]) -> None:
    serialized = []
    for item in items:
        payload = asdict(item)
        payload["hits"] = [asdict(h) for h in item.hits]
        serialized.append(payload)
    _write_json(path, {"retrieval_context": serialized})


def read_retrieval_context(path: str) -> List[RetrievalContextItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("retrieval_context") or []
    out: List[RetrievalContextItem] = []
    for row in rows:
        hits = [RetrievalHit(**h) for h in (row.get("hits") or [])]
        out.append(
            RetrievalContextItem(
                key_item_id=row.get("key_item_id", ""),
                key_item_text=row.get("key_item_text", ""),
                hits=hits,
                merged_context=row.get("merged_context", ""),
            )
        )
    return out


def write_drawing_review(path: str, items: List[DrawingReviewItem]) -> None:
    _write_json(path, {"drawing_review": [asdict(i) for i in items]})


def read_drawing_review(path: str) -> List[DrawingReviewItem]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = data.get("drawing_review") or []
    return [DrawingReviewItem(**row) for row in rows]


def write_final_report(path: str, report: FinalReport) -> None:
    payload = asdict(report)
    payload["key_items"] = [asdict(i) for i in report.key_items]
    payload["retrieval_context"] = [
        {
            **asdict(item),
            "hits": [asdict(h) for h in item.hits],
        }
        for item in report.retrieval_context
    ]
    payload["drawing_review"] = [asdict(i) for i in report.drawing_review]
    _write_json(path, payload)

