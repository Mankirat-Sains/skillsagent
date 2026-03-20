import base64
import json
import time
import os
from dataclasses import dataclass
from typing import Any, Dict, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from skills_prototype.indexes.checklist_index import load_checklist_index
from skills_prototype.indexes.manual_tree_index import load_manual_tree_index
from skills_prototype.pipeline.process_pdf import stream_process_pdf


app = FastAPI(title="SkillsAgent Standalone Review Prototype")


class ProcessPDFRequest(BaseModel):
    pdf_base64: str = Field(..., description="Base64 encoded PDF bytes")
    pdf_name: Optional[str] = Field(None, description="Original filename")


def _sse_event(payload: Dict[str, Any]) -> str:
    """
    SSE event format: `data: <json>\n\n`
    """
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


@dataclass
class LoadedIndexes:
    checklist: Any
    manual_tree: Any


_indexes: Optional[LoadedIndexes] = None


def _get_indexes() -> LoadedIndexes:
    global _indexes
    if _indexes is not None:
        return _indexes

    checklist = load_checklist_index()
    manual_tree = load_manual_tree_index()
    _indexes = LoadedIndexes(checklist=checklist, manual_tree=manual_tree)
    return _indexes


@app.post("/process-pdf")
async def process_pdf(req: ProcessPDFRequest):
    """
    Standalone endpoint:
    - Streams progress and a placeholder report for now.
    - Subsequent TODOs will implement OCR/VLM and per-item evaluation.
    """
    try:
        # Validate base64 early to fail fast.
        _ = base64.b64decode(req.pdf_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid `pdf_base64`")

    indexes = _get_indexes()

    async def event_stream():
        pdf_bytes = base64.b64decode(req.pdf_base64)
        cache_dir = os.path.join(os.path.dirname(__file__), ".cache")

        # Stream pipeline events directly as SSE.
        async for payload in stream_process_pdf(
            pdf_bytes=pdf_bytes,
            pdf_name=req.pdf_name,
            checklist_index=indexes.checklist,
            manual_index=indexes.manual_tree,
            cache_dir=cache_dir,
        ):
            yield _sse_event(payload)

    return StreamingResponse(event_stream(), media_type="text/event-stream")


__all__ = ["app"]

