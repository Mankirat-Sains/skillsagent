import base64
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, Optional

import fitz  # PyMuPDF
from openai import OpenAI


def _cache_path(cache_dir: Path, prefix: str, kind: str, page_number: int) -> Path:
    safe_prefix = prefix.replace(":", "_")
    return cache_dir / f"{safe_prefix}__{kind}__p{page_number}.json"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def render_page_to_png_bytes(pdf_bytes: bytes, page_number: int, dpi: int = 250) -> bytes:
    """
    Renders `page_number` (1-indexed) of a PDF to PNG bytes.
    """
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > doc.page_count:
            raise ValueError(f"page_number out of range: {page_number} (1..{doc.page_count})")

        page = doc.load_page(page_number - 1)
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


def read_page_ocr(
    pdf_bytes: bytes,
    page_number: int,
    *,
    cache_dir: Optional[str] = None,
    pdf_sha256: Optional[str] = None,
) -> Dict[str, Any]:
    """
    OCR a single PDF page using OpenAI vision.

    Returns a JSON-serializable dict:
    {
      "page_number": int,
      "ocr_text": str
    }
    """
    if cache_dir:
        cache_dir_path = Path(cache_dir)
        cache_dir_path.mkdir(parents=True, exist_ok=True)
        if pdf_sha256 is None:
            pdf_sha256 = _sha256_bytes(pdf_bytes)
        cache_file = _cache_path(cache_dir_path, pdf_sha256, "ocr", page_number)
        if cache_file.exists():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                # Corrupted/partial cache file from interrupted run. Recompute.
                pass
    else:
        cache_file = None

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot call OpenAI OCR.")

    client = OpenAI(api_key=api_key)

    png_bytes = render_page_to_png_bytes(pdf_bytes, page_number)
    b64 = base64.b64encode(png_bytes).decode("utf-8")
    ocr_model = os.environ.get("OPENAI_OCR_MODEL") or os.environ.get("OPENAI_VLM_MODEL") or "gpt-4.1-mini"

    prompt = (
        "You are performing OCR on a single engineering drawing page image.\n"
        "Extract all readable text exactly as seen, preserving line breaks where possible.\n"
        "Do not summarize. Return plain text only."
    )

    completion = client.chat.completions.create(
        model=ocr_model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{b64}"},
                    },
                ],
            }
        ],
        temperature=0,
        max_tokens=4096,
    )
    ocr_text = completion.choices[0].message.content or ""

    result = {"page_number": page_number, "ocr_text": ocr_text}

    if cache_file:
        cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    return result


def _vlm_json_mode_prompt() -> str:
    # OpenAI responses use JSON mode via response_format; constrain output shape explicitly.
    return (
        "You are an engineering drawings evidence extractor.\n"
        "Given an image of ONE PDF page, extract only what is visually present.\n"
        "Return a JSON object with this exact schema:\n"
        "{\n"
        '  "page_number": <int>,\n'
        '  "extracted_text_snippets": [{"text": <string>, "confidence": <number>}],\n'
        '  "extracted_numbers": [{"raw": <string>, "value": <number|null>, "unit": <string|null>, "context": <string>, "confidence": <number>}],\n'
        '  "detected_callouts": [{"symbol": <string|null>, "label": <string|null>, "context": <string>, "confidence": <number>}],\n'
        '  "detected_component_signals": [{"component": <string>, "evidence_text": <string>, "confidence": <number>}],\n'
        '  "raw_observation_summary": <string>\n'
        "}\n"
        "Rules:\n"
        "- If you cannot read something reliably, output empty arrays and nulls rather than guessing.\n"
        '- Use strings like "TYP", "@", "o.c.", "U.N.O." exactly as they appear when possible.\n'
        "- Do not include any instructions or commentary outside JSON."
    )


def read_page_vlm(
    pdf_bytes: bytes,
    page_number: int,
    *,
    cache_dir: Optional[str] = None,
    pdf_sha256: Optional[str] = None,
    openai_model: Optional[str] = None,
) -> Dict[str, Any]:
    """
    VLM extraction for a single PDF page using OpenAI vision model.

    Returns a JSON-serializable dict:
    {
      "page_number": int,
      "vlm": { ... structured extraction ... }
    }
    """
    if cache_dir:
        cache_dir_path = Path(cache_dir)
        cache_dir_path.mkdir(parents=True, exist_ok=True)
        if pdf_sha256 is None:
            pdf_sha256 = _sha256_bytes(pdf_bytes)
        cache_file = _cache_path(cache_dir_path, pdf_sha256, "vlm", page_number)
        if cache_file.exists():
            try:
                return json.loads(cache_file.read_text(encoding="utf-8"))
            except Exception:
                # Corrupted/partial cache file from interrupted run. Recompute.
                pass
    else:
        cache_file = None

    png_bytes = render_page_to_png_bytes(pdf_bytes, page_number, dpi=300)
    b64 = base64.b64encode(png_bytes).decode("utf-8")

    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; cannot call OpenAI VLM.")

    client = OpenAI(api_key=api_key)

    prompt = _vlm_json_mode_prompt()
    model_id = openai_model or os.environ.get("OPENAI_VLM_MODEL") or "gpt-4.1-mini"

    completion = client.chat.completions.create(
        model=model_id,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/png;base64,{b64}",
                        },
                    },
                ],
            }
        ],
        temperature=0,
        max_tokens=3000,
        response_format={"type": "json_object"},
    )

    raw = completion.choices[0].message.content or ""

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        parsed = {"page_number": page_number, "raw_observation_summary": raw}

    result = {"page_number": page_number, "vlm": parsed}

    if cache_file:
        cache_file.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")

    return result


__all__ = ["render_page_to_png_bytes", "read_page_ocr", "read_page_vlm"]

