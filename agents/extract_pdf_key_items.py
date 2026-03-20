import argparse
import asyncio
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

import fitz
from openai import OpenAI

from agents.review_pipeline_contracts import KeyItem, write_key_items
from skills_prototype.tools.pdf_tools import read_page_ocr, read_page_vlm


def _pdf_num_pages(pdf_bytes: bytes) -> int:
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        return doc.page_count
    finally:
        doc.close()


def _safe_json_loads(raw: str) -> Dict[str, Any]:
    text = (raw or "").strip()
    if text.startswith("{") and text.endswith("}"):
        return json.loads(text)
    import re

    match = re.search(r"\{[\s\S]*\}", text)
    if not match:
        raise ValueError("No JSON object found in model response.")
    return json.loads(match.group(0))


def _build_key_item_prompt(extracted_pages: List[Dict[str, Any]]) -> str:
    compact_pages = []
    for p in extracted_pages:
        snippets = p.get("snippets", [])[:8]
        numbers = p.get("numbers", [])[:12]
        compact_pages.append(
            {
                "page_number": p["page_number"],
                "ocr_excerpt": p.get("ocr_excerpt", ""),
                "snippets": snippets,
                "numbers": numbers,
            }
        )
    return json.dumps(
        {
            "task": "Extract high-value structural review key items from a drawing PDF.",
            "rules": [
                "Use only provided OCR/VLM evidence.",
                "Output concise items that can be searched in standards/checklist indexes.",
                "Prefer concrete constraints such as dimensions, loads, spacing, and component checks.",
                "Return 8 to 25 key items.",
                "Respond with JSON only.",
            ],
            "output_schema": {
                "key_items": [
                    {
                        "item_text": "string",
                        "confidence": "number between 0 and 1",
                        "source_pages": [1],
                        "source_excerpt": "short quote",
                    }
                ]
            },
            "pages": compact_pages,
        },
        ensure_ascii=False,
    )


def _fallback_key_items(extracted_pages: List[Dict[str, Any]]) -> List[KeyItem]:
    vocab = Counter()
    for p in extracted_pages:
        for sn in p.get("snippets", []):
            s = (sn or "").strip()
            if len(s) >= 12:
                vocab[s] += 1

    out: List[KeyItem] = []
    for idx, (text, freq) in enumerate(vocab.most_common(15), start=1):
        first_page = None
        for p in extracted_pages:
            if text in p.get("snippets", []):
                first_page = p["page_number"]
                break
        if first_page is None:
            continue
        out.append(
            KeyItem(
                item_id=f"key_{idx:03d}",
                item_text=text,
                confidence=min(0.9, 0.4 + (0.1 * freq)),
                source_pages=[first_page],
                source_excerpt=text[:240],
                metadata={"method": "fallback"},
            )
        )
    return out


async def extract_key_items(pdf_path: str, output_path: str, cache_dir: str) -> int:
    pdf_bytes = Path(pdf_path).read_bytes()
    num_pages = _pdf_num_pages(pdf_bytes)
    os.makedirs(cache_dir, exist_ok=True)

    extracted_pages: List[Dict[str, Any]] = []
    for page in range(1, num_pages + 1):
        ocr_res = await asyncio.to_thread(read_page_ocr, pdf_bytes, page, cache_dir=cache_dir)
        vlm_res = await asyncio.to_thread(read_page_vlm, pdf_bytes, page, cache_dir=cache_dir)
        vlm = vlm_res.get("vlm") or {}

        snippets = [(s or {}).get("text", "").strip() for s in (vlm.get("extracted_text_snippets") or [])]
        snippets = [s for s in snippets if s]
        numbers = [(n or {}).get("raw", "").strip() for n in (vlm.get("extracted_numbers") or [])]
        numbers = [n for n in numbers if n]
        ocr_text = (ocr_res.get("ocr_text") or "").strip()

        extracted_pages.append(
            {
                "page_number": page,
                "ocr_excerpt": ocr_text[:500],
                "snippets": snippets,
                "numbers": numbers,
            }
        )

    key_items: List[KeyItem] = []
    api_key = os.environ.get("OPENAI_API_KEY")
    model_id = os.environ.get("OPENAI_REASONING_MODEL") or os.environ.get("OPENAI_VLM_MODEL") or "gpt-4.1-mini"
    if api_key:
        client = OpenAI(api_key=api_key)
        prompt = _build_key_item_prompt(extracted_pages)
        completion = client.chat.completions.create(
            model=model_id,
            messages=[
                {"role": "system", "content": "You extract key engineering review items from OCR/VLM evidence."},
                {"role": "user", "content": prompt},
            ],
            temperature=0,
            max_tokens=4000,
            response_format={"type": "json_object"},
        )
        parsed = _safe_json_loads(completion.choices[0].message.content or "{}")
        rows = parsed.get("key_items") or []
        for idx, row in enumerate(rows, start=1):
            text = (row.get("item_text") or "").strip()
            if not text:
                continue
            pages = row.get("source_pages") or []
            pages = [int(p) for p in pages if isinstance(p, (int, float, str)) and str(p).isdigit()]
            key_items.append(
                KeyItem(
                    item_id=f"key_{idx:03d}",
                    item_text=text,
                    confidence=float(row.get("confidence", 0.5)),
                    source_pages=sorted(set(pages)),
                    source_excerpt=(row.get("source_excerpt") or "")[:300],
                    metadata={"method": "llm"},
                )
            )

    if not key_items:
        key_items = _fallback_key_items(extracted_pages)

    write_key_items(output_path, key_items)
    return len(key_items)


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract key review items from a PDF.")
    parser.add_argument("--pdf-path", required=True, help="Input PDF path.")
    parser.add_argument("--output", required=True, help="Output key_items.json path.")
    parser.add_argument("--cache-dir", default=str(Path(__file__).resolve().parent / ".cache"))
    args = parser.parse_args()

    count = asyncio.run(extract_key_items(args.pdf_path, args.output, args.cache_dir))
    print(f"Wrote {count} key items to: {args.output}")


if __name__ == "__main__":
    main()

