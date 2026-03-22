import base64
import io
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

from langchain_core.tools import tool
from PIL import Image, ImageFilter

from skills_prototype.tools.pdf_tools import render_page_to_png_bytes


def _read_pdf_bytes(pdf_path: str) -> bytes:
    return Path(pdf_path).read_bytes()


def _normalize_page_numbers(page_numbers: List[int]) -> List[int]:
    out: List[int] = []
    for p in page_numbers:
        try:
            ip = int(p)
        except Exception:
            continue
        if ip > 0 and ip not in out:
            out.append(ip)
    return out


def render_page_region_to_png_bytes(
    pdf_bytes: bytes,
    page_number: int,
    rect: Tuple[float, float, float, float],
    dpi: int = 400,
) -> bytes:
    import fitz

    x, y, width, height = rect
    if width <= 0 or height <= 0:
        raise ValueError("width and height must be positive")

    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    try:
        if page_number < 1 or page_number > doc.page_count:
            raise ValueError(f"page_number out of range: {page_number} (1..{doc.page_count})")
        page = doc.load_page(page_number - 1)
        clip = fitz.Rect(float(x), float(y), float(x + width), float(y + height))
        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)
        pix = page.get_pixmap(matrix=matrix, clip=clip, alpha=False)
        return pix.tobytes("png")
    finally:
        doc.close()


@tool
def extract_sheet_images(pdf_path: str, page_numbers: List[int], dpi: int = 300) -> str:
    """
    Extract full-page sheet images from selected PDF pages.

    Returns JSON:
    {
      "images": [{"page_number": int, "base64": str}],
      "count": int
    }
    """
    pdf_bytes = _read_pdf_bytes(pdf_path)
    pages = _normalize_page_numbers(page_numbers)

    images: List[Dict[str, Any]] = []
    for page in pages:
        png_bytes = render_page_to_png_bytes(pdf_bytes, page, dpi=dpi)
        images.append(
            {
                "page_number": page,
                "base64": base64.b64encode(png_bytes).decode("utf-8"),
            }
        )
    return json.dumps({"images": images, "count": len(images)})


@tool
def crop_page_region(
    pdf_path: str,
    page_number: int,
    x: float,
    y: float,
    width: float,
    height: float,
    dpi: int = 400,
) -> str:
    """
    Crop a specific region from a PDF page and return a higher-resolution image.

    Coordinates are in PDF points (1/72 inch).
    Returns JSON:
    {
      "page_number": int,
      "region": {"x": float, "y": float, "width": float, "height": float},
      "base64": str
    }
    """
    pdf_bytes = _read_pdf_bytes(pdf_path)
    png_bytes = render_page_region_to_png_bytes(
        pdf_bytes=pdf_bytes,
        page_number=int(page_number),
        rect=(float(x), float(y), float(width), float(height)),
        dpi=int(dpi),
    )
    return json.dumps(
        {
            "page_number": int(page_number),
            "region": {"x": x, "y": y, "width": width, "height": height},
            "base64": base64.b64encode(png_bytes).decode("utf-8"),
        }
    )


@tool
def estimate_blur_score(base64_png: str) -> str:
    """
    Estimate image sharpness using variance of edge magnitude.
    Lower values are blurrier.
    """
    png = base64.b64decode(base64_png)
    image = Image.open(io.BytesIO(png)).convert("L")
    edges = image.filter(ImageFilter.FIND_EDGES)
    values = list(edges.getdata())
    if not values:
        score = 0.0
    else:
        mean = sum(values) / len(values)
        score = sum((v - mean) * (v - mean) for v in values) / len(values)
    return json.dumps({"blur_score": round(float(score), 3)})


__all__ = [
    "extract_sheet_images",
    "crop_page_region",
    "render_page_region_to_png_bytes",
    "estimate_blur_score",
]

