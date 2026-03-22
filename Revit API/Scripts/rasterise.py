# -*- coding: utf-8 -*-
"""
rasterise.py
============
Converts each PDF sheet to a PNG, aligns JSON bounding boxes to pixel
coordinates, and draws a colour-coded debug overlay so you can visually
verify that every bbox lands in the right place.

Usage (run from any Python 3 environment):
    pip install pymupdf Pillow
    python rasterise.py

Outputs (inside OUTPUT_DIR):
    <sheet_number>.png          -- clean rasterised sheet
    <sheet_number>_debug.png    -- same image with coloured bboxes drawn on it
    <sheet_number>_aligned.json -- original JSON + pixel_bbox added to every
                                   annotation that has a sheet_bbox
"""

import os
import json
import re

try:
    import fitz          # PyMuPDF
except ImportError:
    raise ImportError("Run:  pip install pymupdf")

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    raise ImportError("Run:  pip install Pillow")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

PDF_PATH    = r"C:\Users\brian\skillsagent\Revit API\PDF\Chad Flemming 60x80 Farm Shed (25-01-133) - 2025-04-09 - Issued For Review.pdf"
BASE_OUTPUT_ROOT = r"C:\Users\brian\skillsagent\Revit API\Output Files"
JSON_DIR    = r"C:\Users\brian\skillsagent\Revit API\Output Files\Project Number_Project Name"
OUTPUT_DIR  = r"C:\Users\brian\skillsagent\Revit API\Output Files\Project Number_Project Name\Rasterized"
DPI         = 300   # must match the DPI used in revitapi.py
SHEET_FILTER = None  # set to None to process all sheets

# Colour scheme for the debug overlay (R, G, B, A)
COLOURS = {
    "elements":   (0,   120, 255, 160),   # blue  -- walls, floors etc.
    "tags":       (255, 180,   0, 200),   # amber -- tags
    "dimensions": (0,   200,  80, 200),   # green -- dimensions
    "text_notes": (220,  50,  50, 180),   # red   -- text notes
    "viewports":   (160,   0, 220, 160),   # purple -- viewport outlines
    "view_titles": (255, 100, 200, 200),   # pink   -- view title / scale label
}

# ---------------------------------------------------------------------------
# HELPERS
# ---------------------------------------------------------------------------

MM_PER_INCH   = 25.4
PIXELS_PER_MM = DPI / MM_PER_INCH   # ~11.811 px/mm


def mm_to_px(u_mm, v_mm, image_height_px, offset_u=0.0, offset_v=0.0):
    """
    Convert Revit sheet UV (mm) -> image pixel (x, y).
    Revit V axis goes UP; image Y axis goes DOWN -> flip.
    offset_u / offset_v handle any translation between the Revit sheet
    origin and the PDF page origin (usually 0 but tunable).
    """
    x = (u_mm - offset_u) * PIXELS_PER_MM
    y = image_height_px - (v_mm - offset_v) * PIXELS_PER_MM
    return x, y


def bbox_to_pixel_rect(bbox, image_height_px, offset_u=0.0, offset_v=0.0):
    """
    Convert a sheet_bbox dict to (x1, y1, x2, y2) in pixel space.
    Returns None if bbox is null.
    """
    if bbox is None:
        return None
    x1, y1 = mm_to_px(bbox["min_u_mm"], bbox["max_v_mm"],
                       image_height_px, offset_u, offset_v)
    x2, y2 = mm_to_px(bbox["max_u_mm"], bbox["min_v_mm"],
                       image_height_px, offset_u, offset_v)
    return (x1, y1, x2, y2)


def draw_rect(draw, rect, colour, label=None):
    """Draw a filled semi-transparent rectangle + optional label."""
    if rect is None:
        return
    x1, y1, x2, y2 = rect
    # Clamp to image bounds
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])
    draw.rectangle([x1, y1, x2, y2], outline=colour[:3], width=2)
    if label:
        draw.text((x1 + 2, y1 + 1), label, fill=colour[:3])


def extract_sheet_number_from_pdf_text(page):
    """
    Try to find the sheet number (e.g. 'S1.0') from the text on a PDF page.
    Looks for common patterns like 'S1.0', 'A1.0', 'S3.1', etc.
    """
    text = page.get_text()
    matches = re.findall(r'\b([A-Z]{1,3}\d+\.\d+)\b', text)
    if matches:
        # Return the last match (sheet numbers are usually in the title block
        # at the bottom right -- which tends to appear last in PDF text order)
        return matches[-1]
    return None


def load_json_index(json_dir):
    """
    Build a dict  sheet_number -> json_path  from all *.json files in json_dir.
    Skips manifest and project info files.
    """
    index = {}
    for fname in os.listdir(json_dir):
        if not fname.endswith(".json"):
            continue
        if fname.startswith("_"):
            continue
        sheet_num = fname[:-5]   # strip .json
        index[sheet_num] = os.path.join(json_dir, fname)
    return index


def load_manifest_sheet_order(json_dir):
    """
    Read _manifest.json if present and return ordered sheet numbers.
    """
    manifest_path = os.path.join(json_dir, "_manifest.json")
    if not os.path.exists(manifest_path):
        return []
    try:
        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        return [s.get("sheet_number") for s in manifest.get("sheets", []) if s.get("sheet_number")]
    except Exception:
        return []


def resolve_json_dir(base_root, preferred_json_dir):
    """
    Resolve the project JSON directory.
    Preference order:
      1) preferred_json_dir (if valid)
      2) newest folder under base_root containing _manifest.json
    """
    if preferred_json_dir and os.path.exists(os.path.join(preferred_json_dir, "_manifest.json")):
        return preferred_json_dir

    if not os.path.isdir(base_root):
        return preferred_json_dir

    candidates = []
    for name in os.listdir(base_root):
        p = os.path.join(base_root, name)
        if os.path.isdir(p) and os.path.exists(os.path.join(p, "_manifest.json")):
            candidates.append(p)

    if not candidates:
        return preferred_json_dir

    candidates.sort(key=lambda p: os.path.getmtime(os.path.join(p, "_manifest.json")), reverse=True)
    return candidates[0]


# ---------------------------------------------------------------------------
# COORDINATE OFFSET AUTO-DETECTION
# ---------------------------------------------------------------------------

def detect_offset(sheet_data, pdf_page_width_mm, pdf_page_height_mm):
    """
    Revit's sheet UV origin is the lower-left corner of the title block
    family — not necessarily (0,0) on the PDF page.

    The Revit extraction script saves origin_u_mm / origin_v_mm from the
    title block bounding box Min.U / Min.V.  Those are the exact offsets.

    page_x_mm = (u_mm - origin_u_mm)
    page_y_from_bottom_mm = (v_mm - origin_v_mm)
    """
    meta = sheet_data.get("sheet_metadata", {})
    origin_u = meta.get("origin_u_mm")
    origin_v = meta.get("origin_v_mm")

    if origin_u is not None and origin_v is not None:
        print("  Using title block origin: u={0:.2f}mm  v={1:.2f}mm".format(
              origin_u, origin_v))
        return origin_u, origin_v

    # Fallback: estimate from sheet dims vs page dims
    sheet_w = meta.get("width_mm")
    sheet_h = meta.get("height_mm")
    if sheet_w and sheet_h:
        return (pdf_page_width_mm - sheet_w) / 2.0, \
               (pdf_page_height_mm - sheet_h) / 2.0

    return 0.0, 0.0


# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def process():
    global JSON_DIR, OUTPUT_DIR
    JSON_DIR = resolve_json_dir(BASE_OUTPUT_ROOT, JSON_DIR)
    OUTPUT_DIR = os.path.join(JSON_DIR, "Rasterized")
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    json_index = load_json_index(JSON_DIR)
    manifest_order = load_manifest_sheet_order(JSON_DIR)
    print("JSON sheets found: {0}".format(list(json_index.keys())))
    if manifest_order:
        print("Manifest sheet order loaded ({0} sheets)".format(len(manifest_order)))

    pdf = fitz.open(PDF_PATH)
    print("PDF pages: {0}".format(len(pdf)))

    matched   = 0
    unmatched = 0

    for page_num in range(len(pdf)):
        page = pdf[page_num]

        # --- Match PDF page to JSON ---
        detected_sheet_num = extract_sheet_number_from_pdf_text(page)
        sheet_num = detected_sheet_num
        print("\nPage {0}: detected sheet number '{1}'".format(
            page_num + 1, detected_sheet_num))

        # Prefer direct text detection. If that fails, use manifest order as fallback.
        if sheet_num not in json_index and page_num < len(manifest_order):
            fallback_sheet = manifest_order[page_num]
            if fallback_sheet in json_index:
                sheet_num = fallback_sheet
                print("  Using manifest fallback: '{0}'".format(sheet_num))

        if SHEET_FILTER is not None and sheet_num not in SHEET_FILTER:
            print("  Skipping (not in SHEET_FILTER)")
            continue

        if sheet_num not in json_index:
            print("  No matching JSON found -- skipping")
            unmatched += 1
            continue

        json_path = json_index[sheet_num]
        with open(json_path, "r", encoding="utf-8") as f:
            sheet_data = json.load(f)

        # --- Rasterise PDF page ---
        matrix = fitz.Matrix(DPI / 72.0, DPI / 72.0)
        pix    = page.get_pixmap(matrix=matrix, alpha=False)
        img    = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

        image_w_px = img.width
        image_h_px = img.height

        # PDF page size in mm
        pdf_w_mm = page.rect.width  * MM_PER_INCH / 72.0
        pdf_h_mm = page.rect.height * MM_PER_INCH / 72.0
        print("  PDF page: {0:.1f} x {1:.1f} mm  |  "
              "Rasterised: {2} x {3} px".format(
              pdf_w_mm, pdf_h_mm, image_w_px, image_h_px))

        offset_u, offset_v = detect_offset(sheet_data, pdf_w_mm, pdf_h_mm)
        print("  Coordinate offset: u={0:.2f}mm  v={1:.2f}mm".format(
              offset_u, offset_v))

        # --- Save clean PNG ---
        clean_path = os.path.join(OUTPUT_DIR, "{0}.png".format(sheet_num))
        img.save(clean_path)
        print("  Saved clean PNG: {0}".format(clean_path))

        # --- Draw debug overlay ---
        debug_img  = img.copy().convert("RGBA")
        overlay    = Image.new("RGBA", debug_img.size, (0, 0, 0, 0))
        draw       = ImageDraw.Draw(overlay)

        bbox_count = 0

        def draw_group(items, colour, label_key=None):
            nonlocal bbox_count
            for item in items:
                rect = bbox_to_pixel_rect(
                    item.get("sheet_bbox"), image_h_px, offset_u, offset_v)
                if rect:
                    label = str(item.get(label_key, ""))[:20] if label_key else None
                    draw_rect(draw, rect, colour, label)
                    bbox_count += 1

        # Viewports (draw first so they're underneath)
        for vp in sheet_data.get("viewports", []):
            rect = bbox_to_pixel_rect(
                vp.get("sheet_bbox"), image_h_px, offset_u, offset_v)
            if rect:
                draw.rectangle(rect,
                    outline=COLOURS["viewports"][:3], width=3)
                draw.text((rect[0] + 4, rect[1] + 4),
                    vp.get("view_name", "")[:30],
                    fill=COLOURS["viewports"][:3])
                bbox_count += 1

        draw_group(sheet_data.get("elements",   []),
                   COLOURS["elements"],   label_key="category")
        draw_group(sheet_data.get("tags",        []),
                   COLOURS["tags"],       label_key="tag_text")
        draw_group(sheet_data.get("dimensions",  []),
                   COLOURS["dimensions"], label_key="value_string")
        draw_group(sheet_data.get("text_notes",  []),
                   COLOURS["text_notes"])
        draw_group(sheet_data.get("view_titles", []),
                   COLOURS["view_titles"])

        # Composite overlay onto image
        debug_img = Image.alpha_composite(debug_img, overlay).convert("RGB")

        debug_path = os.path.join(
            OUTPUT_DIR, "{0}_debug.png".format(sheet_num))
        debug_img.save(debug_path)
        print("  Saved debug PNG ({0} bboxes): {1}".format(
              bbox_count, debug_path))

        # --- Save aligned JSON (original + pixel_bbox added) ---
        def add_pixel_bbox(items):
            for item in items:
                rect = bbox_to_pixel_rect(
                    item.get("sheet_bbox"), image_h_px, offset_u, offset_v)
                if rect:
                    item["pixel_bbox"] = {
                        "x1": round(rect[0], 1),
                        "y1": round(rect[1], 1),
                        "x2": round(rect[2], 1),
                        "y2": round(rect[3], 1),
                    }

        add_pixel_bbox(sheet_data.get("elements",  []))
        add_pixel_bbox(sheet_data.get("tags",       []))
        add_pixel_bbox(sheet_data.get("dimensions", []))
        add_pixel_bbox(sheet_data.get("text_notes", []))
        add_pixel_bbox(sheet_data.get("viewports",   []))
        add_pixel_bbox(sheet_data.get("view_titles", []))
        sheet_data["image_file"]     = "{0}.png".format(sheet_num)
        sheet_data["image_width_px"] = image_w_px
        sheet_data["image_height_px"]= image_h_px
        sheet_data["offset_u_mm"]    = offset_u
        sheet_data["offset_v_mm"]    = offset_v

        aligned_path = os.path.join(
            OUTPUT_DIR, "{0}_aligned.json".format(sheet_num))
        with open(aligned_path, "w", encoding="utf-8") as f:
            json.dump(sheet_data, f, indent=2, ensure_ascii=False)
        print("  Saved aligned JSON: {0}".format(aligned_path))

        matched += 1

    pdf.close()
    print("\n=== Done: {0} matched, {1} unmatched ===".format(
          matched, unmatched))


if __name__ == "__main__":
    process()
