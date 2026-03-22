# -*- coding: utf-8 -*-
"""
rasterise_drafting.py
=====================
Rasterizes PDF pages and overlays bounding boxes from
`drafting_view_extraction.py` JSON (drafting_sheets/<sheet>.json).

By default processes every JSON in that folder (each sheet). Set SHEET_FILTER
to limit. PDF page per sheet: SHEET_TO_PDF_PAGE overrides; otherwise the PDF
is searched for the sheet number in page text.

Usage (Python 3 + pymupdf + Pillow):
    pip install pymupdf Pillow
    python rasterise_drafting.py

Outputs (under RESOLVED_OUTPUT_DIR):
    <sheet_number>.png
    <sheet_number>_debug.png
    <sheet_number>_aligned.json
"""

import os
import json
import re

try:
    import fitz  # PyMuPDF
except ImportError:
    raise ImportError("Run: pip install pymupdf")

try:
    from PIL import Image, ImageDraw
except ImportError:
    raise ImportError("Run: pip install Pillow")

# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

PDF_PATH = (
    r"C:\Users\brian\skillsagent\Revit API\PDF\Mark Craig 60' x 100' Shed Addition "
    r"(25-01-101) - 2025-01-30 -  Stamped.pdf"
)
BASE_OUTPUT_ROOT = r"C:\Users\brian\skillsagent\Revit API\Output Files"
# drafting_view_extraction.py output: set to
#   ...\Output Files\<Revit project folder name>\drafting_sheets
# after you run the plugin on the Ray Wilts model. Use "" to pick the newest
# */drafting_sheets under BASE_OUTPUT_ROOT (by JSON mtime).
DRAFTING_JSON_DIR = ""

# Where to write PNG + aligned JSON (created if missing)
DRAFTING_RASTER_SUBDIR = "RasterizedDrafting"

DPI = 300
# None = rasterize every *.json in the drafting_sheets folder (each sheet).
# Or e.g. {"S1.0", "S2.1"} to process only those.
SHEET_FILTER = None

# Optional: 0-based PDF page index per sheet (overrides text search for that sheet).
# Leave empty {} so each sheet is matched by scanning PDF text for sheet numbers.
# Example: "S1.0": 1  means PDF page 2 (index 1).
SHEET_TO_PDF_PAGE = {}

MM_PER_INCH = 25.4
PIXELS_PER_MM = DPI / MM_PER_INCH

# Layer colours (R, G, B, A) — viewport first (underneath)
COLOURS = {
    "viewport_outline": (160, 0, 220, 200),
    "viewport_label": (90, 90, 90, 220),
    "text_notes": (220, 50, 50, 180),
    "dimensions": (0, 200, 80, 200),
    "tags": (255, 180, 0, 200),
    "detail_lines_and_curves": (0, 120, 255, 160),
    "filled_regions": (0, 180, 200, 140),
    "detail_components": (180, 100, 255, 180),
}

# Match drafting_view_extraction.py — align element union to viewport outline.
DRAFTING_LAYER_KEYS = [
    "text_notes",
    "dimensions",
    "tags",
    "detail_lines_and_curves",
    "filled_regions",
    "detail_components",
]
# Keep in sync with drafting_view_extraction.py (see comment there).
VIEWPORT_CALIBRATION_MODE = "centroid"
VIEWPORT_CALIBRATION_EPS_MM = 0.5


# ---------------------------------------------------------------------------
# COORDINATE HELPERS (match rasterise.py)
# ---------------------------------------------------------------------------

def mm_to_px(u_mm, v_mm, image_height_px, offset_u=0.0, offset_v=0.0):
    x = (u_mm - offset_u) * PIXELS_PER_MM
    y = image_height_px - (v_mm - offset_v) * PIXELS_PER_MM
    return x, y


def bbox_to_pixel_rect(bbox, image_height_px, offset_u=0.0, offset_v=0.0):
    if bbox is None:
        return None
    x1, y1 = mm_to_px(
        bbox["min_u_mm"], bbox["max_v_mm"], image_height_px, offset_u, offset_v
    )
    x2, y2 = mm_to_px(
        bbox["max_u_mm"], bbox["min_v_mm"], image_height_px, offset_u, offset_v
    )
    return (x1, y1, x2, y2)


def offset_bbox_mm(bbox_dict, du_mm, dv_mm):
    if bbox_dict is None:
        return None
    return {
        "min_u_mm": round(bbox_dict["min_u_mm"] + du_mm, 3),
        "min_v_mm": round(bbox_dict["min_v_mm"] + dv_mm, 3),
        "max_u_mm": round(bbox_dict["max_u_mm"] + du_mm, 3),
        "max_v_mm": round(bbox_dict["max_v_mm"] + dv_mm, 3),
    }


def union_bbox_dicts(bboxes):
    if not bboxes:
        return None
    return {
        "min_u_mm": min(b["min_u_mm"] for b in bboxes),
        "min_v_mm": min(b["min_v_mm"] for b in bboxes),
        "max_u_mm": max(b["max_u_mm"] for b in bboxes),
        "max_v_mm": max(b["max_v_mm"] for b in bboxes),
    }


def _map_linear(x, in_min, in_max, out_min, out_max, eps):
    si = in_max - in_min
    if si < eps:
        return (out_min + out_max) / 2.0
    return out_min + (x - in_min) / si * (out_max - out_min)


def _calibrate_bbox_affine_range(bbox, union, outline, eps):
    nu0 = _map_linear(
        bbox["min_u_mm"],
        union["min_u_mm"],
        union["max_u_mm"],
        outline["min_u_mm"],
        outline["max_u_mm"],
        eps,
    )
    nu1 = _map_linear(
        bbox["max_u_mm"],
        union["min_u_mm"],
        union["max_u_mm"],
        outline["min_u_mm"],
        outline["max_u_mm"],
        eps,
    )
    nv0 = _map_linear(
        bbox["min_v_mm"],
        union["min_v_mm"],
        union["max_v_mm"],
        outline["min_v_mm"],
        outline["max_v_mm"],
        eps,
    )
    nv1 = _map_linear(
        bbox["max_v_mm"],
        union["min_v_mm"],
        union["max_v_mm"],
        outline["min_v_mm"],
        outline["max_v_mm"],
        eps,
    )
    return {
        "min_u_mm": round(min(nu0, nu1), 3),
        "max_u_mm": round(max(nu0, nu1), 3),
        "min_v_mm": round(min(nv0, nv1), 3),
        "max_v_mm": round(max(nv0, nv1), 3),
    }


def _calibrate_bbox_affine_u_translate_v_centroid(bbox, union, outline, eps):
    """Affine on U; V gets centroid translation only (no vertical scale)."""
    nu0 = _map_linear(
        bbox["min_u_mm"],
        union["min_u_mm"],
        union["max_u_mm"],
        outline["min_u_mm"],
        outline["max_u_mm"],
        eps,
    )
    nu1 = _map_linear(
        bbox["max_u_mm"],
        union["min_u_mm"],
        union["max_u_mm"],
        outline["min_u_mm"],
        outline["max_u_mm"],
        eps,
    )
    ou_c_v = (outline["min_v_mm"] + outline["max_v_mm"]) / 2.0
    un_c_v = (union["min_v_mm"] + union["max_v_mm"]) / 2.0
    dv = ou_c_v - un_c_v
    nv0 = bbox["min_v_mm"] + dv
    nv1 = bbox["max_v_mm"] + dv
    return {
        "min_u_mm": round(min(nu0, nu1), 3),
        "max_u_mm": round(max(nu0, nu1), 3),
        "min_v_mm": round(min(nv0, nv1), 3),
        "max_v_mm": round(max(nv0, nv1), 3),
    }


def calibrate_curve_geometry_points(block, union, outline, eps, meta):
    """Match drafting_view_extraction.calibrate_curve_geometry_points."""
    md = meta.get("method_detail")
    if not md:
        return
    items = block.get("detail_lines_and_curves") or []
    for item in items:
        cg = item.get("curve_geometry")
        if not cg:
            continue
        pts = cg.get("points_sheet_mm")
        if not pts:
            continue
        new_list = []
        for p in pts:
            u = p.get("u_mm")
            v = p.get("v_mm")
            if u is None or v is None:
                new_list.append(p)
                continue
            try:
                if md == "affine_range_uv":
                    nu = _map_linear(
                        u,
                        union["min_u_mm"],
                        union["max_u_mm"],
                        outline["min_u_mm"],
                        outline["max_u_mm"],
                        eps,
                    )
                    nv = _map_linear(
                        v,
                        union["min_v_mm"],
                        union["max_v_mm"],
                        outline["min_v_mm"],
                        outline["max_v_mm"],
                        eps,
                    )
                elif md == "affine_range_u_translate_v_centroid":
                    nu = _map_linear(
                        u,
                        union["min_u_mm"],
                        union["max_u_mm"],
                        outline["min_u_mm"],
                        outline["max_u_mm"],
                        eps,
                    )
                    dv = float(meta.get("delta_v_mm", 0))
                    nv = v + dv
                elif md in ("translation_centroid", "translation_min_corner"):
                    du = float(meta.get("delta_u_mm", 0))
                    dv = float(meta.get("delta_v_mm", 0))
                    nu = u + du
                    nv = v + dv
                else:
                    nu, nv = u, v
                q = dict(p)
                q["u_mm"] = round(nu, 4)
                q["v_mm"] = round(nv, 4)
                new_list.append(q)
            except Exception:
                new_list.append(p)
        cg["points_sheet_mm"] = new_list


def apply_viewport_calibration_if_needed(block):
    """
    If extraction did not apply calibration, align element bboxes to the
    trusted viewport outline (same logic as drafting_view_extraction.py).
    """
    if block.get("viewport_calibration", {}).get("applied"):
        return
    outline = block.get("viewport_outline_sheet_mm")
    if outline is None:
        return
    boxes = []
    for k in DRAFTING_LAYER_KEYS:
        for item in block.get(k) or []:
            b = item.get("sheet_bbox")
            if b is not None:
                boxes.append(b)
    if not boxes:
        return
    union = union_bbox_dicts(boxes)
    if union is None:
        return

    eps = VIEWPORT_CALIBRATION_EPS_MM
    mode = VIEWPORT_CALIBRATION_MODE
    su = union["max_u_mm"] - union["min_u_mm"]
    sv = union["max_v_mm"] - union["min_v_mm"]
    ou = outline["max_u_mm"] - outline["min_u_mm"]
    ov = outline["max_v_mm"] - outline["min_v_mm"]

    use_affine_uv = (
        mode == "affine_range"
        and su >= eps
        and sv >= eps
        and ou >= eps
        and ov >= eps
    )
    use_affine_u = mode == "affine_range_u_translate_v" and su >= eps and ou >= eps

    meta = {"applied": True, "mode": mode, "applied_in": "rasterise_drafting"}

    if use_affine_uv:
        meta.update({
            "method_detail": "affine_range_uv",
            "scale_u": round(ou / su, 6),
            "scale_v": round(ov / sv, 6),
            "union_span_u_mm": round(su, 3),
            "union_span_v_mm": round(sv, 3),
            "outline_span_u_mm": round(ou, 3),
            "outline_span_v_mm": round(ov, 3),
        })
        for k in DRAFTING_LAYER_KEYS:
            for item in block.get(k) or []:
                b = item.get("sheet_bbox")
                if b is not None:
                    item["sheet_bbox"] = _calibrate_bbox_affine_range(
                        b, union, outline, eps
                    )
        block["viewport_calibration"] = meta
        calibrate_curve_geometry_points(block, union, outline, eps, meta)
        return

    if use_affine_u:
        ou_c_v = (outline["min_v_mm"] + outline["max_v_mm"]) / 2.0
        un_c_v = (union["min_v_mm"] + union["max_v_mm"]) / 2.0
        dv = ou_c_v - un_c_v
        meta.update({
            "method_detail": "affine_range_u_translate_v_centroid",
            "scale_u": round(ou / su, 6),
            "scale_v": 1.0,
            "delta_v_mm": round(dv, 3),
            "union_span_u_mm": round(su, 3),
            "union_span_v_mm": round(sv, 3),
            "outline_span_u_mm": round(ou, 3),
            "outline_span_v_mm": round(ov, 3),
        })
        for k in DRAFTING_LAYER_KEYS:
            for item in block.get(k) or []:
                b = item.get("sheet_bbox")
                if b is not None:
                    item["sheet_bbox"] = _calibrate_bbox_affine_u_translate_v_centroid(
                        b, union, outline, eps
                    )
        block["viewport_calibration"] = meta
        calibrate_curve_geometry_points(block, union, outline, eps, meta)
        return

    if mode == "min":
        du = outline["min_u_mm"] - union["min_u_mm"]
        dv = outline["min_v_mm"] - union["min_v_mm"]
        meta["method_detail"] = "translation_min_corner"
    else:
        ou_c_u = (outline["min_u_mm"] + outline["max_u_mm"]) / 2.0
        ou_c_v = (outline["min_v_mm"] + outline["max_v_mm"]) / 2.0
        un_c_u = (union["min_u_mm"] + union["max_u_mm"]) / 2.0
        un_c_v = (union["min_v_mm"] + union["max_v_mm"]) / 2.0
        du = ou_c_u - un_c_u
        dv = ou_c_v - un_c_v
        meta["method_detail"] = "translation_centroid"
    meta["delta_u_mm"] = round(du, 3)
    meta["delta_v_mm"] = round(dv, 3)
    for k in DRAFTING_LAYER_KEYS:
        for item in block.get(k) or []:
            b = item.get("sheet_bbox")
            if b is not None:
                item["sheet_bbox"] = offset_bbox_mm(b, du, dv)
    block["viewport_calibration"] = meta
    calibrate_curve_geometry_points(block, union, outline, eps, meta)


def draw_rect_outline(draw, rect, colour, width=2):
    if rect is None:
        return
    x1, y1, x2, y2 = rect
    x1, x2 = sorted([x1, x2])
    y1, y2 = sorted([y1, y2])
    draw.rectangle([x1, y1, x2, y2], outline=colour[:3], width=width)


def extract_sheet_number_from_pdf_text(page):
    text = page.get_text()
    matches = re.findall(r"\b([A-Z]{1,3}\d+\.\d+)\b", text)
    if matches:
        return matches[-1]
    return None


def detect_offset(sheet_data, pdf_page_width_mm, pdf_page_height_mm):
    meta = sheet_data.get("sheet_metadata", {})
    origin_u = meta.get("origin_u_mm")
    origin_v = meta.get("origin_v_mm")
    if origin_u is not None and origin_v is not None:
        print(
            "  Using title block origin: u={0:.2f}mm  v={1:.2f}mm".format(
                origin_u, origin_v
            )
        )
        return origin_u, origin_v
    sheet_w = meta.get("width_mm")
    sheet_h = meta.get("height_mm")
    if sheet_w and sheet_h:
        return (pdf_page_width_mm - sheet_w) / 2.0, (pdf_page_height_mm - sheet_h) / 2.0
    return 0.0, 0.0


def load_drafting_json_index(drafting_dir):
    """sheet_number -> path"""
    index = {}
    if not os.path.isdir(drafting_dir):
        return index
    for fname in os.listdir(drafting_dir):
        if not fname.endswith(".json"):
            continue
        if fname.startswith("_"):
            continue
        sheet_num = fname[:-5]
        index[sheet_num] = os.path.join(drafting_dir, fname)
    return index


def resolve_drafting_json_dir(base_root, preferred):
    """
    Prefer explicit preferred path if it exists and has json files.
    Else pick newest project folder under base_root that contains drafting_sheets/*.json.
    """
    if preferred and os.path.isdir(preferred):
        for fname in os.listdir(preferred):
            if fname.endswith(".json") and not fname.startswith("_"):
                return preferred

    if not os.path.isdir(base_root):
        return preferred

    candidates = []
    for name in os.listdir(base_root):
        sub = os.path.join(base_root, name, "drafting_sheets")
        if not os.path.isdir(sub):
            continue
        has_json = any(
            f.endswith(".json") and not f.startswith("_") for f in os.listdir(sub)
        )
        if has_json:
            candidates.append(sub)

    if not candidates:
        return preferred

    def newest_mtime(d):
        m = 0.0
        try:
            for f in os.listdir(d):
                if f.endswith(".json") and not f.startswith("_"):
                    p = os.path.join(d, f)
                    m = max(m, os.path.getmtime(p))
        except OSError:
            pass
        return m

    candidates.sort(key=newest_mtime, reverse=True)
    return candidates[0]


def find_pdf_page_for_sheet(pdf, sheet_num):
    """0-based page index, or None."""
    for i in range(len(pdf)):
        page = pdf[i]
        detected = extract_sheet_number_from_pdf_text(page)
        if detected == sheet_num:
            return i
    return None


def add_pixel_bbox_to_items(items, image_h_px, offset_u, offset_v):
    for item in items:
        rect = bbox_to_pixel_rect(
            item.get("sheet_bbox"), image_h_px, offset_u, offset_v
        )
        if rect:
            item["pixel_bbox"] = {
                "x1": round(rect[0], 1),
                "y1": round(rect[1], 1),
                "x2": round(rect[2], 1),
                "y2": round(rect[3], 1),
            }


def process_one_sheet(sheet_num, json_path, pdf, page_index, output_dir):
    with open(json_path, "r", encoding="utf-8") as f:
        sheet_data = json.load(f)

    page = pdf[page_index]
    matrix = fitz.Matrix(DPI / 72.0, DPI / 72.0)
    pix = page.get_pixmap(matrix=matrix, alpha=False)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)

    image_w_px = img.width
    image_h_px = img.height
    pdf_w_mm = page.rect.width * MM_PER_INCH / 72.0
    pdf_h_mm = page.rect.height * MM_PER_INCH / 72.0

    print(
        "  PDF page {0} (0-based {1}): {2:.1f} x {3:.1f} mm | {4} x {5} px".format(
            page_index + 1, page_index, pdf_w_mm, pdf_h_mm, image_w_px, image_h_px
        )
    )

    offset_u, offset_v = detect_offset(sheet_data, pdf_w_mm, pdf_h_mm)
    print(
        "  Coordinate offset: u={0:.2f}mm  v={1:.2f}mm".format(offset_u, offset_v)
    )

    clean_path = os.path.join(output_dir, "{0}.png".format(sheet_num))
    img.save(clean_path)
    print("  Saved: {0}".format(clean_path))

    debug_img = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", debug_img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    bbox_count = 0

    drafting_views = sheet_data.get("drafting_views") or []

    for block in drafting_views:
        if "error" in block:
            continue
        apply_viewport_calibration_if_needed(block)
        vname = (block.get("view_name") or "")[:28]

        # Viewport outline
        rect = bbox_to_pixel_rect(
            block.get("viewport_outline_sheet_mm"),
            image_h_px,
            offset_u,
            offset_v,
        )
        if rect:
            draw_rect_outline(
                draw, rect, COLOURS["viewport_outline"], width=3
            )
            draw.text(
                (rect[0] + 4, rect[1] + 4),
                vname,
                fill=COLOURS["viewport_outline"][:3],
            )
            bbox_count += 1
            block["viewport_outline_pixel_bbox"] = {
                "x1": round(rect[0], 1),
                "y1": round(rect[1], 1),
                "x2": round(rect[2], 1),
                "y2": round(rect[3], 1),
            }

        # Viewport title/label only (GetLabelOutline) — matches Revit label box
        label_rect = bbox_to_pixel_rect(
            block.get("viewport_label_outline_sheet_mm"),
            image_h_px,
            offset_u,
            offset_v,
        )
        if label_rect:
            draw_rect_outline(
                draw, label_rect, COLOURS["viewport_label"], width=1
            )
            bbox_count += 1

        layer_map = [
            ("text_notes", "text_notes"),
            ("dimensions", "dimensions"),
            ("tags", "tags"),
            ("detail_lines_and_curves", "detail_lines_and_curves"),
            ("filled_regions", "filled_regions"),
            ("detail_components", "detail_components"),
        ]

        for json_key, colour_key in layer_map:
            colour = COLOURS[colour_key]
            for item in block.get(json_key) or []:
                r = bbox_to_pixel_rect(
                    item.get("sheet_bbox"), image_h_px, offset_u, offset_v
                )
                if r:
                    draw_rect_outline(draw, r, colour, width=2)
                    bbox_count += 1

        # Pixel bboxes on copy of block lists (mutates sheet_data in place)
        for json_key, _ in layer_map:
            add_pixel_bbox_to_items(
                block.get(json_key) or [], image_h_px, offset_u, offset_v
            )

    debug_img = Image.alpha_composite(debug_img, overlay).convert("RGB")
    debug_path = os.path.join(output_dir, "{0}_debug.png".format(sheet_num))
    debug_img.save(debug_path)
    print("  Saved debug ({0} boxes): {1}".format(bbox_count, debug_path))

    sheet_data["image_file"] = "{0}.png".format(sheet_num)
    sheet_data["image_width_px"] = image_w_px
    sheet_data["image_height_px"] = image_h_px
    sheet_data["offset_u_mm"] = offset_u
    sheet_data["offset_v_mm"] = offset_v
    sheet_data["pdf_page_index"] = page_index
    sheet_data["pdf_page_number"] = page_index + 1

    aligned_path = os.path.join(output_dir, "{0}_aligned.json".format(sheet_num))
    with open(aligned_path, "w", encoding="utf-8") as f:
        json.dump(sheet_data, f, indent=2, ensure_ascii=False)
    print("  Saved aligned JSON: {0}".format(aligned_path))


def process():
    drafting_dir = resolve_drafting_json_dir(BASE_OUTPUT_ROOT, DRAFTING_JSON_DIR)
    print("Drafting JSON directory: {0}".format(drafting_dir))

    if not drafting_dir or not os.path.isdir(drafting_dir):
        print("No drafting_sheets folder found. Run drafting_view_extraction.py first.")
        return

    json_index = load_drafting_json_index(drafting_dir)
    print("Sheets found: {0}".format(list(json_index.keys())))

    project_parent = os.path.dirname(drafting_dir)
    output_dir = os.path.join(project_parent, DRAFTING_RASTER_SUBDIR)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    print("Output directory: {0}".format(output_dir))

    pdf = fitz.open(PDF_PATH)
    print("PDF pages: {0}".format(len(pdf)))

    matched = 0
    for sheet_num in sorted(json_index.keys()):
        if SHEET_FILTER is not None and sheet_num not in SHEET_FILTER:
            print("\nSkip {0} (not in SHEET_FILTER)".format(sheet_num))
            continue

        json_path = json_index[sheet_num]

        page_index = None
        if SHEET_TO_PDF_PAGE and sheet_num in SHEET_TO_PDF_PAGE:
            page_index = SHEET_TO_PDF_PAGE[sheet_num]
            print(
                "\n=== {0} === (fixed PDF page index {1} -> page {2})".format(
                    sheet_num, page_index, page_index + 1
                )
            )
        else:
            page_index = find_pdf_page_for_sheet(pdf, sheet_num)
            print("\n=== {0} === (search PDF text)".format(sheet_num))

        if page_index is None or page_index < 0 or page_index >= len(pdf):
            print("  ERROR: could not resolve PDF page for {0}".format(sheet_num))
            continue

        try:
            process_one_sheet(
                sheet_num, json_path, pdf, page_index, output_dir
            )
            matched += 1
        except Exception as ex:
            print("  ERROR: {0}".format(ex))
            raise

    pdf.close()
    print("\n=== Done: {0} sheet(s) rasterized ===".format(matched))


if __name__ == "__main__":
    process()
