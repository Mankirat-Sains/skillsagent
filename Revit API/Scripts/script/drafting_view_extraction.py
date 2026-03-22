# -*- coding: utf-8 -*-
# =============================================================================
# drafting_view_extraction.py
# pyRevit script — run inside Revit with a project open
#
# PURPOSE:
#   Extract bounding boxes for elements in DRAFTING VIEWS only. By default every
#   sheet is scanned (see TARGET_SHEET_NUMBERS). Prefers Revit's viewport
#   projection chain when available:
#     model XYZ → view projection space → sheet space
#   (View.GetModelToProjectionTransforms + Viewport.GetProjectionToSheetTransform)
#   instead of "normalized bbox + viewport GetBoxCenter()".
#
# OUTPUT:
#   <OUTPUT_DIR>/<project_name>/drafting_sheets/<sheet_number>.json
#   Each drafting view block includes viewport_identity: detail_number, sheet_number,
#   detail_reference (e.g. "2/S1.0"), optional view_description (Revit title block).
#   filled_regions and detail_components include parameters (instance + Type_*), same
#   pattern as sheet all_parameters — e.g. filled region type name, Area, IfcGUID.
#   Viewport outline uses GetBoxOutline() (excludes title) to match Revit;
#   API returns Outline with MinimumPoint/MaximumPoint (XYZ on sheet), not
#   BoundingBoxUV. Optional label outline + full bbox reference for comparison.
#
# CONFIG: TARGET_SHEET_NUMBERS, SKIP_SHEETS_WITHOUT_DRAFTING_VIEWS, OUTPUT_DIR
# =============================================================================

import os
import json
import io
import traceback
from datetime import datetime

from pyrevit import revit, DB, script

from Autodesk.Revit.DB import (
    FilteredElementCollector,
    BuiltInCategory,
    BuiltInParameter,
    Viewport,
    ElementId,
    XYZ,
    IndependentTag,
    Dimension,
    TextNote,
    ViewType,
    StorageType,
    CurveElement,
    FilledRegion,
    Line,
    Arc,
    Ellipse,
    HermiteSpline,
    NurbSpline,
)

OUTPUT_DIR = r"C:\Users\brian\skillsagent\Revit API\Output Files"
DRAFTING_SUBDIR = "drafting_sheets"
# None = every sheet in the model. Set to e.g. ["S1.0", "A2.1"] to limit.
TARGET_SHEET_NUMBERS = None
# If True, do not write JSON for sheets with no drafting viewports (cleaner).
SKIP_SHEETS_WITHOUT_DRAFTING_VIEWS = True

# Keys on each drafting view block that carry sheet_bbox (post-calibration).
DRAFTING_LAYER_KEYS = [
    "text_notes",
    "dimensions",
    "tags",
    "detail_lines_and_curves",
    "filled_regions",
    "detail_components",
]

# After Revit projection, align element bboxes to the trusted viewport outline
# (GetBoxOutline — same frame as the purple box).
#
# Default "centroid" = one translation (du, dv) so the union of element bboxes
# matches the outline center. No U/V scaling — preserves relative layout from Revit.
# Affine modes stretch union min/max to outline min/max; that is only valid when the
# union truly spans the same content as the outline. Often the union is tighter than
# the view (margins, unextracted geometry), which makes affine distort horizontally
# (e.g. shift left) or vertically (fanning). Use affine only when you know you need it.
#
# Modes:
#   "centroid" (default) — translation only; outline center ↔ union center.
#   "min" — translation only; outline min corner ↔ union min corner.
#   "affine_range_u_translate_v" — scale U only; V translation only (opt-in).
#   "affine_range" — scale U and V (opt-in; strongest correction, highest distortion risk).
VIEWPORT_CALIBRATION_MODE = "centroid"
VIEWPORT_CALIBRATION_EPS_MM = 0.5  # min span to trust affine (else fallback)

TAG_CATEGORIES = [
    BuiltInCategory.OST_Tags,
    BuiltInCategory.OST_MultiCategoryTags,
]

FEET_TO_MM = 304.8


def safe_get_param_value(param):
    if param is None or not param.HasValue:
        return None
    try:
        storage = param.StorageType
        if storage == StorageType.String:
            return param.AsString() or ""
        if storage == StorageType.Integer:
            return param.AsInteger()
        if storage == StorageType.Double:
            try:
                display_val = param.AsValueString()
                if display_val:
                    return display_val
            except Exception:
                pass
            return param.AsDouble()
        if storage == StorageType.ElementId:
            eid = param.AsElementId()
            if eid and eid != ElementId.InvalidElementId:
                return eid.IntegerValue
            return None
    except Exception:
        pass
    return None


def get_all_parameters(element):
    params = {}
    for param in element.Parameters:
        try:
            name = param.Definition.Name
            value = safe_get_param_value(param)
            if value is not None:
                params[name] = value
        except Exception:
            continue
    try:
        type_id = element.GetTypeId()
        if type_id and type_id != ElementId.InvalidElementId:
            elem_type = element.Document.GetElement(type_id)
            if elem_type:
                for param in elem_type.Parameters:
                    try:
                        name = "Type_" + param.Definition.Name
                        value = safe_get_param_value(param)
                        if value is not None and name not in params:
                            params[name] = value
                    except Exception:
                        continue
    except Exception:
        pass
    return params


def get_element_category_name(element):
    try:
        if element.Category:
            return element.Category.Name
    except Exception:
        pass
    return "Unknown"


def viewport_outline_to_sheet_mm_dict(obj):
    """
    Convert Viewport.GetBoxOutline() / GetLabelOutline() result to sheet mm dict.

    Revit API returns Autodesk.Revit.DB.Outline (not BoundingBoxUV): use
    MinimumPoint / MaximumPoint as XYZ; sheet U/V match X/Y in feet.
    Fallback: BoundingBoxUV with Min/Max as UV if ever returned.
    """
    if obj is None:
        return None
    fe = FEET_TO_MM
    try:
        if hasattr(obj, "IsEmpty") and obj.IsEmpty:
            return None
    except Exception:
        pass
    try:
        mn = obj.MinimumPoint
        mx = obj.MaximumPoint
        return {
            "min_u_mm": round(mn.X * fe, 3),
            "min_v_mm": round(mn.Y * fe, 3),
            "max_u_mm": round(mx.X * fe, 3),
            "max_v_mm": round(mx.Y * fe, 3),
        }
    except Exception:
        pass
    try:
        return {
            "min_u_mm": round(obj.Min.U * fe, 3),
            "min_v_mm": round(obj.Min.V * fe, 3),
            "max_u_mm": round(obj.Max.U * fe, 3),
            "max_v_mm": round(obj.Max.V * fe, 3),
        }
    except Exception:
        pass
    return None


def bbox_uv_dict_is_valid(d, min_span_mm=0.01):
    """Reject degenerate / empty outlines."""
    if d is None:
        return False
    try:
        return (
            (d["max_u_mm"] - d["min_u_mm"]) > min_span_mm
            and (d["max_v_mm"] - d["min_v_mm"]) > min_span_mm
        )
    except Exception:
        return False


def bbox_dict_from_uv_points(us, vs):
    if not us or not vs:
        return None
    return {
        "min_u_mm": round(min(us), 3),
        "min_v_mm": round(min(vs), 3),
        "max_u_mm": round(max(us), 3),
        "max_v_mm": round(max(vs), 3),
    }


def bbox_xyz_on_sheet_to_mm(bbox):
    """Viewport.get_BoundingBox(sheet) uses X/Y on sheet (feet)."""
    if bbox is None:
        return None
    try:
        return {
            "min_u_mm": round(bbox.Min.U * FEET_TO_MM, 3),
            "min_v_mm": round(bbox.Min.V * FEET_TO_MM, 3),
            "max_u_mm": round(bbox.Max.U * FEET_TO_MM, 3),
            "max_v_mm": round(bbox.Max.V * FEET_TO_MM, 3),
        }
    except Exception:
        try:
            return {
                "min_u_mm": round(bbox.Min.X * FEET_TO_MM, 3),
                "min_v_mm": round(bbox.Min.Y * FEET_TO_MM, 3),
                "max_u_mm": round(bbox.Max.X * FEET_TO_MM, 3),
                "max_v_mm": round(bbox.Max.Y * FEET_TO_MM, 3),
            }
        except Exception:
            return None


def get_viewport_outline_bundle(viewport, sheet):
    """
    Primary outline for calibration / PDF overlay must match Revit's viewport
    view box: Viewport.GetBoxOutline() — excludes the viewport title/label.

    Do NOT use get_BoundingBox(sheet) for that primary box — it often includes
    the label and will not match the blue selection in Revit.

    Returns dict with view_outline_sheet_mm, label_outline_sheet_mm (optional),
    reference full bbox (optional), and metadata.
    """
    out = {
        "view_outline_sheet_mm": None,
        "label_outline_sheet_mm": None,
        "reference_full_bbox_sheet_mm": None,
        "meta": {
            "view_outline_source": None,
            "view_outline_error": None,
            "label_outline_error": None,
        },
    }

    try:
        bo = viewport.GetBoxOutline()
        if bo is not None:
            d = viewport_outline_to_sheet_mm_dict(bo)
            if bbox_uv_dict_is_valid(d):
                out["view_outline_sheet_mm"] = d
                out["meta"]["view_outline_source"] = "GetBoxOutline"
            else:
                out["meta"]["view_outline_error"] = "GetBoxOutline returned degenerate box"
    except Exception as ex:
        out["meta"]["view_outline_error"] = str(ex)

    try:
        if hasattr(viewport, "GetLabelOutline"):
            lo = viewport.GetLabelOutline()
            if lo is not None:
                ld = viewport_outline_to_sheet_mm_dict(lo)
                if bbox_uv_dict_is_valid(ld):
                    out["label_outline_sheet_mm"] = ld
                    out["meta"]["label_outline_source"] = "GetLabelOutline"
    except Exception as ex:
        out["meta"]["label_outline_error"] = str(ex)

    try:
        bb = viewport.get_BoundingBox(sheet)
        out["reference_full_bbox_sheet_mm"] = bbox_xyz_on_sheet_to_mm(bb)
        out["meta"]["reference_bbox_note"] = (
            "Viewport element bounding box on sheet (often includes label); "
            "not used for calibration — for comparison only"
        )
    except Exception:
        pass

    return out


def get_sheet_metadata(sheet, doc):
    meta = {
        "sheet_id": sheet.Id.IntegerValue,
        "sheet_number": sheet.SheetNumber or "",
        "sheet_name": sheet.Name or "",
        "width_mm": None,
        "height_mm": None,
        "title_block_name": "",
        "origin_u_mm": None,
        "origin_v_mm": None,
        "all_parameters": get_all_parameters(sheet),
    }
    try:
        collector = (
            FilteredElementCollector(doc, sheet.Id)
            .OfCategory(BuiltInCategory.OST_TitleBlocks)
            .WhereElementIsNotElementType()
        )
        for tb in collector:
            try:
                bbox = tb.get_BoundingBox(sheet)
                if bbox:
                    meta["width_mm"] = round((bbox.Max.X - bbox.Min.X) * FEET_TO_MM, 1)
                    meta["height_mm"] = round((bbox.Max.Y - bbox.Min.Y) * FEET_TO_MM, 1)
                    meta["origin_u_mm"] = round(bbox.Min.X * FEET_TO_MM, 3)
                    meta["origin_v_mm"] = round(bbox.Min.Y * FEET_TO_MM, 3)
                type_id = tb.GetTypeId()
                if type_id and type_id != ElementId.InvalidElementId:
                    tb_type = doc.GetElement(type_id)
                    if tb_type:
                        meta["title_block_name"] = tb_type.Name or ""
            except Exception:
                pass
            break
    except Exception:
        pass
    return meta


def get_viewport_center_sheet_mm(viewport):
    if viewport is None:
        return None
    try:
        c = viewport.GetBoxCenter()
        try:
            u, v = c.U, c.V
        except AttributeError:
            u, v = c.X, c.Y
        return {"u_mm": round(u * FEET_TO_MM, 3), "v_mm": round(v * FEET_TO_MM, 3)}
    except Exception:
        return None


def get_annotation_crop_center_world(view):
    try:
        if hasattr(view, "GetAnnotationCropBox"):
            annot = view.GetAnnotationCropBox()
            if annot is not None:
                cx = (annot.Min.X + annot.Max.X) / 2.0
                cy = (annot.Min.Y + annot.Max.Y) / 2.0
                cz = (annot.Min.Z + annot.Max.Z) / 2.0
                return annot.Transform.OfPoint(XYZ(cx, cy, cz))
    except Exception:
        pass
    try:
        crop = view.CropBox
        if crop is None:
            return None
        cx = (crop.Min.X + crop.Max.X) / 2.0
        cy = (crop.Min.Y + crop.Max.Y) / 2.0
        cz = (crop.Min.Z + crop.Max.Z) / 2.0
        return crop.Transform.OfPoint(XYZ(cx, cy, cz))
    except Exception:
        return None


def get_element_normalized_bbox(element, view):
    if view is None:
        return None
    try:
        bbox_xyz = element.get_BoundingBox(view)
        if bbox_xyz is None:
            return None
    except Exception:
        return None
    try:
        right = view.RightDirection
        up = view.UpDirection
        scale = view.Scale
        anchor = get_annotation_crop_center_world(view)
        if anchor is None:
            return None

        def to_local_uv_mm(pt):
            dx = pt.X - anchor.X
            dy = pt.Y - anchor.Y
            dz = pt.Z - anchor.Z
            du_ft = (dx * right.X + dy * right.Y + dz * right.Z) / scale
            dv_ft = (dx * up.X + dy * up.Y + dz * up.Z) / scale
            return du_ft * FEET_TO_MM, dv_ft * FEET_TO_MM

        corners = []
        for cx in (bbox_xyz.Min.X, bbox_xyz.Max.X):
            for cy in (bbox_xyz.Min.Y, bbox_xyz.Max.Y):
                for cz in (bbox_xyz.Min.Z, bbox_xyz.Max.Z):
                    corners.append(to_local_uv_mm(XYZ(cx, cy, cz)))
        us = [c[0] for c in corners]
        vs = [c[1] for c in corners]
        return {
            "min_u_mm": round(min(us), 3),
            "min_v_mm": round(min(vs), 3),
            "max_u_mm": round(max(us), 3),
            "max_v_mm": round(max(vs), 3),
        }
    except Exception:
        return None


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
    """Map x from [in_min,in_max] to [out_min,out_max]; degenerate in -> out mid."""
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


def calibrate_drafting_view_block(block):
    """
    Viewport outline comes from Revit's sheet bbox (matches PDF under
    title-block origin). Element sheet positions from projection can sit in a
    shifted frame. Align the union of element bboxes to that outline.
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

    meta = {"applied": True, "mode": mode}

    if use_affine_uv:
        scale_u = ou / su
        scale_v = ov / sv
        meta.update({
            "method_detail": "affine_range_uv",
            "scale_u": round(scale_u, 6),
            "scale_v": round(scale_v, 6),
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
        scale_u = ou / su
        meta.update({
            "method_detail": "affine_range_u_translate_v_centroid",
            "scale_u": round(scale_u, 6),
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

    # Fallback: pure translation (centroid or min) if affine not requested or degenerate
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


def get_annotation_crop_center_sheet_mm(view, viewport):
    """
    Sheet mm of the annotation/crop centre — the same anchor used by
    get_element_normalized_bbox. Adding normalized offsets to this point
    matches unrotated viewports; wrong for rotated viewports (use full chain).
    """
    anchor = get_annotation_crop_center_world(view)
    if anchor is None:
        return None
    if not hasattr(viewport, "HasViewportTransforms") or not viewport.HasViewportTransforms():
        return None
    if not hasattr(viewport, "GetProjectionToSheetTransform"):
        return None
    try:
        t_p2s = viewport.GetProjectionToSheetTransform()
    except Exception:
        return None
    t_m2p = get_first_model_to_projection_transform(view)
    if t_m2p is not None:
        p_proj = t_m2p.OfPoint(anchor)
    else:
        p_proj = manual_model_to_projection_point(view, anchor)
        if p_proj is None:
            return None
    try:
        p_sheet = t_p2s.OfPoint(p_proj)
        u_mm, v_mm = xyz_sheet_point_to_uv_mm(p_sheet)
        if u_mm is None:
            return None
        return {"u_mm": u_mm, "v_mm": v_mm}
    except Exception:
        return None


def get_sheet_bbox_legacy(element, view, sheet, viewport):
    """
    Normalized bbox is relative to annotation crop centre in paper mm.
    Prefer adding the crop centre's sheet position (not viewport box centre).
    """
    nb = get_element_normalized_bbox(element, view)
    if nb is None:
        return None
    cc = get_annotation_crop_center_sheet_mm(view, viewport)
    if cc is not None:
        return offset_bbox_mm(nb, cc["u_mm"], cc["v_mm"])
    vc = get_viewport_center_sheet_mm(viewport)
    if vc is None:
        return None
    return offset_bbox_mm(nb, vc["u_mm"], vc["v_mm"])


def _ilist_len(lst):
    try:
        return lst.Count
    except Exception:
        try:
            return len(lst)
        except Exception:
            return 0


def _ilist_get(lst, i):
    try:
        return lst[i]
    except Exception:
        return None


def get_first_model_to_projection_transform(view):
    if not hasattr(view, "GetModelToProjectionTransforms"):
        return None
    try:
        twb_list = view.GetModelToProjectionTransforms()
        n = _ilist_len(twb_list)
        if n == 0:
            return None
        twb = _ilist_get(twb_list, 0)
        if twb is None:
            return None
        return twb.GetTransform()
    except Exception:
        return None


def manual_model_to_projection_point(view, pt):
    """
    Fallback when GetModelToProjectionTransforms() returns nothing (common on
    DraftingView). Orthographic projection to view paper space (feet), using
    view origin + right/up + scale — same construction as normalized bbox.
    """
    try:
        origin = view.Origin
        right = view.RightDirection
        up = view.UpDirection
        vdir = view.ViewDirection
        scale = float(view.Scale)
        if scale <= 0:
            return None
        dx = pt.X - origin.X
        dy = pt.Y - origin.Y
        dz = pt.Z - origin.Z
        x_p = (dx * right.X + dy * right.Y + dz * right.Z) / scale
        y_p = (dx * up.X + dy * up.Y + dz * up.Z) / scale
        z_p = dx * vdir.X + dy * vdir.Y + dz * vdir.Z
        return XYZ(x_p, y_p, z_p)
    except Exception:
        return None


def xyz_sheet_point_to_uv_mm(sheet_xyz):
    try:
        return sheet_xyz.X * FEET_TO_MM, sheet_xyz.Y * FEET_TO_MM
    except Exception:
        return None, None


def xyz_model_to_dict(pt):
    """Model XYZ in feet (Revit internal units)."""
    try:
        return {
            "x_ft": round(pt.X, 8),
            "y_ft": round(pt.Y, 8),
            "z_ft": round(pt.Z, 8),
        }
    except Exception:
        return None


def project_model_point_to_sheet_mm(pt, view, viewport):
    """
    Single model-space point -> sheet u_mm, v_mm dict, or None.
    Same projection chain as get_sheet_bbox_projection_chain.
    """
    if not hasattr(viewport, "HasViewportTransforms") or not viewport.HasViewportTransforms():
        return None
    if not hasattr(viewport, "GetProjectionToSheetTransform"):
        return None
    try:
        t_p2s = viewport.GetProjectionToSheetTransform()
    except Exception:
        return None
    t_m2p = get_first_model_to_projection_transform(view)

    def to_proj(p):
        if t_m2p is not None:
            return t_m2p.OfPoint(p)
        return manual_model_to_projection_point(view, p)

    try:
        p_proj = to_proj(pt)
        if p_proj is None:
            return None
        p_sheet = t_p2s.OfPoint(p_proj)
        u_mm, v_mm = xyz_sheet_point_to_uv_mm(p_sheet)
        if u_mm is None:
            return None
        return {"u_mm": round(u_mm, 4), "v_mm": round(v_mm, 4)}
    except Exception:
        return None


def get_line_style_info(doc, ce):
    """LineStyle GraphicsStyle id + name when available."""
    out = {"line_style_id": None, "line_style_name": None}
    try:
        if hasattr(ce, "LineStyle") and ce.LineStyle and ce.LineStyle.IntegerValue >= 0:
            ls_id = ce.LineStyle
            out["line_style_id"] = ls_id.IntegerValue
            gs = doc.GetElement(ls_id)
            if gs is not None and hasattr(gs, "Name"):
                out["line_style_name"] = gs.Name or ""
    except Exception:
        pass
    return out


def _curve_type_name(geom):
    try:
        return geom.__class__.__name__
    except Exception:
        return "unknown"


def build_curve_geometry_detail(ce, doc, view, viewport):
    """
    Rich metadata for CurveElement: kind, length, line style, model + sheet points.
    Sheet points are pre-viewport-calibration (same frame as sheet_bbox before calibrate).
    """
    out = {
        "curve_type_name": "unknown",
        "length_mm": None,
        "length_ft": None,
        "is_detail_curve": None,
        "sketch_plane_id": None,
        "line_style_id": None,
        "line_style_name": None,
        "points_sheet_mm": [],
        "model_geometry": {},
    }
    ls = get_line_style_info(doc, ce)
    out["line_style_id"] = ls["line_style_id"]
    out["line_style_name"] = ls["line_style_name"]

    try:
        if hasattr(ce, "IsDetailCurve"):
            out["is_detail_curve"] = bool(ce.IsDetailCurve)
    except Exception:
        pass
    try:
        if hasattr(ce, "SketchPlane") and ce.SketchPlane is not None:
            out["sketch_plane_id"] = ce.SketchPlane.Id.IntegerValue
    except Exception:
        pass

    try:
        geom = ce.GeometryCurve
    except Exception:
        geom = None
    if geom is None:
        return out

    out["curve_type_name"] = _curve_type_name(geom)
    try:
        lf = geom.Length
        out["length_ft"] = round(lf, 8)
        out["length_mm"] = round(lf * FEET_TO_MM, 4)
    except Exception:
        pass

    def add_point(role, pt):
        if pt is None:
            return
        sm = project_model_point_to_sheet_mm(pt, view, viewport)
        entry = {"role": role, "model_ft": xyz_model_to_dict(pt)}
        if sm is not None:
            entry["u_mm"] = sm["u_mm"]
            entry["v_mm"] = sm["v_mm"]
        out["points_sheet_mm"].append(entry)

    try:
        if isinstance(geom, Line):
            out["model_geometry"]["kind"] = "line"
            p0 = geom.GetEndPoint(0)
            p1 = geom.GetEndPoint(1)
            add_point("start", p0)
            add_point("end", p1)
        elif isinstance(geom, Arc):
            out["model_geometry"]["kind"] = "arc"
            c = geom.Center
            out["model_geometry"]["center_ft"] = xyz_model_to_dict(c)
            try:
                out["model_geometry"]["radius_ft"] = round(geom.Radius, 8)
                out["model_geometry"]["radius_mm"] = round(geom.Radius * FEET_TO_MM, 4)
            except Exception:
                pass
            add_point("start", geom.GetEndPoint(0))
            try:
                add_point("mid", geom.Evaluate(0.5, True))
            except Exception:
                pass
            add_point("end", geom.GetEndPoint(1))
        elif isinstance(geom, Ellipse):
            out["model_geometry"]["kind"] = "ellipse"
            try:
                c = geom.Center
                out["model_geometry"]["center_ft"] = xyz_model_to_dict(c)
                out["model_geometry"]["radius_x_ft"] = round(geom.RadiusX, 8)
                out["model_geometry"]["radius_y_ft"] = round(geom.RadiusY, 8)
            except Exception:
                pass
            add_point("start", geom.GetEndPoint(0))
            add_point("end", geom.GetEndPoint(1))
        elif isinstance(geom, (NurbSpline, HermiteSpline)):
            out["model_geometry"]["kind"] = (
                "nurb_spline" if isinstance(geom, NurbSpline) else "hermite_spline"
            )
            try:
                if isinstance(geom, NurbSpline):
                    out["model_geometry"]["degree"] = int(geom.Degree)
                    cpts = geom.CtrlPoints
                    n = _ilist_len(cpts)
                    out["model_geometry"]["control_points_count"] = n
            except Exception:
                pass
            add_point("start", geom.GetEndPoint(0))
            add_point("end", geom.GetEndPoint(1))
        else:
            out["model_geometry"]["kind"] = "other"
            try:
                add_point("start", geom.GetEndPoint(0))
                add_point("end", geom.GetEndPoint(1))
            except Exception:
                pass
    except Exception:
        pass

    return out


def calibrate_curve_geometry_points(block, union, outline, eps, meta):
    """
    Apply same viewport calibration to curve_geometry points_sheet_mm u/v
    as sheet_bbox (so overlays stay consistent).
    """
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


def get_sheet_bbox_projection_chain(element, view, viewport):
    """
    model XYZ -> view projection -> sheet. Uses official M2P when available;
    otherwise manual_model_to_projection_point (needed for many DraftingViews).
    """
    try:
        bbox_xyz = element.get_BoundingBox(view)
        if bbox_xyz is None:
            return None, None
    except Exception:
        return None, None

    if not hasattr(viewport, "HasViewportTransforms") or not viewport.HasViewportTransforms():
        return None, None
    if not hasattr(viewport, "GetProjectionToSheetTransform"):
        return None, None

    t_m2p = get_first_model_to_projection_transform(view)

    try:
        t_p2s = viewport.GetProjectionToSheetTransform()
    except Exception:
        return None, None

    def to_proj(p):
        if t_m2p is not None:
            return t_m2p.OfPoint(p)
        return manual_model_to_projection_point(view, p)

    us, vs = [], []
    for cx in (bbox_xyz.Min.X, bbox_xyz.Max.X):
        for cy in (bbox_xyz.Min.Y, bbox_xyz.Max.Y):
            for cz in (bbox_xyz.Min.Z, bbox_xyz.Max.Z):
                try:
                    p = XYZ(cx, cy, cz)
                    p_proj = to_proj(p)
                    if p_proj is None:
                        continue
                    p_sheet = t_p2s.OfPoint(p_proj)
                    u_mm, v_mm = xyz_sheet_point_to_uv_mm(p_sheet)
                    if u_mm is not None:
                        us.append(u_mm)
                        vs.append(v_mm)
                except Exception:
                    continue

    if not us:
        return None, None
    return bbox_dict_from_uv_points(us, vs), (
        "projection_chain" if t_m2p is not None else "projection_manual"
    )


def resolve_sheet_bbox(element, view, sheet, viewport):
    proj, tag = get_sheet_bbox_projection_chain(element, view, viewport)
    if proj is not None and tag is not None:
        return proj, tag

    leg = get_sheet_bbox_legacy(element, view, sheet, viewport)
    if leg is not None:
        cc = get_annotation_crop_center_sheet_mm(view, viewport)
        if cc is not None:
            return leg, "legacy_crop_center"
        return leg, "legacy_viewport_center"
    return None, "none"


def extract_text_notes(view, sheet, doc, viewport, transform_method_holder):
    out = []
    try:
        col = (
            FilteredElementCollector(doc, view.Id)
            .OfClass(TextNote)
            .WhereElementIsNotElementType()
        )
        for tn in col:
            try:
                bbox, method = resolve_sheet_bbox(tn, view, sheet, viewport)
                transform_method_holder[method] = True
                out.append({
                    "text_note_id": tn.Id.IntegerValue,
                    "text": tn.Text or "",
                    "sheet_bbox": bbox,
                    "transform_detail": method,
                })
            except Exception:
                continue
    except Exception:
        pass
    return out


def extract_dimensions(view, sheet, doc, viewport, transform_method_holder):
    out = []
    try:
        col = (
            FilteredElementCollector(doc, view.Id)
            .OfClass(Dimension)
            .WhereElementIsNotElementType()
        )
        for dim in col:
            try:
                bbox, method = resolve_sheet_bbox(dim, view, sheet, viewport)
                transform_method_holder[method] = True
                vs = ""
                try:
                    vs = dim.ValueString or ""
                except Exception:
                    pass
                out.append({
                    "dim_id": dim.Id.IntegerValue,
                    "value_string": vs,
                    "sheet_bbox": bbox,
                    "transform_detail": method,
                })
            except Exception:
                continue
    except Exception:
        pass
    return out


def extract_tags(view, sheet, doc, viewport, transform_method_holder):
    out = []
    for cat in TAG_CATEGORIES:
        try:
            col = (
                FilteredElementCollector(doc, view.Id)
                .OfCategory(cat)
                .WhereElementIsNotElementType()
            )
            for tag in col:
                try:
                    if not isinstance(tag, IndependentTag):
                        continue
                    bbox, method = resolve_sheet_bbox(tag, view, sheet, viewport)
                    transform_method_holder[method] = True
                    tt = ""
                    try:
                        tt = tag.TagText or ""
                    except Exception:
                        pass
                    out.append({
                        "tag_id": tag.Id.IntegerValue,
                        "tag_text": tt,
                        "tag_category": get_element_category_name(tag),
                        "sheet_bbox": bbox,
                        "transform_detail": method,
                    })
                except Exception:
                    continue
        except Exception:
            continue
    return out


def extract_curves(view, sheet, doc, viewport, transform_method_holder):
    out = []
    try:
        col = (
            FilteredElementCollector(doc, view.Id)
            .OfClass(CurveElement)
            .WhereElementIsNotElementType()
        )
        for ce in col:
            try:
                bbox, method = resolve_sheet_bbox(ce, view, sheet, viewport)
                transform_method_holder[method] = True
                cg = build_curve_geometry_detail(ce, doc, view, viewport)
                row = {
                    "curve_id": ce.Id.IntegerValue,
                    "category": get_element_category_name(ce),
                    "sheet_bbox": bbox,
                    "transform_detail": method,
                    "curve_geometry": cg,
                }
                try:
                    if ce.Category and ce.Category.Id:
                        row["category_id"] = ce.Category.Id.IntegerValue
                except Exception:
                    pass
                out.append(row)
            except Exception:
                continue
    except Exception:
        pass
    return out


def extract_filled_regions(view, sheet, doc, viewport, transform_method_holder):
    out = []
    try:
        col = (
            FilteredElementCollector(doc, view.Id)
            .OfClass(FilledRegion)
            .WhereElementIsNotElementType()
        )
        for fr in col:
            try:
                bbox, method = resolve_sheet_bbox(fr, view, sheet, viewport)
                transform_method_holder[method] = True
                try:
                    params = get_all_parameters(fr)
                except Exception:
                    params = {}
                out.append({
                    "filled_region_id": fr.Id.IntegerValue,
                    "category": get_element_category_name(fr),
                    "parameters": params,
                    "sheet_bbox": bbox,
                    "transform_detail": method,
                })
            except Exception:
                continue
    except Exception:
        pass
    return out


def extract_detail_components(view, sheet, doc, viewport, transform_method_holder):
    out = []
    try:
        col = (
            FilteredElementCollector(doc, view.Id)
            .OfCategory(BuiltInCategory.OST_DetailComponents)
            .WhereElementIsNotElementType()
        )
        for elem in col:
            try:
                bbox, method = resolve_sheet_bbox(elem, view, sheet, viewport)
                transform_method_holder[method] = True
                try:
                    params = get_all_parameters(elem)
                except Exception:
                    params = {}
                out.append({
                    "element_id": elem.Id.IntegerValue,
                    "category": get_element_category_name(elem),
                    "parameters": params,
                    "sheet_bbox": bbox,
                    "transform_detail": method,
                })
            except Exception:
                continue
    except Exception:
        pass
    return out


def get_viewport_identity(vp, sheet):
    """
    Sheet title-block style identity: Detail Number (viewport) + Sheet Number,
    e.g. detail_reference \"2/S1.0\" matches Revit Graphics > Detail Number + sheet.
    """
    out = {
        "sheet_number": (sheet.SheetNumber or "").strip(),
        "detail_number": None,
        "detail_reference": None,
        "view_description": None,
    }
    try:
        p = vp.get_Parameter(BuiltInParameter.VIEWPORT_DETAIL_NUMBER)
        if p and p.HasValue:
            s = (p.AsString() or "").strip()
            if s:
                out["detail_number"] = s
    except Exception:
        pass
    try:
        p = vp.get_Parameter(BuiltInParameter.VIEW_DESCRIPTION)
        if p and p.HasValue:
            s = (p.AsString() or "").strip()
            if s:
                out["view_description"] = s
    except Exception:
        pass
    dn = out["detail_number"]
    sn = out["sheet_number"]
    if dn and sn:
        out["detail_reference"] = "{0}/{1}".format(dn, sn)
    elif dn:
        out["detail_reference"] = dn
    elif sn:
        out["detail_reference"] = sn
    return out


def process_drafting_viewports_on_sheet(sheet, doc):
    blocks = []
    for vp_id in sheet.GetAllViewports():
        try:
            vp = doc.GetElement(vp_id)
            if not vp:
                continue
            view = doc.GetElement(vp.ViewId)
            if not view:
                continue
            if view.ViewType != ViewType.DraftingView:
                continue

            transform_flags = {}

            vp_outline_bundle = get_viewport_outline_bundle(vp, sheet)
            outline = vp_outline_bundle["view_outline_sheet_mm"]

            text_notes = extract_text_notes(view, sheet, doc, vp, transform_flags)
            dimensions = extract_dimensions(view, sheet, doc, vp, transform_flags)
            tags = extract_tags(view, sheet, doc, vp, transform_flags)
            curves = extract_curves(view, sheet, doc, vp, transform_flags)
            filled = extract_filled_regions(view, sheet, doc, vp, transform_flags)
            details = extract_detail_components(view, sheet, doc, vp, transform_flags)

            method_summary = sorted([k for k in transform_flags if transform_flags[k]])

            block = {
                "viewport_id": vp.Id.IntegerValue,
                "view_id": view.Id.IntegerValue,
                "view_name": view.Name or "",
                "view_scale": view.Scale,
                "viewport_identity": get_viewport_identity(vp, sheet),
                "viewport_outline_sheet_mm": outline,
                "viewport_label_outline_sheet_mm": vp_outline_bundle.get(
                    "label_outline_sheet_mm"
                ),
                "viewport_reference_full_bbox_sheet_mm": vp_outline_bundle.get(
                    "reference_full_bbox_sheet_mm"
                ),
                "viewport_outline_meta": vp_outline_bundle.get("meta"),
                "transform_methods_used": method_summary,
                "text_notes": text_notes,
                "dimensions": dimensions,
                "tags": tags,
                "detail_lines_and_curves": curves,
                "filled_regions": filled,
                "detail_components": details,
            }
            calibrate_drafting_view_block(block)
            blocks.append(block)
        except Exception as ex:
            blocks.append({
                "viewport_id": vp_id.IntegerValue,
                "error": str(ex),
                "trace": traceback.format_exc(),
            })
    return blocks


def get_project_info(doc):
    info = doc.ProjectInformation
    return {
        "project_name": info.Name or "",
        "project_number": info.Number or "",
        "revit_version": doc.Application.VersionName or "",
        "extracted_at": datetime.now().isoformat(),
    }


def main():
    doc = revit.doc
    out = script.get_output()
    out.close_others()
    out.print_md("# Drafting view extraction")

    project_info = get_project_info(doc)
    project_name = project_info.get("project_name") or "unnamed_project"
    project_number = project_info.get("project_number") or ""
    if project_number:
        project_name = "{0}_{1}".format(project_number, project_name)

    safe_project = "".join(
        c for c in project_name if c.isalnum() or c in (" ", "_", "-")
    ).strip()
    project_dir = os.path.join(OUTPUT_DIR, safe_project, DRAFTING_SUBDIR)
    if not os.path.exists(project_dir):
        os.makedirs(project_dir)

    with open(os.path.join(os.path.dirname(project_dir), "_drafting_project_info.json"), "w") as f:
        json.dump(project_info, f, indent=2)

    out.print_md("**Project:** {0}".format(project_name))
    out.print_md("**Output:** `{0}`".format(project_dir))
    if TARGET_SHEET_NUMBERS is None:
        out.print_md("**Sheets:** all (set TARGET_SHEET_NUMBERS to limit)")
    else:
        out.print_md("**Sheets:** {0}".format(", ".join(TARGET_SHEET_NUMBERS)))

    sheets = (
        FilteredElementCollector(doc)
        .OfCategory(BuiltInCategory.OST_Sheets)
        .WhereElementIsNotElementType()
        .ToElements()
    )

    target_set = None
    if TARGET_SHEET_NUMBERS is not None:
        target_set = frozenset(s.strip() for s in TARGET_SHEET_NUMBERS)

    processed = 0
    skipped_no_drafting = 0
    for sheet in sheets:
        sn = (sheet.SheetNumber or "").strip()
        if not sn:
            continue
        if target_set is not None and sn not in target_set:
            continue

        drafting_views = process_drafting_viewports_on_sheet(sheet, doc)
        if SKIP_SHEETS_WITHOUT_DRAFTING_VIEWS and not drafting_views:
            skipped_no_drafting += 1
            continue

        sheet_num_safe = sn.replace("/", "-")
        payload = {
            "schema_version": "drafting_1.7",
            "target": "drafting_views_only",
            "sheet_metadata": get_sheet_metadata(sheet, doc),
            "drafting_views": drafting_views,
        }

        path = os.path.join(project_dir, "{0}.json".format(sheet_num_safe))
        with io.open(path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

        out.print_md("- Wrote **{0}** → `{1}`".format(sheet_num_safe, path))
        processed += 1

    if processed == 0:
        out.print_md(
            "**No JSON written.** Adjust TARGET_SHEET_NUMBERS or ensure some "
            "sheet has drafting viewports (or set SKIP_SHEETS_WITHOUT_DRAFTING_VIEWS = False)."
        )
    else:
        msg = "**Done.** {0} sheet(s) written.".format(processed)
        if skipped_no_drafting:
            msg += " Skipped {0} sheet(s) with no drafting viewports.".format(
                skipped_no_drafting
            )
        out.print_md(msg)


if __name__ == "__main__":
    main()