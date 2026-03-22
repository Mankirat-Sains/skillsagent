# -*- coding: utf-8 -*-
# =============================================================================
# revit_sheet_extractor.py
# pyRevit script - run inside Revit with a project open
#
# PURPOSE:
#   Extracts complete ground truth labels for AI dataset creation.
#   For every sheet in the project, outputs a JSON file containing:
#     - Sheet metadata
#     - All visible elements + full parameters
#     - All tags + tagged element references + sheet bounding boxes
#     - All dimensions + referenced element IDs
#     - All text notes + positions
#     - Viewport layout on sheet
#
# OUTPUT:
#   One JSON file per sheet -> <output_dir>/<project_name>/<sheet_number>.json
#
# SETUP:
#   1. Install pyRevit (https://github.com/eirannejad/pyRevit)
#   2. Place this file in a pyRevit extension or run from pyRevit console
#   3. Set OUTPUT_DIR below to your target folder
#   4. Open a Revit project and run the script
#
# REQUIREMENTS:
#   - Revit 2020+
#   - pyRevit 4.8+
#   - Python 3 (pyRevit CPython engine)
#
# CHANGE LOG:
#   v1.2 - Added viewport-local normalization:
#          - Each view-based element now stores a normalized bbox in
#            viewport-local paper space (mm), centered at the annotation crop center.
#          - Absolute sheet bbox is reconstructed as:
#                normalized_view_bbox + viewport_center_on_sheet
#          - Viewports now store normalization metadata for downstream PDF alignment.
# =============================================================================

import os
import json
import traceback
import io
from datetime import datetime

# --- pyRevit / Revit API imports -------------------------------------------
from pyrevit import revit, DB, script

# Revit API namespaces
from Autodesk.Revit.DB import (
    FilteredElementCollector,
    BuiltInCategory,
    BuiltInParameter,
    ViewSheet,
    Viewport,
    FamilyInstance,
    Wall,
    Floor,
    Ceiling,
    ElementId,
    XYZ,
    UV,
    Transform,
    BoundingBoxUV,
    IndependentTag,
    Dimension,
    TextNote,
    ScheduleSheetInstance,
    TableData,
    SectionType,
    ViewType,
    StorageType,
    UnitUtils,
    ForgeTypeId,
)

# ---------------------------------------------------------------------------
# CONFIGURATION - edit this before running
# ---------------------------------------------------------------------------

OUTPUT_DIR = r"C:\Users\brian\skillsagent\Revit API\Output Files"
DPI = 300
INCLUDE_GEOMETRY = False

# Categories to extract elements from - extend this list as needed
TARGET_CATEGORIES = [
    BuiltInCategory.OST_Walls,
    BuiltInCategory.OST_Doors,
    BuiltInCategory.OST_Windows,
    BuiltInCategory.OST_Floors,
    BuiltInCategory.OST_Ceilings,
    BuiltInCategory.OST_Roofs,
    BuiltInCategory.OST_Stairs,
    BuiltInCategory.OST_Railings,
    BuiltInCategory.OST_Columns,
    BuiltInCategory.OST_StructuralColumns,
    BuiltInCategory.OST_StructuralFraming,
    BuiltInCategory.OST_Rooms,
    BuiltInCategory.OST_Areas,
    BuiltInCategory.OST_Furniture,
    BuiltInCategory.OST_FurnitureSystems,
    BuiltInCategory.OST_Casework,
    BuiltInCategory.OST_GenericModel,
    BuiltInCategory.OST_MechanicalEquipment,
    BuiltInCategory.OST_ElectricalEquipment,
    BuiltInCategory.OST_ElectricalFixtures,
    BuiltInCategory.OST_LightingFixtures,
    BuiltInCategory.OST_PlumbingFixtures,
    BuiltInCategory.OST_PipeCurves,
    BuiltInCategory.OST_DuctCurves,
    BuiltInCategory.OST_CableTray,
    BuiltInCategory.OST_DetailComponents,
    BuiltInCategory.OST_FilledRegion,
]

# Tag categories to extract
TAG_CATEGORIES = [
    BuiltInCategory.OST_Tags,
    BuiltInCategory.OST_RoomTags,
    BuiltInCategory.OST_AreaTags,
    BuiltInCategory.OST_DoorTags,
    BuiltInCategory.OST_WindowTags,
    BuiltInCategory.OST_WallTags,
    BuiltInCategory.OST_FloorTags,
    BuiltInCategory.OST_CeilingTags,
    BuiltInCategory.OST_RoofTags,
    BuiltInCategory.OST_StairsTags,
    BuiltInCategory.OST_ColumnTags,
    BuiltInCategory.OST_StructuralColumnTags,
    BuiltInCategory.OST_StructuralFramingTags,
    BuiltInCategory.OST_FurnitureTags,
    BuiltInCategory.OST_LightingFixtureTags,
    BuiltInCategory.OST_PlumbingFixtureTags,
    BuiltInCategory.OST_MechanicalEquipmentTags,
    BuiltInCategory.OST_MultiCategoryTags,
]

# ---------------------------------------------------------------------------
# UTILITY FUNCTIONS
# ---------------------------------------------------------------------------

def get_project_info(doc):
    """Extract project-level metadata."""
    info = doc.ProjectInformation
    return {
        "project_name": info.Name or "",
        "project_number": info.Number or "",
        "project_address": info.Address or "",
        "client_name": info.ClientName or "",
        "author": info.Author or "",
        "organisation": info.OrganizationName or "",
        "revit_version": doc.Application.VersionName or "",
        "extracted_at": datetime.now().isoformat(),
    }


def safe_get_param_value(param):
    """
    Safely read a Revit parameter value regardless of storage type.
    Returns a Python-native type (str, int, float, bool) or None.
    """
    if param is None or not param.HasValue:
        return None

    try:
        storage = param.StorageType

        if storage == StorageType.String:
            return param.AsString() or ""

        elif storage == StorageType.Integer:
            param_def = param.Definition
            if param_def is not None:
                try:
                    if hasattr(param_def, "GetDataType"):
                        data_type = param_def.GetDataType()
                        if str(data_type) == "autodesk.spec.aec:bool-2.0.0":
                            return bool(param.AsInteger())
                except Exception:
                    pass
            return param.AsInteger()

        elif storage == StorageType.Double:
            try:
                display_val = param.AsValueString()
                if display_val:
                    return display_val
            except Exception:
                pass
            return param.AsDouble()

        elif storage == StorageType.ElementId:
            eid = param.AsElementId()
            if eid and eid != ElementId.InvalidElementId:
                return eid.IntegerValue
            return None

        else:
            return None

    except Exception:
        return None


def get_all_parameters(element):
    """
    Extract all parameters from an element as a flat dict.
    Includes instance parameters and type parameters.
    """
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
    """Safely get the category name of an element."""
    try:
        if element.Category:
            return element.Category.Name
    except Exception:
        pass
    return "Unknown"


def bbox_uv_to_dict(bbox_uv):
    """
    Convert a Revit BoundingBoxUV (sheet coords in feet) to a dict
    with values in millimetres from sheet origin.
    """
    if bbox_uv is None:
        return None

    FEET_TO_MM = 304.8

    return {
        "min_u_mm": round(bbox_uv.Min.U * FEET_TO_MM, 3),
        "min_v_mm": round(bbox_uv.Min.V * FEET_TO_MM, 3),
        "max_u_mm": round(bbox_uv.Max.U * FEET_TO_MM, 3),
        "max_v_mm": round(bbox_uv.Max.V * FEET_TO_MM, 3),
    }


def xyz_to_sheet_uv(point_xyz, sheet_transform):
    """
    Project a 3D XYZ point into sheet UV coordinates.
    Used for elements that need model-space -> sheet-space conversion.
    """
    if point_xyz is None or sheet_transform is None:
        return None
    try:
        local = sheet_transform.Inverse.OfPoint(point_xyz)
        FEET_TO_MM = 304.8
        return {
            "u_mm": round(local.X * FEET_TO_MM, 3),
            "v_mm": round(local.Y * FEET_TO_MM, 3),
        }
    except Exception:
        return None


def bbox_center_mm(bbox_dict):
    """Center of a bbox dict in mm."""
    if bbox_dict is None:
        return None
    return {
        "u_mm": round((bbox_dict["min_u_mm"] + bbox_dict["max_u_mm"]) / 2.0, 3),
        "v_mm": round((bbox_dict["min_v_mm"] + bbox_dict["max_v_mm"]) / 2.0, 3),
    }


def offset_bbox_mm(bbox_dict, du_mm, dv_mm):
    """Shift a bbox dict by du/dv in mm."""
    if bbox_dict is None:
        return None
    return {
        "min_u_mm": round(bbox_dict["min_u_mm"] + du_mm, 3),
        "min_v_mm": round(bbox_dict["min_v_mm"] + dv_mm, 3),
        "max_u_mm": round(bbox_dict["max_u_mm"] + du_mm, 3),
        "max_v_mm": round(bbox_dict["max_v_mm"] + dv_mm, 3),
    }

# ---------------------------------------------------------------------------
# ANNOTATION CROP CENTRE HELPER
# ---------------------------------------------------------------------------

def get_annotation_crop_center_world(view):
    """
    Return the center of the annotation crop in model/world coordinates
    when possible; otherwise fall back to the CropBox center.
    """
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


def get_viewport_for_view_on_sheet(view, sheet):
    """Return the viewport element hosting this view on this sheet."""
    try:
        for vp_id in sheet.GetAllViewports():
            vp = sheet.Document.GetElement(vp_id)
            if vp and vp.ViewId == view.Id:
                return vp
    except Exception:
        pass
    return None


def get_viewport_center_sheet_mm(viewport):
    """Viewport box center on sheet in mm."""
    if viewport is None:
        return None
    FEET_TO_MM = 304.8
    try:
        c = viewport.GetBoxCenter()
        try:
            u = c.U
            v = c.V
        except AttributeError:
            u = c.X
            v = c.Y
        return {
            "u_mm": round(u * FEET_TO_MM, 3),
            "v_mm": round(v * FEET_TO_MM, 3),
        }
    except Exception:
        return None


def get_element_normalized_bbox(element, view):
    """
    Compute element bbox in VIEW-LOCAL PAPER SPACE (mm),
    where (0,0) is the annotation crop centre.

    This is the normalization-safe bbox.
    It is independent of sheet placement.
    """
    if view is None:
        return None

    FEET_TO_MM = 304.8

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

            du_ft_on_sheet = (dx * right.X + dy * right.Y + dz * right.Z) / scale
            dv_ft_on_sheet = (dx * up.X + dy * up.Y + dz * up.Z) / scale

            return du_ft_on_sheet * FEET_TO_MM, dv_ft_on_sheet * FEET_TO_MM

        bx0, bx1 = bbox_xyz.Min.X, bbox_xyz.Max.X
        by0, by1 = bbox_xyz.Min.Y, bbox_xyz.Max.Y
        bz0, bz1 = bbox_xyz.Min.Z, bbox_xyz.Max.Z

        us = []
        vs = []

        for cx in (bx0, bx1):
            for cy in (by0, by1):
                for cz in (bz0, bz1):
                    u_mm, v_mm = to_local_uv_mm(XYZ(cx, cy, cz))
                    us.append(u_mm)
                    vs.append(v_mm)

        return {
            "min_u_mm": round(min(us), 3),
            "min_v_mm": round(min(vs), 3),
            "max_u_mm": round(max(us), 3),
            "max_v_mm": round(max(vs), 3),
        }

    except Exception:
        return None

# ---------------------------------------------------------------------------
# SHEET-SPACE BOUNDING BOX
# ---------------------------------------------------------------------------

def get_view_type_family(view):
    """Classify view into plan, section/elevation, or other."""
    vt = view.ViewType

    PLAN_TYPES = [
        ViewType.FloorPlan,
        ViewType.CeilingPlan,
        ViewType.AreaPlan,
        ViewType.EngineeringPlan,
    ]
    SECTION_ELEVATION_TYPES = [
        ViewType.Section,
        ViewType.Elevation,
        ViewType.Detail,
    ]

    if vt in PLAN_TYPES:
        return "plan"
    elif vt in SECTION_ELEVATION_TYPES:
        return "section_elevation"
    else:
        return "other"


def get_element_sheet_bbox(element, view, sheet):
    """
    Absolute sheet bbox in mm.

    For view-based elements:
      absolute_sheet_bbox = normalized_view_bbox + viewport_center_on_sheet

    For sheet-owned elements:
      use native sheet bbox directly.
    """
    FEET_TO_MM = 304.8

    if view is None:
        try:
            bbox = element.get_BoundingBox(sheet)
            if bbox is not None:
                try:
                    return {
                        "min_u_mm": round(bbox.Min.U * FEET_TO_MM, 3),
                        "min_v_mm": round(bbox.Min.V * FEET_TO_MM, 3),
                        "max_u_mm": round(bbox.Max.U * FEET_TO_MM, 3),
                        "max_v_mm": round(bbox.Max.V * FEET_TO_MM, 3),
                    }
                except AttributeError:
                    return {
                        "min_u_mm": round(bbox.Min.X * FEET_TO_MM, 3),
                        "min_v_mm": round(bbox.Min.Y * FEET_TO_MM, 3),
                        "max_u_mm": round(bbox.Max.X * FEET_TO_MM, 3),
                        "max_v_mm": round(bbox.Max.Y * FEET_TO_MM, 3),
                    }
        except Exception:
            pass
        return None

    normalized_bbox = get_element_normalized_bbox(element, view)
    if normalized_bbox is None:
        return None

    viewport = get_viewport_for_view_on_sheet(view, sheet)
    if viewport is None:
        return None

    vp_center = get_viewport_center_sheet_mm(viewport)
    if vp_center is None:
        return None

    return offset_bbox_mm(
        normalized_bbox,
        vp_center["u_mm"],
        vp_center["v_mm"]
    )

# ---------------------------------------------------------------------------
# ELEMENT EXTRACTION
# ---------------------------------------------------------------------------

def extract_elements_from_view(view, sheet, doc):
    """
    Collect all target-category elements visible in a view.
    Returns a dict keyed by element ID integer.
    """
    elements = {}
    viewport = get_viewport_for_view_on_sheet(view, sheet)

    for category in TARGET_CATEGORIES:
        try:
            collector = (
                FilteredElementCollector(doc, view.Id)
                .OfCategory(category)
                .WhereElementIsNotElementType()
            )

            for elem in collector:
                try:
                    elem_id = elem.Id.IntegerValue

                    if elem_id in elements:
                        continue

                    entry = {
                        "element_id": elem_id,
                        "category": get_element_category_name(elem),
                        "family_name": "",
                        "type_name": "",
                        "level": "",
                        "parameters": {},
                        "sheet_bbox": None,
                        "normalized_view_bbox": None,
                        "normalized_view_bbox_center": None,
                        "source_view": view.Name,
                        "source_view_type": str(view.ViewType),
                        "source_viewport_id": viewport.Id.IntegerValue if viewport else None,
                    }

                    try:
                        type_id = elem.GetTypeId()
                        if type_id and type_id != ElementId.InvalidElementId:
                            elem_type = doc.GetElement(type_id)
                            if elem_type:
                                entry["type_name"] = elem_type.Name or ""
                                fam_name_param = elem_type.get_Parameter(
                                    BuiltInParameter.ALL_MODEL_FAMILY_NAME
                                )
                                if fam_name_param:
                                    entry["family_name"] = fam_name_param.AsString() or ""
                    except Exception:
                        pass

                    try:
                        level_param = elem.get_Parameter(
                            BuiltInParameter.FAMILY_LEVEL_PARAM
                        ) or elem.get_Parameter(
                            BuiltInParameter.SCHEDULE_LEVEL_PARAM
                        )
                        if level_param:
                            level_id = level_param.AsElementId()
                            if level_id and level_id != ElementId.InvalidElementId:
                                level_elem = doc.GetElement(level_id)
                                if level_elem:
                                    entry["level"] = level_elem.Name or ""
                    except Exception:
                        pass

                    entry["parameters"] = get_all_parameters(elem)

                    entry["normalized_view_bbox"] = get_element_normalized_bbox(elem, view)
                    entry["normalized_view_bbox_center"] = bbox_center_mm(entry["normalized_view_bbox"])
                    entry["sheet_bbox"] = get_element_sheet_bbox(elem, view, sheet)

                    try:
                        mb = elem.get_BoundingBox(None)
                        if mb:
                            FEET_TO_MM = 304.8
                            entry["model_bbox_mm"] = {
                                "min_x_mm": round(mb.Min.X * FEET_TO_MM, 3),
                                "min_y_mm": round(mb.Min.Y * FEET_TO_MM, 3),
                                "min_z_mm": round(mb.Min.Z * FEET_TO_MM, 3),
                                "max_x_mm": round(mb.Max.X * FEET_TO_MM, 3),
                                "max_y_mm": round(mb.Max.Y * FEET_TO_MM, 3),
                                "max_z_mm": round(mb.Max.Z * FEET_TO_MM, 3),
                                "length_mm": round((mb.Max.X - mb.Min.X) * FEET_TO_MM, 1),
                                "width_mm": round((mb.Max.Y - mb.Min.Y) * FEET_TO_MM, 1),
                                "height_mm": round((mb.Max.Z - mb.Min.Z) * FEET_TO_MM, 1),
                            }
                    except Exception:
                        pass

                    elements[elem_id] = entry

                except Exception:
                    continue

        except Exception:
            continue

    return elements

# ---------------------------------------------------------------------------
# TAG EXTRACTION
# ---------------------------------------------------------------------------

def extract_tags_from_sheet(sheet, doc):
    """
    Collect all tags on a sheet with their tagged element references.
    Tags are sheet-level annotation objects.
    """
    tags = []

    for category in TAG_CATEGORIES:
        try:
            collector = (
                FilteredElementCollector(doc, sheet.Id)
                .OfCategory(category)
                .WhereElementIsNotElementType()
            )

            for tag in collector:
                try:
                    tag_entry = {
                        "tag_id": tag.Id.IntegerValue,
                        "tag_category": get_element_category_name(tag),
                        "tag_text": "",
                        "tagged_element_id": None,
                        "tagged_element_ids": [],
                        "is_orphaned": False,
                        "sheet_bbox": None,
                        "head_position": None,
                        "leader_end": None,
                        "has_leader": False,
                    }

                    try:
                        tag_entry["tag_text"] = tag.TagText or ""
                    except Exception:
                        pass

                    try:
                        if hasattr(tag, "TaggedElementId"):
                            tagged_id = tag.TaggedElementId
                            if tagged_id and tagged_id != ElementId.InvalidElementId:
                                tag_entry["tagged_element_id"] = tagged_id.IntegerValue
                    except Exception:
                        pass

                    try:
                        if hasattr(tag, "GetTaggedElementIds"):
                            for ref_id in tag.GetTaggedElementIds():
                                if ref_id and ref_id != ElementId.InvalidElementId:
                                    tag_entry["tagged_element_ids"].append(ref_id.IntegerValue)
                    except Exception:
                        pass

                    try:
                        tag_entry["is_orphaned"] = tag.IsOrphaned
                    except Exception:
                        pass

                    try:
                        tag_entry["has_leader"] = tag.HasLeader
                        if tag.HasLeader:
                            try:
                                leader_end = tag.LeaderEnd
                                FEET_TO_MM = 304.8
                                tag_entry["leader_end"] = {
                                    "u_mm": round(leader_end.U * FEET_TO_MM, 3),
                                    "v_mm": round(leader_end.V * FEET_TO_MM, 3),
                                }
                            except Exception:
                                pass
                    except Exception:
                        pass

                    try:
                        head_pos = tag.TagHeadPosition
                        if head_pos:
                            FEET_TO_MM = 304.8
                            tag_entry["head_position"] = {
                                "u_mm": round(head_pos.U * FEET_TO_MM, 3),
                                "v_mm": round(head_pos.V * FEET_TO_MM, 3),
                            }
                    except Exception:
                        pass

                    tag_entry["sheet_bbox"] = get_element_sheet_bbox(tag, None, sheet)

                    tags.append(tag_entry)

                except Exception:
                    continue

        except Exception:
            continue

    return tags

# ---------------------------------------------------------------------------
# DIMENSION EXTRACTION
# ---------------------------------------------------------------------------

def extract_dimensions_from_sheet(sheet, doc):
    """
    Collect all dimensions on a sheet with their referenced element IDs
    and measured values.
    """
    dimensions = []

    try:
        collector = (
            FilteredElementCollector(doc, sheet.Id)
            .OfClass(Dimension)
            .WhereElementIsNotElementType()
        )

        for dim in collector:
            try:
                dim_entry = {
                    "dim_id": dim.Id.IntegerValue,
                    "value_string": "",
                    "value_mm": None,
                    "referenced_element_ids": [],
                    "sheet_bbox": None,
                    "dim_type": "",
                    "num_segments": 0,
                    "segments": [],
                }

                try:
                    dim_entry["value_string"] = dim.ValueString or ""
                except Exception:
                    pass

                try:
                    raw_val = dim.Value
                    if raw_val is not None:
                        FEET_TO_MM = 304.8
                        dim_entry["value_mm"] = round(raw_val * FEET_TO_MM, 3)
                except Exception:
                    pass

                try:
                    dim_type = doc.GetElement(dim.GetTypeId())
                    if dim_type:
                        dim_entry["dim_type"] = dim_type.Name or ""
                except Exception:
                    pass

                try:
                    refs = dim.References
                    for ref in refs:
                        try:
                            ref_elem_id = ref.ElementId
                            if ref_elem_id and ref_elem_id != ElementId.InvalidElementId:
                                eid = ref_elem_id.IntegerValue
                                if eid not in dim_entry["referenced_element_ids"]:
                                    dim_entry["referenced_element_ids"].append(eid)
                        except Exception:
                            continue
                except Exception:
                    pass

                try:
                    segments = dim.Segments
                    if segments and segments.Size > 0:
                        dim_entry["num_segments"] = segments.Size
                        FEET_TO_MM = 304.8
                        for seg in segments:
                            try:
                                seg_entry = {
                                    "value_string": seg.ValueString or "",
                                    "value_mm": round(seg.Value * FEET_TO_MM, 3) if seg.Value is not None else None,
                                }
                                dim_entry["segments"].append(seg_entry)
                            except Exception:
                                continue
                except Exception:
                    pass

                dim_entry["sheet_bbox"] = get_element_sheet_bbox(dim, None, sheet)

                dimensions.append(dim_entry)

            except Exception:
                continue

    except Exception:
        pass

    return dimensions

# ---------------------------------------------------------------------------
# TEXT NOTE EXTRACTION
# ---------------------------------------------------------------------------

def extract_text_notes_from_sheet(sheet, doc):
    """
    Collect all text notes on a sheet with their content and position.
    """
    text_notes = []

    try:
        collector = (
            FilteredElementCollector(doc, sheet.Id)
            .OfClass(TextNote)
            .WhereElementIsNotElementType()
        )

        for tn in collector:
            try:
                FEET_TO_MM = 304.8
                coord = tn.Coord

                tn_entry = {
                    "text_note_id": tn.Id.IntegerValue,
                    "text": tn.Text or "",
                    "position": {
                        "u_mm": round(coord.X * FEET_TO_MM, 3),
                        "v_mm": round(coord.Y * FEET_TO_MM, 3),
                    } if coord else None,
                    "width_mm": None,
                    "sheet_bbox": None,
                }

                try:
                    width_param = tn.get_Parameter(BuiltInParameter.TEXT_BOX_WIDTH)
                    if width_param:
                        tn_entry["width_mm"] = round(width_param.AsDouble() * FEET_TO_MM, 3)
                except Exception:
                    pass

                tn_entry["sheet_bbox"] = get_element_sheet_bbox(tn, None, sheet)

                text_notes.append(tn_entry)

            except Exception:
                continue

    except Exception:
        pass

    return text_notes

# ---------------------------------------------------------------------------
# SCHEDULE EXTRACTION
# ---------------------------------------------------------------------------

def extract_schedules_from_sheet(sheet, doc):
    """
    Collect all schedule instances on a sheet and extract their
    tabular data row by row.
    """
    schedules = []

    try:
        collector = (
            FilteredElementCollector(doc, sheet.Id)
            .OfClass(ScheduleSheetInstance)
            .WhereElementIsNotElementType()
        )

        for sch_instance in collector:
            try:
                sch_entry = {
                    "schedule_instance_id": sch_instance.Id.IntegerValue,
                    "schedule_name": "",
                    "schedule_view_id": None,
                    "sheet_bbox": None,
                    "headers": [],
                    "rows": [],
                }

                sch_view_id = sch_instance.ScheduleId
                if sch_view_id and sch_view_id != ElementId.InvalidElementId:
                    sch_entry["schedule_view_id"] = sch_view_id.IntegerValue
                    sch_view = doc.GetElement(sch_view_id)

                    if sch_view:
                        sch_entry["schedule_name"] = sch_view.Name or ""

                        try:
                            table_data = sch_view.GetTableData()
                            section_data = table_data.GetSectionData(SectionType.Body)
                            header_section = table_data.GetSectionData(SectionType.Header)

                            if header_section:
                                for col in range(header_section.NumberOfColumns):
                                    try:
                                        cell_text = header_section.GetCellText(
                                            header_section.LastRowNumber, col
                                        )
                                        sch_entry["headers"].append(cell_text or "")
                                    except Exception:
                                        sch_entry["headers"].append("")

                            if section_data:
                                for row in range(section_data.NumberOfRows):
                                    row_data = []
                                    for col in range(section_data.NumberOfColumns):
                                        try:
                                            cell_text = section_data.GetCellText(row, col)
                                            row_data.append(cell_text or "")
                                        except Exception:
                                            row_data.append("")
                                    sch_entry["rows"].append(row_data)

                        except Exception:
                            pass

                sch_entry["sheet_bbox"] = get_element_sheet_bbox(sch_instance, None, sheet)

                schedules.append(sch_entry)

            except Exception:
                continue

    except Exception:
        pass

    return schedules

# ---------------------------------------------------------------------------
# VIEWPORT EXTRACTION
# ---------------------------------------------------------------------------

def extract_section_markers_from_view(view, sheet, doc, viewport_id=None):
    """
    Collect section/callout/elevation markers visible in a plan/detail view.
    """
    markers = []
    MARKER_CATEGORIES = []
    for _cat_name in [
        "OST_SectionAnalytical",
        "OST_ElevationMarks",
        "OST_CalloutLeaderLine",
        "OST_ReferenceLines",
        "OST_Viewers",
    ]:
        _cat = getattr(BuiltInCategory, _cat_name, None)
        if _cat is not None:
            MARKER_CATEGORIES.append(_cat)
    try:
        for cat in MARKER_CATEGORIES:
            try:
                collector = (
                    FilteredElementCollector(doc, view.Id)
                    .OfCategory(cat)
                    .WhereElementIsNotElementType()
                )
                for marker in collector:
                    try:
                        marker_entry = {
                            "marker_id": marker.Id.IntegerValue,
                            "marker_category": str(marker.Category.Name) if marker.Category else "",
                            "source_view": view.Name,
                            "source_viewport_id": viewport_id,
                            "referenced_view_id": None,
                            "referenced_view_name": "",
                            "sheet_bbox": get_element_sheet_bbox(marker, view, sheet),
                        }
                        try:
                            ref_id_param = marker.get_Parameter(
                                BuiltInParameter.REFERENCED_VIEW_ID
                            )
                            if ref_id_param:
                                ref_id = ref_id_param.AsElementId()
                                if ref_id and ref_id != ElementId.InvalidElementId:
                                    marker_entry["referenced_view_id"] = ref_id.IntegerValue
                                    ref_view = doc.GetElement(ref_id)
                                    if ref_view:
                                        marker_entry["referenced_view_name"] = ref_view.Name or ""
                        except Exception:
                            pass
                        markers.append(marker_entry)
                    except Exception:
                        continue
            except Exception:
                continue
    except Exception:
        pass
    return markers


def extract_view_titles_from_sheet(sheet, doc):
    """
    Collect viewport label (view title) family instances on the sheet.
    """
    titles = []
    try:
        collector = (
            FilteredElementCollector(doc, sheet.Id)
            .OfCategory(BuiltInCategory.OST_ViewportLabel)
            .WhereElementIsNotElementType()
        )
        for label in collector:
            try:
                entry = {
                    "label_id": label.Id.IntegerValue,
                    "sheet_bbox": get_element_sheet_bbox(label, None, sheet),
                    "view_id": None,
                    "view_name": "",
                }
                try:
                    all_params = get_all_parameters(label)
                    entry["parameters"] = all_params
                except Exception:
                    pass
                titles.append(entry)
            except Exception:
                continue
    except Exception:
        pass
    return titles


def extract_viewports_from_sheet(sheet, doc):
    """
    Extract all viewports on a sheet - their position, associated view,
    view type, scale, and crop region.
    """
    viewports = []

    try:
        for vp_id in sheet.GetAllViewports():
            try:
                vp = doc.GetElement(vp_id)
                if not vp:
                    continue

                FEET_TO_MM = 304.8
                centre = vp.GetBoxCenter()
                try:
                    centre_u = centre.U
                    centre_v = centre.V
                except AttributeError:
                    centre_u = centre.X
                    centre_v = centre.Y

                vp_entry = {
                    "viewport_id": vp.Id.IntegerValue,
                    "view_id": vp.ViewId.IntegerValue,
                    "view_name": "",
                    "view_type": "",
                    "view_scale": None,

                    "centre_u_mm": round(centre_u * FEET_TO_MM, 3),
                    "centre_v_mm": round(centre_v * FEET_TO_MM, 3),

                    "normalization_origin": "annotation_crop_center",
                    "normalization_center_sheet": {
                        "u_mm": round(centre_u * FEET_TO_MM, 3),
                        "v_mm": round(centre_v * FEET_TO_MM, 3),
                    },

                    "sheet_bbox": None,
                    "crop_region": None,
                    "annotation_crop_region": None,
                    "annotation_crop_used": False,
                }

                view = doc.GetElement(vp.ViewId)
                if view:
                    vp_entry["view_name"] = view.Name or ""
                    vp_entry["view_type"] = str(view.ViewType)
                    vp_entry["view_scale"] = view.Scale

                    try:
                        crop = view.CropBox
                        if crop:
                            vp_entry["crop_region"] = {
                                "min_x_mm": round(crop.Min.X * FEET_TO_MM, 3),
                                "min_y_mm": round(crop.Min.Y * FEET_TO_MM, 3),
                                "max_x_mm": round(crop.Max.X * FEET_TO_MM, 3),
                                "max_y_mm": round(crop.Max.Y * FEET_TO_MM, 3),
                            }
                    except Exception:
                        pass

                    try:
                        if hasattr(view, "GetAnnotationCropBox"):
                            annot = view.GetAnnotationCropBox()
                            if annot:
                                vp_entry["annotation_crop_region"] = {
                                    "min_x_mm": round(annot.Min.X * FEET_TO_MM, 3),
                                    "min_y_mm": round(annot.Min.Y * FEET_TO_MM, 3),
                                    "max_x_mm": round(annot.Max.X * FEET_TO_MM, 3),
                                    "max_y_mm": round(annot.Max.Y * FEET_TO_MM, 3),
                                }
                                vp_entry["annotation_crop_used"] = True
                    except Exception:
                        pass

                    try:
                        anchor = get_annotation_crop_center_world(view)
                        if anchor:
                            vp_entry["annotation_crop_center_model_mm"] = {
                                "x_mm": round(anchor.X * FEET_TO_MM, 3),
                                "y_mm": round(anchor.Y * FEET_TO_MM, 3),
                                "z_mm": round(anchor.Z * FEET_TO_MM, 3),
                            }
                    except Exception:
                        pass

                    try:
                        right = view.RightDirection
                        up = view.UpDirection
                        vp_entry["view_basis"] = {
                            "right_x": round(right.X, 6),
                            "right_y": round(right.Y, 6),
                            "right_z": round(right.Z, 6),
                            "up_x": round(up.X, 6),
                            "up_y": round(up.Y, 6),
                            "up_z": round(up.Z, 6),
                        }
                    except Exception:
                        pass

                    try:
                        vt = str(view.ViewType)
                        if "Section" in vt or "Elevation" in vt or "Detail" in vt:
                            orig = view.Origin
                            vdir = view.ViewDirection
                            udir = view.UpDirection
                            rdir = view.RightDirection
                            vp_entry["section_plane"] = {
                                "origin_x_mm": round(orig.X * FEET_TO_MM, 3),
                                "origin_y_mm": round(orig.Y * FEET_TO_MM, 3),
                                "origin_z_mm": round(orig.Z * FEET_TO_MM, 3),
                                "view_dir_x": round(vdir.X, 6),
                                "view_dir_y": round(vdir.Y, 6),
                                "view_dir_z": round(vdir.Z, 6),
                                "up_dir_x": round(udir.X, 6),
                                "up_dir_y": round(udir.Y, 6),
                                "up_dir_z": round(udir.Z, 6),
                                "right_dir_x": round(rdir.X, 6),
                                "right_dir_y": round(rdir.Y, 6),
                                "right_dir_z": round(rdir.Z, 6),
                            }
                    except Exception:
                        pass

                vp_entry["sheet_bbox"] = get_element_sheet_bbox(vp, None, sheet)

                viewports.append(vp_entry)

            except Exception:
                continue

    except Exception:
        pass

    return viewports

# ---------------------------------------------------------------------------
# SHEET METADATA
# ---------------------------------------------------------------------------

def get_sheet_metadata(sheet, doc):
    """Extract all metadata for a sheet."""
    FEET_TO_MM = 304.8

    meta = {
        "sheet_id": sheet.Id.IntegerValue,
        "sheet_number": sheet.SheetNumber or "",
        "sheet_name": sheet.Name or "",
        "sheet_discipline": "",
        "sheet_set": "",
        "revision": "",
        "revision_date": "",
        "designed_by": "",
        "checked_by": "",
        "approved_by": "",
        "drawn_by": "",
        "width_mm": None,
        "height_mm": None,
        "title_block_name": "",
        "all_parameters": {},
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

    param_map = {}
    for _key, _bip_name in [
        ("sheet_discipline", "SHEET_DISCIPLINE"),
        ("revision", "SHEET_CURRENT_REVISION"),
        ("revision_date", "SHEET_CURRENT_REVISION_DATE"),
        ("designed_by", "SHEET_DESIGNED_BY"),
        ("checked_by", "SHEET_CHECKED_BY"),
        ("approved_by", "SHEET_APPROVED_BY"),
        ("drawn_by", "SHEET_DRAWN_BY"),
    ]:
        _bip = getattr(BuiltInParameter, _bip_name, None)
        if _bip is not None:
            param_map[_key] = _bip

    for key, bip in param_map.items():
        try:
            param = sheet.get_Parameter(bip)
            if param:
                val = safe_get_param_value(param)
                if val is not None:
                    meta[key] = val
        except Exception:
            pass

    meta["all_parameters"] = get_all_parameters(sheet)

    return meta

# ---------------------------------------------------------------------------
# VIEW-LEVEL ANNOTATION EXTRACTION
# ---------------------------------------------------------------------------

def extract_text_notes_from_view(view, sheet, doc, viewport_id=None):
    text_notes = []
    try:
        collector = (
            FilteredElementCollector(doc, view.Id)
            .OfClass(TextNote)
            .WhereElementIsNotElementType()
        )
        for tn in collector:
            try:
                FEET_TO_MM = 304.8
                coord = tn.Coord
                tn_entry = {
                    "text_note_id": tn.Id.IntegerValue,
                    "text": tn.Text or "",
                    "source_view": view.Name,
                    "source_viewport_id": viewport_id,
                    "position": None,
                    "width_mm": None,
                    "sheet_bbox": None,
                }
                if coord:
                    tn_entry["position"] = {
                        "u_mm": round(coord.X * FEET_TO_MM, 3),
                        "v_mm": round(coord.Y * FEET_TO_MM, 3),
                    }
                try:
                    wp = tn.get_Parameter(BuiltInParameter.TEXT_BOX_WIDTH)
                    if wp:
                        tn_entry["width_mm"] = round(wp.AsDouble() * FEET_TO_MM, 3)
                except Exception:
                    pass
                tn_entry["sheet_bbox"] = get_element_sheet_bbox(tn, view, sheet)
                text_notes.append(tn_entry)
            except Exception:
                continue
    except Exception:
        pass
    return text_notes


def extract_dimensions_from_view(view, sheet, doc, viewport_id=None):
    dimensions = []
    try:
        collector = (
            FilteredElementCollector(doc, view.Id)
            .OfClass(Dimension)
            .WhereElementIsNotElementType()
        )
        for dim in collector:
            try:
                dim_entry = {
                    "dim_id": dim.Id.IntegerValue,
                    "value_string": "",
                    "value_mm": None,
                    "referenced_element_ids": [],
                    "sheet_bbox": None,
                    "dim_type": "",
                    "num_segments": 0,
                    "segments": [],
                    "source_view": view.Name,
                    "source_viewport_id": viewport_id,
                }
                try:
                    dim_entry["value_string"] = dim.ValueString or ""
                except Exception:
                    pass
                try:
                    raw_val = dim.Value
                    if raw_val is not None:
                        dim_entry["value_mm"] = round(raw_val * 304.8, 3)
                except Exception:
                    pass
                try:
                    dt = doc.GetElement(dim.GetTypeId())
                    if dt:
                        dim_entry["dim_type"] = dt.Name or ""
                except Exception:
                    pass
                try:
                    for ref in dim.References:
                        try:
                            rid = ref.ElementId
                            if rid and rid != ElementId.InvalidElementId:
                                eid = rid.IntegerValue
                                if eid not in dim_entry["referenced_element_ids"]:
                                    dim_entry["referenced_element_ids"].append(eid)
                        except Exception:
                            continue
                except Exception:
                    pass
                try:
                    segs = dim.Segments
                    if segs and segs.Size > 0:
                        dim_entry["num_segments"] = segs.Size
                        for seg in segs:
                            try:
                                dim_entry["segments"].append({
                                    "value_string": seg.ValueString or "",
                                    "value_mm": round(seg.Value * 304.8, 3) if seg.Value is not None else None,
                                })
                            except Exception:
                                continue
                except Exception:
                    pass
                dim_entry["sheet_bbox"] = get_element_sheet_bbox(dim, view, sheet)
                dimensions.append(dim_entry)
            except Exception:
                continue
    except Exception:
        pass
    return dimensions


def extract_tags_from_view(view, sheet, doc, viewport_id=None):
    tags = []
    for category in TAG_CATEGORIES:
        try:
            collector = (
                FilteredElementCollector(doc, view.Id)
                .OfCategory(category)
                .WhereElementIsNotElementType()
            )
            for tag in collector:
                try:
                    tag_entry = {
                        "tag_id": tag.Id.IntegerValue,
                        "tag_category": get_element_category_name(tag),
                        "tag_text": "",
                        "tagged_element_id": None,
                        "tagged_element_ids": [],
                        "is_orphaned": False,
                        "sheet_bbox": None,
                        "head_position": None,
                        "leader_end": None,
                        "has_leader": False,
                        "source_view": view.Name,
                        "source_viewport_id": viewport_id,
                    }
                    try:
                        tag_entry["tag_text"] = tag.TagText or ""
                    except Exception:
                        pass
                    try:
                        if hasattr(tag, "TaggedElementId"):
                            tid = tag.TaggedElementId
                            if tid and tid != ElementId.InvalidElementId:
                                tag_entry["tagged_element_id"] = tid.IntegerValue
                    except Exception:
                        pass
                    try:
                        if hasattr(tag, "GetTaggedElementIds"):
                            for rid in tag.GetTaggedElementIds():
                                if rid and rid != ElementId.InvalidElementId:
                                    tag_entry["tagged_element_ids"].append(rid.IntegerValue)
                    except Exception:
                        pass
                    try:
                        tag_entry["is_orphaned"] = tag.IsOrphaned
                    except Exception:
                        pass
                    try:
                        tag_entry["has_leader"] = tag.HasLeader
                        if tag.HasLeader:
                            try:
                                le = tag.LeaderEnd
                                tag_entry["leader_end"] = {
                                    "u_mm": round(le.U * 304.8, 3),
                                    "v_mm": round(le.V * 304.8, 3),
                                }
                            except Exception:
                                pass
                    except Exception:
                        pass
                    try:
                        hp = tag.TagHeadPosition
                        if hp:
                            tag_entry["head_position"] = {
                                "u_mm": round(hp.U * 304.8, 3),
                                "v_mm": round(hp.V * 304.8, 3),
                            }
                    except Exception:
                        pass
                    tag_entry["sheet_bbox"] = get_element_sheet_bbox(tag, view, sheet)
                    tags.append(tag_entry)
                except Exception:
                    continue
        except Exception:
            continue
    return tags

# ---------------------------------------------------------------------------
# MAIN SHEET PROCESSOR
# ---------------------------------------------------------------------------

def process_sheet(sheet, doc, output_dir, project_name):
    """
    Full extraction pipeline for a single sheet.
    Writes one JSON file to output_dir/project_name/<sheet_number>.json
    """
    sheet_number = (sheet.SheetNumber or "unknown").replace("/", "-")
    output = {
        "schema_version": "1.2",
        "project_name": project_name,
        "sheet_metadata": {},
        "viewports": [],
        "elements": {},
        "tags": [],
        "dimensions": [],
        "text_notes": [],
        "schedules": [],
        "extraction_errors": [],
    }

    errors = []

    try:
        output["sheet_metadata"] = get_sheet_metadata(sheet, doc)
    except Exception as e:
        errors.append({"stage": "metadata", "error": str(e)})

    try:
        output["viewports"] = extract_viewports_from_sheet(sheet, doc)
    except Exception as e:
        errors.append({"stage": "viewports", "error": str(e)})

    all_elements = {}
    for vp_id in sheet.GetAllViewports():
        try:
            vp = doc.GetElement(vp_id)
            if not vp:
                continue
            view = doc.GetElement(vp.ViewId)
            if not view:
                continue
            view_elements = extract_elements_from_view(view, sheet, doc)
            all_elements.update(view_elements)
        except Exception as e:
            errors.append({
                "stage": "elements",
                "viewport_id": vp_id.IntegerValue,
                "error": str(e)
            })

    output["elements"] = list(all_elements.values())

    try:
        output["tags"] = extract_tags_from_sheet(sheet, doc)
    except Exception as e:
        errors.append({"stage": "tags", "error": str(e)})

    try:
        output["dimensions"] = extract_dimensions_from_sheet(sheet, doc)
    except Exception as e:
        errors.append({"stage": "dimensions", "error": str(e)})

    try:
        output["text_notes"] = extract_text_notes_from_sheet(sheet, doc)
    except Exception as e:
        errors.append({"stage": "text_notes", "error": str(e)})

    try:
        output["schedules"] = extract_schedules_from_sheet(sheet, doc)
    except Exception as e:
        errors.append({"stage": "schedules", "error": str(e)})

    try:
        output["view_titles"] = extract_view_titles_from_sheet(sheet, doc)
    except Exception as e:
        errors.append({"stage": "view_titles", "error": str(e)})

    seen_tn_ids = set(tn["text_note_id"] for tn in output["text_notes"])
    seen_dim_ids = set(d["dim_id"] for d in output["dimensions"])
    seen_tag_ids = set(t["tag_id"] for t in output["tags"])
    seen_marker_ids = set()
    output["section_markers"] = []

    for vp_id in sheet.GetAllViewports():
        try:
            vp = doc.GetElement(vp_id)
            if not vp:
                continue
            view = doc.GetElement(vp.ViewId)
            if not view:
                continue
            vp_int_id = vp.Id.IntegerValue
            for tn in extract_text_notes_from_view(view, sheet, doc, vp_int_id):
                if tn["text_note_id"] not in seen_tn_ids:
                    output["text_notes"].append(tn)
                    seen_tn_ids.add(tn["text_note_id"])
            for dim in extract_dimensions_from_view(view, sheet, doc, vp_int_id):
                if dim["dim_id"] not in seen_dim_ids:
                    output["dimensions"].append(dim)
                    seen_dim_ids.add(dim["dim_id"])
            for tag in extract_tags_from_view(view, sheet, doc, vp_int_id):
                if tag["tag_id"] not in seen_tag_ids:
                    output["tags"].append(tag)
                    seen_tag_ids.add(tag["tag_id"])
            for sm in extract_section_markers_from_view(view, sheet, doc, vp_int_id):
                if sm["marker_id"] not in seen_marker_ids:
                    output["section_markers"].append(sm)
                    seen_marker_ids.add(sm["marker_id"])
        except Exception as e:
            errors.append({"stage": "view_annotations", "error": str(e)})

    output["extraction_errors"] = errors

    safe_project = "".join(
        c for c in project_name if c.isalnum() or c in (" ", "_", "-")
    ).strip()
    project_dir = os.path.join(output_dir, safe_project)
    if not os.path.exists(project_dir):
        os.makedirs(project_dir)

    filename = "{0}.json".format(sheet_number)
    filepath = os.path.join(project_dir, filename)

    with io.open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    return filepath, len(errors)

# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

def main():
    doc = revit.doc
    output = script.get_output()
    output.close_others()

    output.print_md("# Revit Sheet Extractor  v1.2")
    output.print_md("Extracting ground truth labels for AI dataset...")

    project_info = get_project_info(doc)
    project_name = project_info.get("project_name") or "unnamed_project"
    project_number = project_info.get("project_number") or ""
    if project_number:
        project_name = "{0}_{1}".format(project_number, project_name)

    output.print_md("**Project:** {0}".format(project_name))

    safe_project = "".join(
        c for c in project_name if c.isalnum() or c in (" ", "_", "-")
    ).strip()
    project_dir = os.path.join(OUTPUT_DIR, safe_project)
    if not os.path.exists(project_dir):
        os.makedirs(project_dir)

    with open(os.path.join(project_dir, "_project_info.json"), "w") as f:
        json.dump(project_info, f, indent=2)

    sheets = (
        FilteredElementCollector(doc)
        .OfCategory(BuiltInCategory.OST_Sheets)
        .WhereElementIsNotElementType()
        .ToElements()
    )

    sheets = sorted(sheets, key=lambda s: s.SheetNumber or "")
    total = len(sheets)
    output.print_md("**Sheets found:** {0}".format(total))

    success_count = 0
    error_count = 0
    results = []

    for i, sheet in enumerate(sheets):
        sheet_num = sheet.SheetNumber or "sheet_{0}".format(i)
        sheet_name = sheet.Name or ""

        output.print_md(
            "Processing {0}/{1}: **{2}** - {3}".format(i + 1, total, sheet_num, sheet_name)
        )

        try:
            filepath, num_errors = process_sheet(
                sheet, doc, OUTPUT_DIR, project_name
            )
            success_count += 1
            results.append({
                "sheet_number": sheet_num,
                "sheet_name": sheet_name,
                "output_file": filepath,
                "errors": num_errors,
                "status": "ok" if num_errors == 0 else "partial",
            })

            if num_errors > 0:
                output.print_md(
                    "  [!] {0} non-critical error(s) - partial data written".format(num_errors)
                )

        except Exception as e:
            error_count += 1
            results.append({
                "sheet_number": sheet_num,
                "sheet_name": sheet_name,
                "output_file": None,
                "errors": 1,
                "status": "failed",
                "fatal_error": str(e),
            })
            output.print_md("  FAILED: {0}".format(str(e)))

    manifest = {
        "project_name": project_name,
        "extracted_at": datetime.now().isoformat(),
        "total_sheets": total,
        "successful": success_count,
        "failed": error_count,
        "output_dir": OUTPUT_DIR,
        "sheets": results,
    }

    manifest_path = os.path.join(project_dir, "_manifest.json")
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    output.print_md("---")
    output.print_md("## Complete")
    output.print_md("- OK Successful: **{0}**".format(success_count))
    output.print_md("- FAILED: **{0}**".format(error_count))
    output.print_md("- Output: `{0}`".format(project_dir))
    output.print_md("- Manifest: `{0}`".format(manifest_path))


if __name__ == "__main__":
    main()