# File: stitch_line_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Stitch Lines panel of the active mesh, and the path being drawn in the
# viewport. The panel reads from top to bottom as the task goes: make a line,
# pick it, choose what kind of thread it is.

import bpy  # pyright: ignore
import gpu  # pyright: ignore

from bpy.types import Panel, UIList  # pyright: ignore
from gpu_extras.batch import batch_for_shader  # pyright: ignore

from ...core import selection, stitch_lines
from ...core.utils import get_category_name
from ...i18n.text import iface_
from ...mesh_ops import stitch_line_ops, stitch_ops
from . import status_notes
from .force_field_status import draw_wrapped


# [feature] list:OBJECT_UL_StitchLines
class OBJECT_UL_StitchLines(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property):
        row = layout.row(align=True)
        swatch = row.row()
        swatch.ui_units_x = 1.0
        swatch.prop(item, "color", text="")
        row.prop(item, "name", text="", emboss=False)


def _draw_lines_list(context, layout, obj):
    """The lines of *obj*, and under them the thread of the picked one."""
    row = layout.row()
    row.template_list("OBJECT_UL_StitchLines", "", obj, "ppf_stitch_lines",
                      obj, "ppf_stitch_lines_index", rows=3)
    k = max(0, min(obj.ppf_stitch_lines_index, len(obj.ppf_stitch_lines) - 1))
    side = row.column(align=True)
    side.operator("object.stitch_line_select", text="", icon="RESTRICT_SELECT_OFF").index = k
    side.operator("object.stitch_line_remove", text="", icon="REMOVE").index = k
    item = obj.ppf_stitch_lines[k]
    box = layout.box()
    box.label(text=iface_("Kind of thread:"))
    presets = box.grid_flow(row_major=True, columns=2, align=True)
    for key, (label, *_) in stitch_lines.LINE_PRESETS.items():
        op = presets.operator("object.stitch_line_preset", text=iface_(label))
        op.index, op.preset = k, key
    column = box.column()
    column.use_property_split = True
    column.use_property_decorate = False
    column.prop(item, "shorten", slider=True)
    column.prop(item, "stretch")
    column.prop(item, "bend")
    shown = bool(stitch_ops.threads_of(context.scene, obj, item))
    box.operator("object.stitch_line_thread", icon="HIDE_OFF" if shown else "HIDE_ON", depress=shown).index = k


# [feature] panel:SSH_PT_StitchLines
class VIEW3D_PT_StitchLines(Panel):
    """Lines of thread drawn on a shell, each with its own stiffness"""

    bl_idname = "SSH_PT_StitchLines"
    bl_label = "Stitch Lines"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        obj = stitch_line_ops.piece(context)
        if obj is None:
            draw_wrapped(
                layout, bpy.context, iface_("Select the cloth to stitch"), icon="INFO")
            return
        layout.label(text=obj.name, icon="MESH_DATA")
        note = status_notes.stitch_line_note(context.scene, obj)
        if note is not None:
            status_notes.draw_note(layout, note)
        column = layout.column(align=True)
        column.scale_y = 1.3
        column.operator("object.stitch_line_draw", text=iface_("Draw on the Cloth"), icon="GREASEPENCIL")
        row = layout.row(align=True)
        if selection.mode(context) == "EDIT_MESH":
            row.operator("object.stitch_line_from_selection", icon="EDGESEL")
        else:
            row.operator("object.stitch_line_from_curve", icon="CURVE_DATA")
        if not obj.ppf_stitch_lines:
            hint = layout.column(align=True)
            draw_wrapped(hint, bpy.context, iface_("Draw a line to add thread to the cloth."))
            draw_wrapped(
                hint, bpy.context, iface_("Or select edges in Edit Mode, or a curve."))
            return
        _draw_lines_list(context, layout, obj)


# --------------------------------------------------------------------------
# Viewport
# --------------------------------------------------------------------------


def _draw_path():
    """The path being drawn. The lines already made are drawn with the snaps
    and fold lines (``overlay_geometry/pins.py``), which keeps them built."""
    path = stitch_line_ops.drawing
    if not path or not path["points"]:
        return
    points = list(path["points"])
    marks = [tuple(p) for p in points]
    if path["cursor"] is not None:
        points.append(path["cursor"])
    if path["closed"] and len(points) > 2:
        points.append(points[0])
    pairs = [tuple(p) for a, b in zip(points, points[1:]) for p in (a, b)]
    white = (1.0, 1.0, 1.0, 1.0)
    gpu.state.depth_test_set("NONE")
    if pairs:
        shader = gpu.shader.from_builtin("POLYLINE_UNIFORM_COLOR")
        shader.uniform_float("viewportSize", gpu.state.viewport_get()[2:])
        shader.uniform_float("lineWidth", 3.0)
        shader.uniform_float("color", white)
        batch_for_shader(shader, "LINES", {"pos": pairs}).draw(shader)
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    gpu.state.point_size_set(8.0)
    shader.uniform_float("color", white)
    batch_for_shader(shader, "POINTS", {"pos": marks}).draw(shader)
    gpu.state.point_size_set(1.0)


_handle = None


def register():
    global _handle
    bpy.utils.register_class(OBJECT_UL_StitchLines)
    bpy.utils.register_class(VIEW3D_PT_StitchLines)
    if _handle is None and not bpy.app.background:
        _handle = bpy.types.SpaceView3D.draw_handler_add(_draw_path, (), "WINDOW", "POST_VIEW")


def unregister():
    global _handle
    if _handle is not None:
        bpy.types.SpaceView3D.draw_handler_remove(_handle, "WINDOW")
        _handle = None
    bpy.utils.unregister_class(VIEW3D_PT_StitchLines)
    bpy.utils.unregister_class(OBJECT_UL_StitchLines)
