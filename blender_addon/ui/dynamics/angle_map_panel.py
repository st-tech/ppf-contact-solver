# File: angle_map_panel.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Rest Angle Maps panel of the active mesh. It reads from top to bottom as
# the task goes: add a map, pick it, shape it, bring it in over time.

import bpy  # pyright: ignore

from bpy.types import Panel, UIList  # pyright: ignore

from ...core.utils import get_category_name
from ...i18n.text import iface_
from ...mesh_ops import angle_map_ops, stitch_line_ops
from . import status_notes
from .force_field_status import draw_wrapped


# [feature] list:OBJECT_UL_RestAngleMaps
class OBJECT_UL_RestAngleMaps(UIList):
    def draw_item(self, context, layout, data, item, icon, active_data, active_property):
        row = layout.row(align=True)
        row.enabled = item.id_data.mode != "EDIT"
        row.prop(item, "enabled", text="")
        row.prop(item, "name", text="", emboss=False)
        row.prop(item, "strength", text="", emboss=False)


def _draw_map(layout, obj, item, k):
    """The settings of the picked map."""
    box = layout.box()
    if obj.mode == "EDIT":
        # Undo in Edit Mode would not take a change of these back.
        draw_wrapped(box, bpy.context, iface_("Leave Edit Mode to change these."), icon="INFO")
        box = box.column()
        box.enabled = False
    column = box.column()
    column.use_property_split = True
    column.use_property_decorate = False
    column.prop(item, "source_type")
    if item.source_type == "RANDOM":
        column.prop(item, "height")
        column.prop(item, "size")
        row = column.row(align=True)
        row.prop(item, "seed")
        row.operator("object.angle_map_new_seed", text="", icon="FILE_REFRESH").index = k
        column.prop(item, "elongation")
        if item.elongation > 1.0:
            column.prop(item, "direction")
    elif item.source_type == "VERTEX_GROUP":
        column.prop_search(item, "source_name", obj, "vertex_groups", text=iface_("Vertex Group"))
        column.prop(item, "height")
    else:
        column.prop_search(item, "source_name", obj.data, "attributes", text=iface_("Attribute"))
    column.prop_search(item, "mask", obj, "vertex_groups")
    column.prop(item, "keep_folds")
    timed = box.column()
    timed.use_property_split = True
    timed.prop(item, "strength", slider=True)
    if not angle_map_ops.has_keys(obj, k):
        timed.operator("object.angle_map_ease_in", icon="IPO_EASE_IN").index = k
        draw_wrapped(
            timed, bpy.context, iface_("Eased in, the cloth does not swing at the start."))


# [feature] panel:SSH_PT_RestAngleMaps
class VIEW3D_PT_RestAngleMaps(Panel):
    """Angles added to the rest shape of a shell, so that it starts wrinkled"""

    bl_idname = "SSH_PT_RestAngleMaps"
    bl_label = "Rest Angle Maps"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = get_category_name()
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        obj = stitch_line_ops.piece(context)
        if obj is None:
            draw_wrapped(
                layout, bpy.context, iface_("Select the cloth to wrinkle"), icon="INFO")
            return
        layout.label(text=obj.name, icon="MESH_DATA")
        note = status_notes.angle_map_note(context.scene, obj)
        if note is not None:
            status_notes.draw_note(layout, note)
        column = layout.column(align=True)
        column.scale_y = 1.3
        column.operator("object.angle_map_add", text=iface_("Add Random Wrinkles"),
                        icon="RNDCURVE").source_type = "RANDOM"
        column.operator("object.angle_map_add", text=iface_("Add From Vertex Group"),
                        icon="GROUP_VERTEX").source_type = "VERTEX_GROUP"
        if not obj.ppf_angle_maps:
            hint = layout.column(align=True)
            draw_wrapped(
                hint, bpy.context, iface_("A map lets the cloth rest wrinkled, not flat."))
            draw_wrapped(
                hint, bpy.context, iface_("Several maps add up. Key Strength to animate."))
            return
        row = layout.row()
        row.template_list("OBJECT_UL_RestAngleMaps", "", obj, "ppf_angle_maps",
                          obj, "ppf_angle_maps_index", rows=3)
        k = max(0, min(obj.ppf_angle_maps_index, len(obj.ppf_angle_maps) - 1))
        row.operator("object.angle_map_remove", text="", icon="REMOVE").index = k
        _draw_map(layout, obj, obj.ppf_angle_maps[k], k)


_CLASSES = (OBJECT_UL_RestAngleMaps, VIEW3D_PT_RestAngleMaps)


def register():
    for cls in _CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(_CLASSES):
        bpy.utils.unregister_class(cls)
