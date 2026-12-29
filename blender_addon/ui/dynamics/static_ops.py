# File: static_ops.py
# License: GPL-3.0-or-later
#
# Add/remove/reorder operators for UI-assigned static ops on moving
# static objects. Mirrors the pin-op pattern: ops live on the
# AssignedObject currently selected in the assigned-objects UIList.

import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ...core.availability import refuse_when_unavailable

from ...models.enum_props import EnumProperty
from ...i18n.text import iface_

from ...core.pc2 import has_static_deform_animation
from ...core.utils import has_transform_fcurves, redraw_all_areas
from ...models.collection_utils import safe_update_index
from ...models.groups import invalidate_overlays
from .utils import get_group_from_index


def _get_selected_assigned(group):
    """Return the AssignedObject at group.assigned_objects_index, or None."""
    idx = group.assigned_objects_index
    if 0 <= idx < len(group.assigned_objects):
        return group.assigned_objects[idx]
    return None


# [node] static_operation
# [feature] op:object.add_static_op
class OBJECT_OT_AddStaticOp(Operator):
    """Add a move/spin/scale op to the selected static object"""

    bl_idname = "object.add_static_op"
    bl_label = "Add Static Op"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddStaticOp.group_index
    group_index: bpy.props.IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_AddStaticOp.op_type
    op_type: EnumProperty(
        items=[
            ("MOVE_BY", "Move By", "Translate by a delta over a time range"),
            ("SPIN", "Spin", "Rotate around an axis over a time range"),
            ("SCALE", "Scale", "Scale from a center over a time range"),
        ],
    )  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None or group.object_type != "STATIC":
            return {"CANCELLED"}
        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_AddStaticOp.no_assigned_object_selected
            self.report({"ERROR"}, iface_("No assigned object selected"))
            return {"CANCELLED"}

        from ...core.uuid_registry import get_object_by_uuid
        obj = get_object_by_uuid(assigned.uuid) if assigned.uuid else None
        if has_static_deform_animation(obj):
            # [feature] msg:OBJECT_OT_AddStaticOp.object_has_a_deformation_cache_ops
            self.report(
                {"WARNING"},
                iface_("Object has a deformation cache — ops will be ignored at simulate time"),
            )
        elif obj is not None and has_transform_fcurves(obj):
            # UI and warning label tell the user the op will be ignored;
            # allow adding so the data survives removing the fcurves.
            # [feature] msg:OBJECT_OT_AddStaticOp.object_has_blender_keyframes_ops_will
            self.report(
                {"WARNING"},
                iface_("Object has Blender keyframes — ops will be ignored at simulate time"),
            )

        op = assigned.static_ops.add()
        op.op_type = self.op_type
        from ...core.encoder import seed_window_at_start
        from ...models.groups import get_addon_data
        seed_window_at_start(op, get_addon_data(context.scene).state)
        assigned.static_ops.move(len(assigned.static_ops) - 1, 0)
        assigned.static_ops_index = 0
        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] static_operation
# [feature] op:object.remove_static_op
@refuse_when_unavailable
class OBJECT_OT_RemoveStaticOp(Operator):
    """Remove the selected static op"""

    bl_idname = "object.remove_static_op"
    bl_label = "Remove Static Op"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemoveStaticOp.group_index
    group_index: bpy.props.IntProperty(options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from .list_buttons import static_op_rows, some_row_acts

        return some_row_acts(context.scene, static_op_rows)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        assigned = _get_selected_assigned(group)
        if assigned is None:
            return {"CANCELLED"}
        idx = assigned.static_ops_index
        if idx < 0 or idx >= len(assigned.static_ops):
            return {"CANCELLED"}
        assigned.static_ops.remove(idx)
        assigned.static_ops_index = safe_update_index(idx, len(assigned.static_ops))
        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] group.settings
# [feature] op:object.move_static_op
@refuse_when_unavailable
class OBJECT_OT_MoveStaticOp(Operator):
    """Reorder the selected static op"""

    bl_idname = "object.move_static_op"
    bl_label = "Move Static Op"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_MoveStaticOp.group_index
    group_index: bpy.props.IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_MoveStaticOp.direction
    direction: bpy.props.IntProperty()  # pyright: ignore  # -1 up, +1 down

    @classmethod
    def poll(cls, context):
        from .list_buttons import static_op_rows, some_row_acts

        return some_row_acts(context.scene, static_op_rows, move=True)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return {"CANCELLED"}
        assigned = _get_selected_assigned(group)
        if assigned is None:
            return {"CANCELLED"}
        idx = assigned.static_ops_index
        new_idx = idx + self.direction
        if idx < 0 or idx >= len(assigned.static_ops):
            return {"CANCELLED"}
        if new_idx < 0 or new_idx >= len(assigned.static_ops):
            return {"CANCELLED"}
        assigned.static_ops.move(idx, new_idx)
        assigned.static_ops_index = new_idx
        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


classes = (
    OBJECT_OT_AddStaticOp,
    OBJECT_OT_RemoveStaticOp,
    OBJECT_OT_MoveStaticOp,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
