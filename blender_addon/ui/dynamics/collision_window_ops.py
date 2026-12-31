# File: collision_window_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ...core.availability import refuse_when_unavailable
from ...i18n.text import iface_

from ...core.utils import redraw_all_areas
from ...core.uuid_registry import with_object_index
from ...models.collection_utils import safe_update_index
from ...models.defaults import MAX_COLLISION_WINDOWS
from .utils import get_assigned_by_selection_uuid, get_group_from_index


def _get_selected_assigned(group):
    return get_assigned_by_selection_uuid(group, "collision_window_object_selection")


# [node] collision_window
# [feature] op:object.add_collision_window
class OBJECT_OT_AddCollisionWindow(Operator):
    """Add a collision active window"""

    bl_idname = "object.add_collision_window"
    bl_label = "Add"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddCollisionWindow.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_AddCollisionWindow.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_AddCollisionWindow.no_object_selected
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        if len(assigned.collision_windows) >= MAX_COLLISION_WINDOWS:
            # [feature] msg:OBJECT_OT_AddCollisionWindow.maximum_collision_windows_per_object
            self.report({"ERROR"}, iface_("Maximum {count} collision windows per object").format(count=MAX_COLLISION_WINDOWS))
            return {"CANCELLED"}

        item = assigned.collision_windows.add()
        item.frame_start = 1
        item.frame_end = 60
        from ...core.encoder import seed_window_at_start
        from ...models.groups import get_addon_data
        seed_window_at_start(item, get_addon_data(context.scene).state)
        # Select the newly added window. Window order does not matter: the
        # encoder emits (start, end) pairs in storage order and the solver
        # treats them as an unordered set (active if the time falls in ANY
        # window).
        new_idx = len(assigned.collision_windows) - 1
        assigned.collision_windows_index = new_idx

        redraw_all_areas(context)
        return {"FINISHED"}


# [node] collision_window
# [feature] op:object.remove_collision_window
@refuse_when_unavailable
class OBJECT_OT_RemoveCollisionWindow(Operator):
    """Remove the selected collision window"""

    bl_idname = "object.remove_collision_window"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemoveCollisionWindow.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    # Each group's pulldown lists the file's objects when it is read: in one
    # ``object_index`` block the reads share one walk.
    @classmethod
    @with_object_index
    def poll(cls, context):
        from .list_buttons import collision_window_rows, some_row_acts

        return some_row_acts(context.scene, collision_window_rows)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_RemoveCollisionWindow.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_RemoveCollisionWindow.no_object_selected
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        idx = assigned.collision_windows_index
        if 0 <= idx < len(assigned.collision_windows):
            assigned.collision_windows.remove(idx)
            assigned.collision_windows_index = safe_update_index(
                idx, len(assigned.collision_windows)
            )

        redraw_all_areas(context)
        return {"FINISHED"}


classes = (
    OBJECT_OT_AddCollisionWindow,
    OBJECT_OT_RemoveCollisionWindow,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
