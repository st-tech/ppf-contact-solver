# File: dynamics/material_map_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Add and remove operators for a group's spatial material maps.

import bpy  # pyright: ignore
from bpy.props import IntProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ...i18n.text import iface_

from ...core.availability import refuse_when_unavailable
from ...models.collection_utils import (
    safe_update_index,
    sort_keyframes_by_frame,
    validate_no_duplicate_frame,
)


def _group_from_slot(context, slot: int):
    """The group in `object_group_<slot>`, addressed by SLOT.

    A group's slot is not its `index`: the index numbers active groups
    consecutively for display, and the two diverge once any group is deleted.
    """
    root = context.scene.zozo_contact_solver
    return getattr(root, f"object_group_{slot}", None)


def _holds_only_hair(group) -> bool:
    """True when `group` holds objects and every one is a Hair Curves object."""
    from ...core.hair_curves import is_hair_curves
    from ...core.uuid_registry import get_object_by_uuid, object_index

    with object_index():
        objects = [
            get_object_by_uuid(assigned.uuid)
            for assigned in group.assigned_objects
            if assigned.uuid
        ]
    return bool(objects) and all(is_hair_curves(obj) for obj in objects)


# [node] material, vertex_attribute, weight_map
# [feature] op:object.ppf_add_material_map
class OBJECT_OT_AddMaterialMap(Operator):
    """Add a spatial material map to this group"""

    bl_idname = "object.ppf_add_material_map"
    bl_label = "Add Material Map"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddMaterialMap.slot
    slot: IntProperty(default=0, options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group = _group_from_slot(context, self.slot)
        if group is None:
            # [feature] msg:OBJECT_OT_AddMaterialMap.no_group_in_that_slot
            self.report({"ERROR"}, iface_("No group in that slot"))
            return {"CANCELLED"}
        entry = group.material_maps.add()
        if _holds_only_hair(group):
            # Hair Curves have no vertex groups, so the one source such a
            # group can read is a point attribute.
            entry.source_type = "ATTRIBUTE"
        group.material_maps_index = len(group.material_maps) - 1
        return {"FINISHED"}


# [node] material, vertex_attribute
# [feature] op:object.ppf_remove_material_map
@refuse_when_unavailable
class OBJECT_OT_RemoveMaterialMap(Operator):
    """Remove the selected spatial material map"""

    bl_idname = "object.ppf_remove_material_map"
    bl_label = "Remove Material Map"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemoveMaterialMap.slot
    slot: IntProperty(default=0, options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from .list_buttons import material_map_rows, some_row_acts

        return some_row_acts(context.scene, material_map_rows)

    def execute(self, context):
        group = _group_from_slot(context, self.slot)
        if group is None:
            # [feature] msg:OBJECT_OT_RemoveMaterialMap.no_group_in_that_slot
            self.report({"ERROR"}, iface_("No group in that slot"))
            return {"CANCELLED"}
        i = group.material_maps_index
        if not (0 <= i < len(group.material_maps)):
            # [feature] msg:OBJECT_OT_RemoveMaterialMap.no_material_map_selected
            self.report({"ERROR"}, iface_("No material map selected"))
            return {"CANCELLED"}
        group.material_maps.remove(i)
        # Keep the selection on a real row rather than one past the end, and on
        # row 0 rather than -1 once the last row is gone.
        group.material_maps_index = safe_update_index(i, len(group.material_maps))
        return {"FINISHED"}


def _selected_map(context, slot: int):
    """The selected map on the group in `slot`, or None."""
    group = _group_from_slot(context, slot)
    if group is None:
        return None
    i = group.material_maps_index
    if not (0 <= i < len(group.material_maps)):
        return None
    return group.material_maps[i]


# [node] material.map_samples, weight_map.samples
# [feature] op:object.ppf_add_material_map_sample
@refuse_when_unavailable
class OBJECT_OT_AddMaterialMapSample(Operator):
    """Add a later weight source to the selected material map"""

    bl_idname = "object.ppf_add_material_map_sample"
    bl_label = "Add Map Sample"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddMaterialMapSample.slot
    slot: IntProperty(default=0, options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # Reads the timeline's current frame, which a bake, a capture or
        # Render Animation is stepping.
        from .static_deform_ops import poll_timeline_idle

        return poll_timeline_idle(cls)

    def execute(self, context):
        entry = _selected_map(context, self.slot)
        if entry is None:
            # [feature] msg:OBJECT_OT_AddMaterialMapSample.no_material_map_selected
            self.report({"ERROR"}, iface_("No material map selected"))
            return {"CANCELLED"}
        # A sample at or before the start frame is refused at encode: the map's
        # own source already IS the weights at the start frame. Seeding the
        # playhead blindly makes the very first click author a row the encoder
        # will reject, so it is moved and reported instead.
        from ...core.encoder import resolve_start_frame
        from ...models.groups import get_addon_data
        start_frame = resolve_start_frame(get_addon_data(context.scene).state)
        frame = int(context.scene.frame_current)
        if frame <= start_frame:
            frame = start_frame + 1
            # [feature] msg:OBJECT_OT_AddMaterialMapSample.sample_placed_at_frame_the_map
            self.report(
                {"INFO"},
                iface_(
                    "Sample placed at frame {frame}: the map's own source is "
                    "already the weights at the start frame."
                ).format(frame=frame),
            )
        try:
            validate_no_duplicate_frame(entry.samples, frame, "Weight sample")
        except ValueError as exc:
            self.report({"WARNING"}, str(exc))
            return {"CANCELLED"}
        sample = entry.samples.add()
        sample.frame = frame
        sample.source_type = entry.source_type
        entry.samples_index = sort_keyframes_by_frame(entry.samples)
        return {"FINISHED"}


# [node] material.map_samples
# [feature] op:object.ppf_remove_material_map_sample
@refuse_when_unavailable
class OBJECT_OT_RemoveMaterialMapSample(Operator):
    """Remove the selected weight source from the material map"""

    bl_idname = "object.ppf_remove_material_map_sample"
    bl_label = "Remove Map Sample"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemoveMaterialMapSample.slot
    slot: IntProperty(default=0, options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from .list_buttons import material_map_sample_rows, some_row_acts

        return some_row_acts(context.scene, material_map_sample_rows)

    def execute(self, context):
        entry = _selected_map(context, self.slot)
        if entry is None:
            # [feature] msg:OBJECT_OT_RemoveMaterialMapSample.no_material_map_selected
            self.report({"ERROR"}, iface_("No material map selected"))
            return {"CANCELLED"}
        i = entry.samples_index
        if not (0 <= i < len(entry.samples)):
            # [feature] msg:OBJECT_OT_RemoveMaterialMapSample.no_map_sample_selected
            self.report({"ERROR"}, iface_("No map sample selected"))
            return {"CANCELLED"}
        entry.samples.remove(i)
        entry.samples_index = safe_update_index(i, len(entry.samples))
        return {"FINISHED"}


classes = (
    OBJECT_OT_AddMaterialMap,
    OBJECT_OT_RemoveMaterialMap,
    OBJECT_OT_AddMaterialMapSample,
    OBJECT_OT_RemoveMaterialMapSample,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
