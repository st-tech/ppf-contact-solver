# File: geometry_ref_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Operators backing the per-object "bending reference rest angle" UI in
# the SHELL material panel. The picker sets a reference object (a
# topological copy of a shell whose vertices were moved, e.g. by a
# modifier or geometry nodes) for the object currently focused in the
# group's reference-object pulldown; the clear operator removes it. The
# picked reference is validated against the source object's topology at
# pick time (and re-validated at encode time) so a deviating mesh is
# rejected early with a clear message.

import bpy  # pyright: ignore
from ..i18n.text import iface_, tip_
from bpy.props import IntProperty, StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..ui.dynamics.utils import get_assigned_by_selection_uuid, get_group_from_index
from ..core.availability import refuse_when_unavailable
from ..core.selection import active_object


# The object types a bending reference can be: the types validate_bend_reference
# compares (a mesh, and the curve of a curve rod).
BEND_REFERENCE_TYPES = frozenset({"MESH", "CURVE"})


def _resolve_target_assigned(self, context):
    """Return ``(group, assigned)`` for the focused reference object or
    ``(None, None)`` after reporting a warning."""
    group = get_group_from_index(context.scene, self.group_index)
    if group is None:
        # [feature] msg:_resolve_target_assigned.object_group_not_found
        self.report({"WARNING"}, iface_("Object group not found."))
        return None, None
    # Prefer the explicit operator argument; fall back to the pulldown.
    if self.object_uuid:
        assigned = None
        for a in group.assigned_objects:
            if a.uuid == self.object_uuid:
                assigned = a
                break
    else:
        assigned = get_assigned_by_selection_uuid(group, "bend_ref_object_selection")
    if assigned is None:
        # [feature] msg:_resolve_target_assigned.select_a_shell_object_in_the
        self.report(
            {"WARNING"}, iface_("Select a shell object in the pulldown first.")
        )
        return None, None
    return group, assigned


# [node] bend_reference
# [feature] op:object.pick_bend_reference
@refuse_when_unavailable
class OBJECT_OT_PickBendReference(Operator):
    """Set the reference object (from the active selection) used to compute
    this object's bending rest angle. The reference must be a topological
    copy whose vertices were moved (modifiers / geometry nodes are
    evaluated)."""

    bl_idname = "object.pick_bend_reference"
    bl_label = "Pick Reference Object"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_PickBendReference.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_PickBendReference.object_uuid
    object_uuid: StringProperty(options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # A mesh is the reference of a SHELL or a mesh rod, a curve that of a
        # curve rod, which set_bend_reference takes and validate_bend_reference
        # compares by sampling. The button must offer what the tool takes; a
        # reference of the wrong type for the focused object is refused by
        # name in execute.
        obj = active_object(context)
        return obj is not None and obj.type in BEND_REFERENCE_TYPES

    def execute(self, context):
        from ..core.uuid_registry import get_object_by_uuid, get_or_create_object_uuid
        from ..core.utils import validate_bend_reference

        group, assigned = _resolve_target_assigned(self, context)
        if assigned is None:
            return {"CANCELLED"}

        source_obj = get_object_by_uuid(assigned.uuid)
        if source_obj is None:
            # [feature] msg:OBJECT_OT_PickBendReference.source_object_could_not_be_resolved
            self.report({"WARNING"}, iface_("Source object could not be resolved."))
            return {"CANCELLED"}

        ref_obj = active_object(context)
        # Checked before the reference is given an identifier, so a refused
        # pick leaves it as it was.
        ok, msg = validate_bend_reference(
            source_obj, ref_obj, context, group.object_type
        )
        if not ok:
            self.report({"ERROR"}, msg)
            return {"CANCELLED"}

        ref_uuid = get_or_create_object_uuid(ref_obj)
        if not ref_uuid:
            # [feature] msg:OBJECT_OT_PickBendReference.is_not_writable_library_linked
            self.report(
                {"WARNING"},
                iface_("'{name}' is not writable (library-linked).").format(
                    name=ref_obj.name
                ),
            )
            return {"CANCELLED"}

        assigned.bend_ref_uuid = ref_uuid
        assigned.bend_ref_name = ref_obj.name
        # [feature] msg:OBJECT_OT_PickBendReference.reference_rest_angle_for_set_to
        self.report(
            {"INFO"},
            iface_("Reference rest angle for '{source}' set to '{name}'.").format(
                source=source_obj.name, name=ref_obj.name
            ),
        )
        return {"FINISHED"}


# [node] bend_reference
# [feature] op:object.clear_bend_reference
class OBJECT_OT_ClearBendReference(Operator):
    """Clear the bending reference object for the focused object."""

    bl_idname = "object.clear_bend_reference"
    bl_label = "Clear Reference Object"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_ClearBendReference.group_index
    group_index: IntProperty(options={"HIDDEN"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_ClearBendReference.object_uuid
    object_uuid: StringProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        _group, assigned = _resolve_target_assigned(self, context)
        if assigned is None:
            return {"CANCELLED"}
        assigned.bend_ref_uuid = ""
        assigned.bend_ref_name = ""
        # [feature] msg:OBJECT_OT_ClearBendReference.reference_rest_angle_cleared
        self.report({"INFO"}, iface_("Reference rest angle cleared."))
        return {"FINISHED"}


classes = (
    OBJECT_OT_PickBendReference,
    OBJECT_OT_ClearBendReference,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
