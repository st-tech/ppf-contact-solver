# File: velocity_keyframe_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore
from bpy.props import BoolProperty, PointerProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ...i18n.text import iface_

from ...core.param_introspect import copy_scalar_props
from ...core.utils import redraw_all_areas
from ...core.uuid_registry import with_object_index
from ...models.collection_utils import safe_update_index, sort_keyframes_by_frame
from ...models.groups import invalidate_overlays, unsent_spin_refusal
from .utils import get_assigned_by_selection_uuid, get_group_from_index
from ...core.availability import refuse_when_unavailable

# VelocityKeyframe.preview is a per-keyframe viewport toggle, not
# simulation state — don't shuttle it across objects.
_VELOCITY_KF_CLIPBOARD_EXCLUDE = frozenset({"preview", "from_graph"})


def _copy_velocity_keyframes_collection(src_kfs, dst_kfs):
    """Replace *dst_kfs* with a scalar-wise copy of *src_kfs*."""
    dst_kfs.clear()
    for src_kf in src_kfs:
        new_kf = dst_kfs.add()
        copy_scalar_props(src_kf, new_kf, exclude=_VELOCITY_KF_CLIPBOARD_EXCLUDE)


def clipboard_spin_refusal(group, clipboard_kfs):
    """Why *clipboard_kfs* cannot be pasted onto an object of *group*, or None.

    A keyframe spins when its angular overwrite is on with a speed; on a type
    that is sent no spin it would be stored, listed and never solved, and
    pasting the rest without it would be a different motion from the one
    copied.
    """
    refusal = unsent_spin_refusal(group)
    spinning = sorted(
        kf.frame for kf in clipboard_kfs
        if kf.enable_angular and kf.angular_speed != 0.0
    )
    if refusal is None or not spinning:
        return None
    frames = ", ".join(str(frame) for frame in spinning)
    return iface_(
        "{refusal} The copied keyframes spin at frame(s) {frames}; turn the "
        "spin off on the source and copy again. Nothing was pasted."
    ).format(refusal=refusal, frames=frames)


def _get_selected_assigned(group):
    return get_assigned_by_selection_uuid(group, "velocity_object_selection")


# [node] velocity
# [feature] op:object.add_velocity_keyframe
@refuse_when_unavailable
class OBJECT_OT_AddVelocityKeyframe(Operator):
    """Add a velocity keyframe at the current frame"""

    bl_idname = "object.add_velocity_keyframe"
    bl_label = "Add"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_AddVelocityKeyframe.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # Reads the timeline's current frame, which a bake, a capture or
        # Render Animation is stepping.
        from .static_deform_ops import poll_timeline_idle

        return poll_timeline_idle(cls)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_AddVelocityKeyframe.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_AddVelocityKeyframe.no_object_selected
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        frame = max(1, context.scene.frame_current)

        for kf in assigned.velocity_keyframes:
            if kf.frame == frame:
                # [feature] msg:OBJECT_OT_AddVelocityKeyframe.frame_already_has_a_keyframe
                self.report({"WARNING"}, iface_("Frame {frame} already has a keyframe").format(frame=frame))
                return {"CANCELLED"}

        item = assigned.velocity_keyframes.add()
        item.frame = frame
        assigned.velocity_keyframes_index = sort_keyframes_by_frame(
            assigned.velocity_keyframes
        )

        redraw_all_areas(context)
        return {"FINISHED"}


# [node] velocity
# [feature] op:object.remove_velocity_keyframe
@refuse_when_unavailable
class OBJECT_OT_RemoveVelocityKeyframe(Operator):
    """Remove the selected velocity keyframe"""

    bl_idname = "object.remove_velocity_keyframe"
    bl_label = "Remove"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RemoveVelocityKeyframe.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    # Each group's pulldown lists the file's objects when it is read: in one
    # ``object_index`` block the reads share one walk.
    @classmethod
    @with_object_index
    def poll(cls, context):
        from .list_buttons import velocity_rows, some_row_acts

        return some_row_acts(context.scene, velocity_rows)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_RemoveVelocityKeyframe.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_RemoveVelocityKeyframe.no_object_selected
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        idx = assigned.velocity_keyframes_index
        if 0 <= idx < len(assigned.velocity_keyframes):
            assigned.velocity_keyframes.remove(idx)
            assigned.velocity_keyframes_index = safe_update_index(
                idx, len(assigned.velocity_keyframes)
            )

        invalidate_overlays()
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.copy_velocity_keyframes
# [feature] op:object.copy_velocity_keyframes
class OBJECT_OT_CopyVelocityKeyframes(Operator):
    """Copy velocity keyframes of the selected object to clipboard"""

    bl_idname = "object.copy_velocity_keyframes"
    bl_label = "Copy Velocity Keyframes"

    # [feature] prop:OBJECT_OT_CopyVelocityKeyframes.group_index
    group_index: bpy.props.IntProperty(options={"HIDDEN"})  # pyright: ignore

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_CopyVelocityKeyframes.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_CopyVelocityKeyframes.no_object_selected
            self.report({"WARNING"}, iface_("No object selected"))
            return {"CANCELLED"}
        # The panel greys Copy on an object with none. An empty clipboard
        # would make the next paste remove every keyframe of its target.
        if not len(assigned.velocity_keyframes):
            # [feature] msg:OBJECT_OT_CopyVelocityKeyframes.no_velocity_keyframe_to_copy
            self.report({"ERROR"}, iface_("No velocity keyframe to copy"))
            return {"CANCELLED"}

        wm = context.window_manager
        _copy_velocity_keyframes_collection(
            assigned.velocity_keyframes,
            wm.velocity_keyframes_clipboard.velocity_keyframes,
        )
        wm.velocity_keyframes_clipboard_valid = True
        # [feature] msg:OBJECT_OT_CopyVelocityKeyframes.copied_velocity_keyframe_s
        self.report(
            {"INFO"}, iface_("Copied {count} velocity keyframe(s)").format(count=len(assigned.velocity_keyframes))
        )
        return {"FINISHED"}


# [node] action.paste_velocity_keyframes
# [feature] op:object.paste_velocity_keyframes
@refuse_when_unavailable
class OBJECT_OT_PasteVelocityKeyframes(Operator):
    """Paste velocity keyframes from clipboard, replacing existing ones"""

    bl_idname = "object.paste_velocity_keyframes"
    bl_label = "Paste Velocity Keyframes"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_PasteVelocityKeyframes.group_index
    group_index: bpy.props.IntProperty(options={"HIDDEN"})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return getattr(context.window_manager, "velocity_keyframes_clipboard_valid", False)

    def execute(self, context):
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_PasteVelocityKeyframes.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        assigned = _get_selected_assigned(group)
        if assigned is None:
            # [feature] msg:OBJECT_OT_PasteVelocityKeyframes.no_object_selected
            self.report({"WARNING"}, iface_("No object selected"))
            return {"CANCELLED"}

        wm = context.window_manager
        refusal = clipboard_spin_refusal(
            group, wm.velocity_keyframes_clipboard.velocity_keyframes
        )
        if refusal is not None:
            self.report({"ERROR"}, refusal)
            return {"CANCELLED"}
        _copy_velocity_keyframes_collection(
            wm.velocity_keyframes_clipboard.velocity_keyframes,
            assigned.velocity_keyframes,
        )
        assigned.velocity_keyframes_index = sort_keyframes_by_frame(
            assigned.velocity_keyframes
        )
        invalidate_overlays()
        redraw_all_areas(context)
        # [feature] msg:OBJECT_OT_PasteVelocityKeyframes.pasted_velocity_keyframe_s
        self.report(
            {"INFO"}, iface_("Pasted {count} velocity keyframe(s)").format(count=len(assigned.velocity_keyframes))
        )
        return {"FINISHED"}


classes = (
    OBJECT_OT_AddVelocityKeyframe,
    OBJECT_OT_RemoveVelocityKeyframe,
    OBJECT_OT_CopyVelocityKeyframes,
    OBJECT_OT_PasteVelocityKeyframes,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    # Clipboard is a PointerProperty to AssignedObject so we reuse the
    # existing VelocityKeyframe schema — any future VelocityKeyframe
    # field flows through copy/paste via bl_rna introspection.
    from ..state_types import AssignedObject
    bpy.types.WindowManager.velocity_keyframes_clipboard = PointerProperty(type=AssignedObject)
    bpy.types.WindowManager.velocity_keyframes_clipboard_valid = BoolProperty(default=False)


def unregister():
    for attr in (
        "velocity_keyframes_clipboard",
        "velocity_keyframes_clipboard_valid",
    ):
        if hasattr(bpy.types.WindowManager, attr):
            delattr(bpy.types.WindowManager, attr)
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
