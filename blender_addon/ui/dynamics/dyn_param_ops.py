# File: dyn_param_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ...core.availability import refuse_when_unavailable
from ...models.enum_props import EnumProperty
from ...i18n.text import iface_

from ...models.groups import get_addon_data
from ...core.scene_schedule import PARAM_FIELDS, key_frames
from ...core.utils import redraw_all_areas


DYN_PARAM_ITEMS = [
    ("GRAVITY", "Gravity", "Dynamic gravity"),
    ("WIND", "Wind", "Dynamic wind"),
    ("AIR_DENSITY", "Air Drag", "Dynamic air drag"),
    ("AIR_FRICTION", "Air Friction", "Dynamic air friction"),
    ("VERTEX_AIR_DAMP", "Vertex Air Damping", "Dynamic vertex air damping"),
    ("STEP_SIZE", "Step Size", "Dynamic step size"),
]


def _run(operator, context, tool: str, **arguments):
    """Run the dynamic parameter tool *tool*, which writes the timeline, and
    report its refusal."""
    from ...mcp.handlers import dyn_params
    from ...ops.api.solver import _handler_result

    try:
        _handler_result(getattr(dyn_params, tool), **arguments)
    except ValueError as error:
        operator.report({"ERROR"}, str(error))
        return {"CANCELLED"}
    redraw_all_areas(context)
    return {"FINISHED"}


def _named_type(operator) -> str | None:
    """The parameter the caller named. These operators have no row to act
    on, and the enum's first item is nobody's choice."""
    if operator.properties.is_property_set("param_type"):
        return operator.param_type
    # [feature] msg:_named_type.pass_param_type
    operator.report({"ERROR"}, iface_("Pass param_type"))
    return None


# [node] dynamic_parameter
# [feature] op:scene.add_dyn_param
class SCENE_OT_AddDynParam(Operator):
    """Key a dynamic scene parameter's current value at the Starting Frame"""

    bl_idname = "scene.add_dyn_param"
    bl_label = "Add Dynamic Parameter"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_AddDynParam.param_type
    param_type: EnumProperty(items=DYN_PARAM_ITEMS)  # pyright: ignore

    def execute(self, context):
        param_type = _named_type(self)
        if param_type is None:
            return {"CANCELLED"}
        if key_frames(context.scene, param_type):
            self.report({"WARNING"}, iface_("{param_type} already added").format(param_type=param_type))
            return {"CANCELLED"}
        return _run(self, context, "add_dynamic_param", param_type=param_type)


# [node] dynamic_parameter
# [feature] op:scene.remove_dyn_param
class SCENE_OT_RemoveDynParam(Operator):
    """Remove every keyframe of a dynamic scene parameter"""

    bl_idname = "scene.remove_dyn_param"
    bl_label = "Remove Dynamic Parameter"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_RemoveDynParam.param_type
    param_type: EnumProperty(items=DYN_PARAM_ITEMS)  # pyright: ignore

    def execute(self, context):
        param_type = _named_type(self)
        if param_type is None:
            return {"CANCELLED"}
        return _run(self, context, "remove_dynamic_param", param_type=param_type)


# [node] dynamic_parameter, keyframes
# [feature] op:scene.add_dyn_param_keyframe
@refuse_when_unavailable
class SCENE_OT_AddDynParamKeyframe(Operator):
    """Key a dynamic scene parameter's current value at the current frame"""

    bl_idname = "scene.add_dyn_param_keyframe"
    bl_label = "Add Keyframe"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_AddDynParamKeyframe.param_type
    param_type: EnumProperty(items=DYN_PARAM_ITEMS)  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # Reads the timeline's current frame, which a bake, a capture or
        # Render Animation is stepping.
        from .static_deform_ops import poll_timeline_idle

        return poll_timeline_idle(cls)

    def execute(self, context):
        param_type = _named_type(self)
        if param_type is None:
            return {"CANCELLED"}
        frame = context.scene.frame_current
        if frame in key_frames(context.scene, param_type):
            # [feature] msg:SCENE_OT_AddDynParamKeyframe.keyframe_at_frame_already_exists
            self.report({"WARNING"}, iface_("Keyframe at frame {frame} already exists").format(frame=frame))
            return {"CANCELLED"}
        state = get_addon_data(context.scene).state
        values = {}
        for prop, field in PARAM_FIELDS[param_type]:
            value = getattr(state, prop)
            values[field] = value if isinstance(value, float) else list(value)
        return _run(self, context, "add_dynamic_param_keyframe",
                    param_type=param_type, frame=frame, **values)


# [node] dynamic_parameter, keyframes
# [feature] op:scene.remove_dyn_param_keyframe
@refuse_when_unavailable
class SCENE_OT_RemoveDynParamKeyframe(Operator):
    """Remove the keyframe at the current frame (never the initial one)"""

    bl_idname = "scene.remove_dyn_param_keyframe"
    bl_label = "Remove Keyframe"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:SCENE_OT_RemoveDynParamKeyframe.param_type
    param_type: EnumProperty(items=DYN_PARAM_ITEMS)  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # Reads the timeline's current frame, as Add Keyframe does.
        from .static_deform_ops import poll_timeline_idle

        return poll_timeline_idle(cls)

    def execute(self, context):
        param_type = _named_type(self)
        if param_type is None:
            return {"CANCELLED"}
        frame = context.scene.frame_current
        frames = key_frames(context.scene, param_type)
        if frames and frame == frames[0]:
            # [feature] msg:SCENE_OT_RemoveDynParamKeyframe.cannot_remove_the_initial_keyframe
            self.report({"WARNING"}, iface_("Cannot remove the initial keyframe"))
            return {"CANCELLED"}
        return _run(self, context, "remove_dynamic_param_keyframe",
                    param_type=param_type, frame=frame)


classes = (
    SCENE_OT_AddDynParam,
    SCENE_OT_RemoveDynParam,
    SCENE_OT_AddDynParamKeyframe,
    SCENE_OT_RemoveDynParamKeyframe,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
