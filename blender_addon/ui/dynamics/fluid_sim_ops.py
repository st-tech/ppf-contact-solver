# File: fluid_sim_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The buttons of the Fluid Simulator panel: add and remove a simulator, and
# add and remove the objects that blow air into the picked one.

import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ...core.availability import refuse_when_unavailable
from ...core.selection import selected_objects
from ...core.utils import redraw_all_areas
from ...i18n.text import iface_
from ...models import fluid_sims as model
from ...models.groups import get_addon_data, has_addon_data
from .list_buttons import can_remove
from .utils import unregister_classes


def _active_sim(context):
    if not has_addon_data(context.scene):
        return None
    return model.active_sim(get_addon_data(context.scene).state)


# [node] fluid_sim
# [feature] op:scene.fluid_sim_add
class SCENE_OT_FluidSimAdd(Operator):
    """Add a fluid simulator: air that pushes the objects and is pushed by them"""

    bl_idname = "scene.fluid_sim_add"
    bl_label = "Add Fluid Simulator"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        model.add_sim(get_addon_data(context.scene).state)
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] fluid_sim
# [feature] op:scene.fluid_sim_remove
@refuse_when_unavailable
class SCENE_OT_FluidSimRemove(Operator):
    """Remove the selected fluid simulator and its emitters. The emitters' objects stay in the scene"""

    bl_idname = "scene.fluid_sim_remove"
    bl_label = "Remove Fluid Simulator"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return _active_sim(context) is not None

    def execute(self, context):
        state = get_addon_data(context.scene).state
        sim = model.active_sim(state)
        name, left = sim.name, [g for g in model.influenced_groups(context.scene, sim)]
        model.remove_sim(state, state.fluid_sims_index)
        if left:
            # [feature] msg:SCENE_OT_FluidSimRemove.dynamics_group_s_still_name_the
            self.report({"WARNING"}, iface_(
                "{count} dynamics group(s) still name the simulator '{name}'. Pick another one "
                "there or clear it").format(count=len(left), name=name))
        redraw_all_areas(context)
        return {"FINISHED"}


def _selected_meshes(context):
    return [o for o in selected_objects(context) if o.type == "MESH"]


# [node] fluid_emitter
# [feature] op:scene.fluid_emitter_add
@refuse_when_unavailable
class SCENE_OT_FluidEmitterAdd(Operator):
    """Make the selected mesh objects blow air into the simulator"""

    bl_idname = "scene.fluid_emitter_add"
    bl_label = "Add Selected as Emitters"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if _active_sim(context) is None:
            return False
        if not _selected_meshes(context):
            cls.poll_message_set(iface_(
                "Select a closed mesh object that is not in a dynamics group"))
            return False
        return True

    def execute(self, context):
        sim = _active_sim(context)
        added = 0
        facts = model.SceneFacts(context.scene)
        for obj in _selected_meshes(context):
            try:
                model.add_emitter(context.scene, sim, obj, facts)
                added += 1
            except ValueError as why:
                self.report({"ERROR"}, str(why))
        redraw_all_areas(context)
        return {"FINISHED"} if added else {"CANCELLED"}


# [node] fluid_emitter
# [feature] op:scene.fluid_emitter_remove
@refuse_when_unavailable
class SCENE_OT_FluidEmitterRemove(Operator):
    """Stop the selected object from blowing air. The object stays in the scene"""

    bl_idname = "scene.fluid_emitter_remove"
    bl_label = "Remove Emitter"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        sim = _active_sim(context)
        return sim is not None and can_remove(sim.emitters, sim.emitters_index)

    def execute(self, context):
        sim = _active_sim(context)
        model.remove_emitter(sim, sim.emitters_index)
        redraw_all_areas(context)
        return {"FINISHED"}


_classes = (
    SCENE_OT_FluidSimAdd,
    SCENE_OT_FluidSimRemove,
    SCENE_OT_FluidEmitterAdd,
    SCENE_OT_FluidEmitterRemove,
)


def register():
    for cls in _classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(_classes)
