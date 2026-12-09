# File: scenarios/bl_recapture_all_pins_after_edit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Re-capture All Deformations captures the pins the list holds when its pin
# phase starts, even when the pin list was edited while the static colliders
# were being captured.
#
# Background: the operator runs the static-collider captures first, over many
# timer ticks with the panel live, then the pin captures. It took the pins as
# rows of each group's pin list when it was clicked and read those rows when
# the pin phase began, so a pin moved in between made it capture whatever pin
# then sat in a row: a pin it had left out (here one with a torque, which a
# capture refuses) and not the one moved.
#
#   A. pin_phase_follows_moved_pin: a deforming static collider, and a cloth
#      with pins A, T (torque) and B. The operator is started, and B is moved
#      above T while the static phase runs. Afterwards A and B are captured,
#      T is not, and nothing was reported refused.
#
# Pure UI scenario: no server, no solver, no transfer. The operator's own
# execute and modal run with a stand-in for the window manager, which the
# rig cannot pump timer events through.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
from types import SimpleNamespace
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def deformer(name, offset):
    ng = bpy.data.node_groups.new(name, "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT",
                            socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT",
                            socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    sp.inputs["Offset"].default_value = offset
    ng.links.new(gin.outputs[0], sp.inputs["Geometry"])
    ng.links.new(sp.outputs["Geometry"], gout.inputs[0])
    return ng


class _WindowManager:
    def event_timer_add(self, step, window=None):
        return object()

    def event_timer_remove(self, timer):
        pass

    def modal_handler_add(self, op):
        pass


class _Context:
    window_manager = _WindowManager()
    # A button's context has a window; the stand-in manager has no list of them.
    window = object()
    screen = SimpleNamespace(areas=[])

    def __getattr__(self, name):
        return getattr(bpy.context, name)


try:
    solver_mod = __import__(pkg + ".ui.solver",
                            fromlist=["SOLVER_OT_RecaptureAllDeformations"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_group_slot_index"])
    Recap = solver_mod.SOLVER_OT_RecaptureAllDeformations
    scene = bpy.context.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 3
    scene.frame_set(1)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    collider = bpy.context.active_object
    collider.name = "RecapEditCollider"
    collider.modifiers.new("Deform", "NODES").node_group = deformer(
        "_recap_edit_static", (0.0, 0.0, 0.3))
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(3.0, 0.0, 0.0))
    cloth_obj = bpy.context.active_object
    cloth_obj.name = "RecapEditCloth"
    cloth_obj.modifiers.new("Deform", "NODES").node_group = deformer(
        "_recap_edit_cloth", (0.0, 0.0, 0.5))
    for name, index in (("PinA", 0), ("PinT", 1), ("PinB", 2)):
        cloth_obj.vertex_groups.new(name=name).add([index], 1.0, "REPLACE")
    bpy.context.view_layer.update()

    solver_api.create_group("RecapEditStatic", "STATIC").add(collider.name)
    cloth = solver_api.create_group("RecapEditShell", "SHELL")
    cloth.add(cloth_obj.name)
    cloth.create_pin(cloth_obj.name, "PinA")
    cloth.create_pin(cloth_obj.name, "PinT").torque(1.0)
    cloth.create_pin(cloth_obj.name, "PinB")
    gi = groups_mod.get_group_slot_index(scene, cloth.uuid)
    group = getattr(groups_mod.get_addon_data(scene), f"object_group_{gi}")

    def captured():
        out = {}
        for item in group.pin_vertex_groups:
            _, vg = groups_mod.decode_vertex_group_identifier(item.name)
            out[vg] = bool(item.has_captured_anim)
        return out

    class _Op:
        _PHASE_STATIC = Recap._PHASE_STATIC
        _PHASE_PIN = Recap._PHASE_PIN

        def __init__(self):
            self.reports = []

        def report(self, kind, message):
            self.reports.append([sorted(kind)[0], str(message)])

    for name in ("execute", "_start_next", "modal", "_cleanup_active",
                 "_abort", "_finish", "_end_timer", "cancel"):
        setattr(_Op, name, getattr(Recap, name))

    ctx = _Context()
    op = _Op()
    started = op.execute(ctx)
    phase_at_edit = op._phase
    # What Move Pin (up) does to the list while the static phase runs.
    group.pin_vertex_groups.move(2, 1)
    ret, ticks = started, 0
    tick = SimpleNamespace(type="TIMER")
    while ret == {"RUNNING_MODAL"} and ticks < 10000:
        ret = op.modal(ctx, tick)
        ticks += 1
    after = captured()
    record("A_pin_phase_follows_moved_pin",
           started == {"RUNNING_MODAL"} and phase_at_edit == Recap._PHASE_STATIC
           and ret == {"FINISHED"}
           and after == {"PinA": True, "PinB": True, "PinT": False}
           and not [rep for rep in op.reports if rep[0] != "INFO"],
           {"started": sorted(started), "phase_at_edit": phase_at_edit,
            "ended": sorted(ret), "ticks": ticks, "captured": after,
            "reports": op.reports})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
