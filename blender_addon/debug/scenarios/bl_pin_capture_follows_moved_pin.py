# File: scenarios/bl_pin_capture_follows_moved_pin.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin capture marks the pin it captured, even when the pin list was
# reordered while the capture ran.
#
# Background: a capture runs over many timer ticks while the panel stays
# live, and its entry remembered the pin by its row in the group's pin list.
# The end of the job wrote the cache for the right vertex group but set
# "captured" and the embedded-move operation on whatever pin then sat in that
# row, so moving a pin up during the capture marked its neighbor instead.
#
#   A. capture_marks_moved_pin: two pins, the second one captured; it is
#      moved to the top of the list mid-capture. Afterwards the captured pin
#      carries the flag and the embedded-move operation, and the other pin
#      carries neither.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                    fromlist=["start_capture_for_pins"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_group_slot_index"])
    ctx = bpy.context
    scene = ctx.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 3
    scene.frame_set(1)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    obj = ctx.active_object
    obj.name = "MovedPinCloth"
    for name, index in (("PinLeft", 0), ("PinRight", 1)):
        obj.vertex_groups.new(name=name).add([index], 1.0, "REPLACE")
    ng = bpy.data.node_groups.new("_moved_pin_sp", "GeometryNodeTree")
    ng.interface.new_socket("Geometry", in_out="INPUT",
                            socket_type="NodeSocketGeometry")
    ng.interface.new_socket("Geometry", in_out="OUTPUT",
                            socket_type="NodeSocketGeometry")
    gin = ng.nodes.new("NodeGroupInput")
    gout = ng.nodes.new("NodeGroupOutput")
    sp = ng.nodes.new("GeometryNodeSetPosition")
    ng.links.new(gin.outputs[0], sp.inputs["Geometry"])
    ng.links.new(sp.outputs["Geometry"], gout.inputs[0])
    sock = sp.inputs["Offset"]
    sock.default_value = (0.0, 0.0, 0.0)
    sock.keyframe_insert("default_value", frame=1)
    sock.default_value = (0.0, 0.0, 0.3)
    sock.keyframe_insert("default_value", frame=3)
    obj.modifiers.new("Deform", "NODES").node_group = ng
    ctx.view_layer.update()

    cloth = solver_api.create_group("MovedPinG", "SHELL")
    cloth.add(obj.name)
    cloth.create_pin(obj.name, "PinLeft")
    cloth.create_pin(obj.name, "PinRight")
    gi = groups_mod.get_group_slot_index(scene, cloth.uuid)
    group = getattr(groups_mod.get_addon_data(scene), f"object_group_{gi}")

    def state():
        out = {}
        for item in group.pin_vertex_groups:
            _, vg = groups_mod.decode_vertex_group_identifier(item.name)
            out[vg] = {
                "captured": bool(item.has_captured_anim),
                "embedded_move": any(op.op_type == "EMBEDDED_MOVE"
                                     for op in item.operations),
            }
        return out

    ok, err = pc.start_capture_for_pins(ctx, [(gi, 1)])
    try:
        more, aborted, error = pc.advance_pin_capture(ctx)
        # What Move Pin (up) does to the list while the job runs.
        group.pin_vertex_groups.move(1, 0)
        while more:
            more, aborted, error = pc.advance_pin_capture(ctx)
        written = pc.finalize_pin_capture(ctx)
    finally:
        pc.cleanup_pin_capture(ctx)
    after = state()
    record("A_capture_marks_moved_pin",
           ok and not aborted and written[0] == 1
           and after.get("PinRight") == {"captured": True, "embedded_move": True}
           and after.get("PinLeft") == {"captured": False, "embedded_move": False},
           {"start": [ok, err], "aborted": aborted, "error": error,
            "written": list(written), "pins": after})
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
