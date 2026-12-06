# File: scenarios/bl_capture_poll_greys_while_busy.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Capture Deformation buttons (static collider and pin) and Re-capture
# All Deformations are greyed out whenever pressing them would be refused
# because a job is running: a capture of either kind or a bake. The refusal
# in each capture's start stays as the backstop for scripts and MCP, and
# says the same thing the greyed button's tooltip says.
#
# Background: each capture's poll looked only at its own job, so the static
# button stayed enabled during a pin capture (and the pin button during a
# static one), and neither looked at a bake; the press was then refused with
# a warning.
#
#   A. polls_false_while_pin_capture_runs: with a pin capture started, the
#      static, pin and Re-capture All polls are False, the static start
#      refuses, and calling the static operator raises with the refusal text.
#   B. polls_false_while_static_capture_runs: the same with a static capture
#      started, for the pin operator.
#   C. polls_false_while_bake_runs: the same with a bake job started; both
#      starts refuse naming the bake.
#   D. polls_true_when_idle: with every job ended, all three polls are True.
#
# Pure UI scenario: no server, no solver, no transfer. Jobs are started
# through the public start wrappers and ended without ticking.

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


def _set_position_group(name, offset):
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


try:
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops",
                    fromlist=["OBJECT_OT_CaptureStaticDeformation"])
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops",
                    fromlist=["OBJECT_OT_CapturePinDeformation"])
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["_start_job"])
    solver_mod = __import__(pkg + ".ui.solver",
                            fromlist=["SOLVER_OT_RecaptureAllDeformations"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    mcp_group = __import__(pkg + ".mcp.handlers.group",
                           fromlist=["get_group_index_by_uuid"])
    StaticCap = sd.OBJECT_OT_CaptureStaticDeformation
    PinCap = pc.OBJECT_OT_CapturePinDeformation
    Recap = solver_mod.SOLVER_OT_RecaptureAllDeformations
    ctx = bpy.context
    scene = ctx.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 4

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    s_obj = ctx.active_object
    s_obj.name = "DeformStatic"
    s_obj.modifiers.new("Deform", "NODES").node_group = _set_position_group(
        "_busy_static_sp", (0.0, 0.0, 0.3))
    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(3.0, 0.0, 0.0))
    c_obj = ctx.active_object
    c_obj.name = "DeformCloth"
    c_obj.modifiers.new("Deform", "NODES").node_group = _set_position_group(
        "_busy_cloth_sp", (0.0, 0.0, 0.5))
    c_obj.vertex_groups.new(name="PinVG").add(
        list(range(len(c_obj.data.vertices))), 1.0, "REPLACE")
    ctx.view_layer.update()
    static = solver_api.create_group("StaticG", "STATIC")
    static.add(s_obj.name)
    cloth = solver_api.create_group("ClothG", "SHELL")
    cloth.add(c_obj.name)
    cloth.create_pin(c_obj.name, "PinVG")

    stat_objs = sd.collect_capturable_static_objects(ctx, allow_eval=True)
    pin_specs = pc.collect_capturable_pins(ctx)
    static_gi = mcp_group.get_group_index_by_uuid(static.uuid)
    pin_gi, pin_pi = pin_specs[0]

    def polls():
        return {"static": bool(StaticCap.poll(ctx)), "pin": bool(PinCap.poll(ctx)),
                "recapture": bool(Recap.poll(ctx))}

    def op_refusal(call):
        try:
            call()
        except RuntimeError as exc:
            return str(exc)
        return None

    # A: a pin capture is running.
    ok_p, err_p = pc.start_capture_for_pins(ctx, pin_specs)
    try:
        a_polls = polls()
        a_start = sd.start_capture_for_objects(ctx, stat_objs)
        a_op = op_refusal(lambda: bpy.ops.object.capture_static_deformation(
            "EXEC_DEFAULT", group_index=static_gi))
    finally:
        pc.cleanup_pin_capture(ctx)
    record("A_polls_false_while_pin_capture_runs",
           ok_p and not any(a_polls.values()) and a_start[0] is False
           and a_op is not None and a_start[1] in a_op,
           {"started": ok_p, "err": err_p, "polls": a_polls,
            "static_start": list(a_start), "operator_error": a_op})

    # B: a static capture is running.
    ok_s, err_s = sd.start_capture_for_objects(ctx, stat_objs)
    try:
        b_polls = polls()
        b_start = pc.start_capture_for_pins(ctx, pin_specs)
        b_op = op_refusal(lambda: bpy.ops.object.capture_pin_deformation(
            "EXEC_DEFAULT", group_index=pin_gi, pin_index=pin_pi))
    finally:
        sd.cleanup_capture(ctx)
    record("B_polls_false_while_static_capture_runs",
           ok_s and not any(b_polls.values()) and b_start[0] is False
           and b_op is not None and b_start[1] in b_op,
           {"started": ok_s, "err": err_s, "polls": b_polls,
            "pin_start": list(b_start), "operator_error": b_op})

    # C: a bake is running.
    ok_b, err_b = bake._start_job(
        [{"obj_type": "MESH", "obj_uuid": "", "n_frames": 1}], "single")
    try:
        c_polls = polls()
        c_static = sd.start_capture_for_objects(ctx, stat_objs)
        c_pin = pc.start_capture_for_pins(ctx, pin_specs)
        c_op = op_refusal(lambda: bpy.ops.object.capture_pin_deformation(
            "EXEC_DEFAULT", group_index=pin_gi, pin_index=pin_pi))
    finally:
        bake._reset_job()
        if sd.is_capture_running():
            sd.cleanup_capture(ctx)
        if pc.is_pin_capture_running():
            pc.cleanup_pin_capture(ctx)
    record("C_polls_false_while_bake_runs",
           ok_b and not any(c_polls.values()) and c_static[0] is False
           and c_pin[0] is False and c_static[1] == c_pin[1]
           and c_op is not None and c_pin[1] in c_op,
           {"started": ok_b, "err": err_b, "polls": c_polls,
            "static_start": list(c_static), "pin_start": list(c_pin),
            "operator_error": c_op})

    # D: nothing is running.
    d_polls = polls()
    record("D_polls_true_when_idle", all(d_polls.values()), {"polls": d_polls})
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
