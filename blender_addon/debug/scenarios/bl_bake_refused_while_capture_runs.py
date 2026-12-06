# File: scenarios/bl_bake_refused_while_capture_runs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Bake buttons are greyed out, and a bake refuses to start, while a
# Capture Deformation job runs, as the capture buttons already are while a
# bake runs.
#
# Background: a bake ends by deleting the deformers above each baked
# object's solver cache and the cache itself. Started while a static capture
# was walking the timeline, it took the deformer away under the capture,
# which then recorded the undeformed mesh for every remaining frame and
# wrote that as the collider's motion. The bake polls looked only at the
# bake job.
#
#   A. bake_polls_false_while_capture_runs: with a static capture started,
#      the four bake polls are False and the bake start refuses with the
#      capture's reason.
#   B. capture_keeps_deformer_motion: the capture, driven to its end after
#      the bake attempt, recorded the deformer's motion (the last frame is
#      offset from the first by the animated amount) and the deformer is
#      still on the object.
#   C. bake_polls_true_when_idle: with the capture ended, the bake polls are
#      True again.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops",
                    fromlist=["start_capture_for_objects"])
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["_start_job"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    mcp_group = __import__(pkg + ".mcp.handlers.group",
                           fromlist=["get_group_index_by_uuid"])
    ctx = bpy.context
    scene = ctx.scene

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene.frame_start = 1
    scene.frame_end = 4
    scene.frame_set(1)

    bpy.ops.mesh.primitive_plane_add(size=2.0, location=(0.0, 0.0, 0.0))
    obj = ctx.active_object
    obj.name = "DeformStatic"
    ng = bpy.data.node_groups.new("_bake_cap_sp", "GeometryNodeTree")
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
    sock.keyframe_insert("default_value", frame=4)
    obj.modifiers.new("Deform", "NODES").node_group = ng
    ctx.view_layer.update()
    static = solver_api.create_group("StaticG", "STATIC")
    static.add(obj.name)
    gi = mcp_group.get_group_index_by_uuid(static.uuid)

    # A solver cache on the collider, behind its deformer, as a finished
    # run leaves it.
    n_verts = len(obj.data.vertices)
    path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    import numpy
    rest = numpy.array([tuple(v.co) for v in obj.data.vertices],
                       dtype=numpy.float32)
    pc2.write_pc2(path, [rest for _ in range(4)])
    pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0,
                                  place_after_deformers=True)
    ctx.view_layer.update()
    dyn_utils = __import__(pkg + ".ui.dynamics.utils",
                           fromlist=["get_group_from_index"])
    dyn_utils.get_group_from_index(scene, gi).assigned_objects_index = 0

    bake_ops = {
        "bake_animation": bake.OBJECT_OT_BakeAnimation,
        "bake_single_frame": bake.OBJECT_OT_BakeSingleFrame,
        "bake_all_animation": bake.SOLVER_OT_BakeAllAnimation,
        "bake_all_single_frame": bake.SOLVER_OT_BakeAllSingleFrame,
    }

    def polls():
        return {k: bool(c.poll(ctx)) for k, c in bake_ops.items()}

    idle_before = polls()
    ok_c, err_c = sd.start_capture_for_objects(ctx, [obj])
    bake_started = False
    try:
        a_polls = polls()
        queue = bake._build_queue(ctx, group_index=None)
        ok_b, err_b = bake._start_job(queue, "all")
        if ok_b:
            # What the modal bake does on its timer ticks between the
            # capture's own.
            bake_started = True
            while bake._tick_job():
                pass
            bake._finalize_job(ctx)
            bake._reset_job()
        while True:
            more, aborted, err = sd.advance_capture(ctx)
            if not more:
                break
        written = sd.finalize_capture(ctx)
    finally:
        if bake.is_bake_running():
            bake._reset_job()
        sd.cleanup_capture(ctx)
    record("A_bake_polls_false_while_capture_runs",
           ok_c and not any(a_polls.values()) and not ok_b
           and "capture" in (err_b or "").lower(),
           {"capture_started": ok_c, "capture_err": err_c,
            "idle_polls": idle_before, "polls": a_polls,
            "bake_start": [ok_b, err_b]})

    frames = pc2.get_static_deform_cache(obj)
    spread = None
    if frames is not None and len(frames) >= 2:
        spread = float(abs(frames[-1] - frames[0]).max())
    has_deform = obj.modifiers.get("Deform") is not None
    record("B_capture_keeps_deformer_motion",
           spread is not None and abs(spread - 0.3) < 1e-4 and has_deform,
           {"bake_started": bake_started, "written": list(written),
            "last_minus_first": spread, "deformer_kept": has_deform})

    c_polls = polls()
    record("C_bake_polls_true_when_idle",
           all(c_polls.values()), {"polls": c_polls})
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
