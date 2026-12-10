# File: scenarios/bl_mesh_edits_wait_for_scene_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A job that reads the scene's meshes across timer ticks and an edit that
# rewrites them do not run together.
#
# Background: Merge by Distance, Remove Loose, Dissolve Degenerate and
# Resolve (All) Intersections rewrite vertices and object transforms, and
# their polls did not look at a running bake or capture; a bake, a capture
# or a Transfer could start while Resolve All was moving the shells. A
# Resolve All that ended with a shell in Edit Mode wrote into a mesh whose
# edit session then overwrote it.
#
#   A. repair_waits_for_a_job: the repair poll is false while a pin capture
#      runs, and true again after.
#   B. resolve_waits_for_a_job: the Resolve polls follow it.
#   C. jobs_wait_for_resolve: a capture and a Transfer are refused while a
#      Resolve is busy.
#   D. edit_mode_counts_as_edited: a target in Edit Mode is a changed target.
#   E. mcp_tools_say_why: the MCP repair and Resolve tools refuse with the
#      job's reason, not a bare incorrect-context error.
#   F. undo_stops_a_resolve: an undo step asks a running Resolve to stop.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    cleaning = imp(".mesh_ops.cleaning_ops")
    inter = imp(".mesh_ops.intersection_ops")
    shells = imp(".mesh_ops.shell_intersection_ops")
    pins = imp(".ui.dynamics.pin_capture_ops")
    static = imp(".ui.dynamics.static_deform_ops")

    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.active_object
    cube.select_set(True)
    context = bpy.context

    before = bool(cleaning.can_clean(context))
    pins._capture_job["active"] = True
    try:
        during = bool(cleaning.can_clean(context))
        resolve_during = (bool(inter.OBJECT_OT_ResolveIntersections.poll(context)),
                          bool(shells.OBJECT_OT_ResolveAllIntersections.poll(context)))
    finally:
        pins._reset_job()
    after = bool(cleaning.can_clean(context))
    check("A_repair_waits_for_a_job", before and not during and after,
          {"before": before, "during": during, "after": after})
    check("B_resolve_waits_for_a_job", resolve_during == (False, False),
          {"during": resolve_during})

    inter.set_busy({"canceling": False})
    try:
        refusals = (static.capture_refusal("STATIC"), static.capture_refusal("BAKE"),
                    static.scene_job_refusal())
    finally:
        inter.set_busy(None)
    free = (static.capture_refusal("STATIC"), static.scene_job_refusal())
    check("C_jobs_wait_for_resolve", all(refusals) and free == ("", ""),
          {"busy": refusals, "free": free})

    class _Target:
        pass

    import numpy as np
    target = _Target()
    target.obj = cube
    target.co = np.array([v.co[:] for v in cube.data.vertices], dtype=np.float32)
    target.matrix = np.array(cube.matrix_world, dtype=np.float64)
    scene = _Target()
    scene.targets = {"cube": target}
    clean = shells._changed_target(scene)
    bpy.ops.object.mode_set(mode="EDIT")
    try:
        editing = shells._changed_target(scene)
    finally:
        bpy.ops.object.mode_set(mode="OBJECT")
    check("D_edit_mode_counts_as_edited", clean is None and editing == "cube",
          {"clean": clean, "editing": editing})
    mcp_mod = imp(".mcp.handlers.mesh_cleaning")
    pins._capture_job["active"] = True
    try:
        try:
            with mcp_mod._selected_exactly([cube]):
                refused = ""
        except Exception as exc:
            refused = str(exc)
    finally:
        pins._reset_job()
    try:
        with mcp_mod._selected_exactly([cube]):
            free = "ok"
    except Exception as exc:
        free = str(exc)
    check("E_mcp_tools_say_why", "pin" in refused.lower() and free == "ok",
          {"refused": refused, "free": free})

    state_mod = imp(".ui.state")
    inter.set_busy({"canceling": False})
    try:
        state_mod._carry_records()
        asked = inter.abort_requested()
    finally:
        inter.set_busy(None)
        inter.clear_abort()
    check("F_undo_stops_a_resolve", asked, {"abort_requested": asked})
    bpy.data.objects.remove(cube)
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
