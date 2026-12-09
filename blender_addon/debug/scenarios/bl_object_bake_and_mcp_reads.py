# File: scenarios/bl_object_bake_and_mcp_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Three requests accepted that must not be.
#
#   A. object_bake_refused_while_running: the per-object bake buttons grey out
#      during a run, as the all-object ones do.
#   B. object_bake_needs_a_solve: Bake Animation of an object that was never
#      simulated is refused, and the object stays in its group.
#   C. mcp_read_keeps_project_name: reading the connection settings with an
#      empty project name leaves it empty instead of naming it "default".
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    import bpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    api = imp(".ops.api")
    conn = imp(".mcp.handlers.connection")
    engine, runner = facade.engine, facade.runner
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    cloth = api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    group = groups.get_active_group_by_uuid(bpy.context.scene, cloth.uuid)
    group.assigned_objects_index = 0

    def polls():
        return [bpy.ops.object.bake_animation.poll(),
                bpy.ops.object.bake_single_frame.poll()]

    idle = polls()
    runner._response_cache.record(
        {"protocol_version": protocol.PROTOCOL_VERSION, "status": protocol.STATUS_BUSY,
         "frame": 2, "upload_id": "u1"})
    running = polls()
    runner._response_cache.record({})
    check("A_object_bake_refused_while_running",
          idle == [True, True] and running == [False, False],
          {"idle": idle, "running": running})

    try:
        outcome = sorted(bpy.ops.object.bake_animation("EXEC_DEFAULT", group_index=0))
    except RuntimeError as exc:
        outcome = str(exc)
    check("B_object_bake_needs_a_solve",
          "FINISHED" not in outcome and len(group.assigned_objects) == 1,
          {"outcome": str(outcome)[:200], "assigned": len(group.assigned_objects)})

    state = groups.get_addon_data(bpy.context.scene).state
    state.project_name = ""
    conn._get_connection_state()
    check("C_mcp_read_keeps_project_name", state.project_name == "",
          {"project_name": state.project_name})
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
