# File: bl_mcp_resolve_report_readback.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How a client reads what a Resolve Intersections or Resolve All Intersections
# run did when it did not start the run itself.
#
# The Mesh Repair panel's buttons end with a status bar line and the panel's
# "Last run" boxes. The Resolve All button runs in the background, so a client
# watching get_modal_job_status saw the run stop and had no way to read its
# outcome; only a tool call that started a run was given its report.
# get_resolve_intersections_report is that read.
#
#   A. no_run_reports_nothing: before any press both reports are null and
#      nothing is running.
#   B. panel_resolve_is_read: Resolve Intersections pressed as the panel
#      presses it (the operator), over two overlapping cubes, is read back
#      with its pairs and the objects it moved.
#   C. panel_resolve_all_is_read_and_drops_the_other: Resolve All Intersections
#      pressed the same way is read back, and the Resolve Intersections report
#      is gone, as the panel's box is.
#   D. read_equals_the_tool_report: after the MCP resolve_all_intersections
#      tool, the read returns the same report the tool returned.
#   E. read_writes_nothing: reading changes no object.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bmesh, bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    group_tools = __import__(pkg + ".mcp.handlers.group",
                             fromlist=["create_group"])
    cleaning = __import__(pkg + ".mcp.handlers.mesh_cleaning",
                          fromlist=["get_resolve_intersections_report"])
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)

    def cube(name, x):
        mesh = bpy.data.meshes.new(name)
        shape = bmesh.new()
        bmesh.ops.create_cube(shape, size=2.0)
        shape.to_mesh(mesh)
        shape.free()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (x, 0.0, 0.0)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def read():
        return cleaning.get_resolve_intersections_report({})

    def place():
        return {o.name: tuple(o.location) for o in bpy.data.objects}

    first = cube("First", 0.0)
    second = cube("Second", 0.5)
    made = group_tools.create_group({"name": "Blocks", "type": "SOLID"})
    added = group_tools.add_objects_to_group(
        {"group_uuid": made["group_uuid"],
         "object_names": [first.name, second.name]})

    nothing = read()
    result["checks"]["A_no_run_reports_nothing"] = {
        "ok": added.get("status") == "success"
        and nothing.get("status") == "success"
        and nothing.get("running") is False
        and nothing.get("resolve_intersections") is None
        and nothing.get("resolve_all_intersections") is None,
        "details": nothing,
    }

    status = bpy.ops.object.resolve_intersections("EXEC_DEFAULT")
    got = read()
    rigid = got.get("resolve_intersections") or {}
    result["checks"]["B_panel_resolve_is_read"] = {
        "ok": status == {"FINISHED"}
        and rigid.get("initial_pair_count", 0) >= 1
        and bool(rigid.get("moved"))
        and not rigid.get("remaining_pairs")
        and "operator_status" not in rigid
        and got.get("resolve_all_intersections") is None,
        "details": got,
    }

    # Back to overlapping, then the other button.
    second.location = (0.5, 0.0, 0.0)
    first.location = (0.0, 0.0, 0.0)
    status = bpy.ops.object.resolve_all_intersections("EXEC_DEFAULT")
    got = read()
    everything = got.get("resolve_all_intersections") or {}
    result["checks"]["C_panel_resolve_all_is_read_and_drops_the_other"] = {
        "ok": status == {"FINISHED"}
        and got.get("resolve_intersections") is None
        and (everything.get("rigid") or {}).get("initial_pair_count", 0) >= 1
        and "operator_status" not in everything
        and bool(everything.get("message")),
        "details": got,
    }

    second.location = (0.5, 0.0, 0.0)
    first.location = (0.0, 0.0, 0.0)
    called = cleaning.resolve_all_intersections({})
    got = read()
    expected = {k: v for k, v in called.items() if k not in ("operator_status", "status")}
    before = place()
    again = read()
    result["checks"]["D_read_equals_the_tool_report"] = {
        "ok": called.get("status") == "success"
        and got.get("resolve_all_intersections") == expected,
        "details": {"tool": expected, "read": got.get("resolve_all_intersections")},
    }
    result["checks"]["E_read_writes_nothing"] = {
        "ok": before == place() and again == got,
        "details": {"before": before, "after": place()},
    }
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
