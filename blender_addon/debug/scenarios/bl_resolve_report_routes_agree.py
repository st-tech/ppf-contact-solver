# File: scenarios/bl_resolve_report_routes_agree.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Mesh Repair panel's "Last run" reports say what the last press did,
# whichever route pressed it.
#
# Background: the MCP tools resolve_intersections and resolve_all_intersections
# dropped both reports before running their operator, so a refused call left
# none, and a Resolve All left no Resolve Intersections report from before it.
# The panel's buttons ran the same operators without that step: a refused
# press left the earlier run's outcome on screen, and a Resolve All left the
# rigid report of an older Resolve Intersections next to its own.
#
#   A. resolve_all_drops_older_rigid_report: Resolve Intersections, then
#      Resolve All, over two overlapping cubes leaves the Resolve All report
#      and no Resolve Intersections report.
#   B. refused_resolve_drops_report: with one cube left, a refused Resolve
#      Intersections leaves no report.
#   C. refused_resolve_all_drops_report: with one cube left, a refused
#      Resolve All leaves no report.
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
    rigid_ops = __import__(pkg + ".mesh_ops.intersection_ops",
                           fromlist=["get_last_report"])
    shell_ops = __import__(pkg + ".mesh_ops.shell_intersection_ops",
                           fromlist=["get_last_report"])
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

    first = cube("First", 0.0)
    second = cube("Second", 0.5)
    made = group_tools.create_group({"name": "Blocks", "type": "SOLID"})
    added = group_tools.add_objects_to_group(
        {"group_uuid": made["group_uuid"],
         "object_names": [first.name, second.name]})

    rigid_status = bpy.ops.object.resolve_intersections("EXEC_DEFAULT")
    rigid_before = rigid_ops.get_last_report() is not None
    all_status = bpy.ops.object.resolve_all_intersections("EXEC_DEFAULT")
    result["checks"]["A_resolve_all_drops_older_rigid_report"] = {
        "ok": added.get("status") == "success"
        and rigid_status == {"FINISHED"}
        and rigid_before
        and all_status == {"FINISHED"}
        and shell_ops.get_last_report() is not None
        and rigid_ops.get_last_report() is None,
        "details": {"added": added.get("status"),
                    "rigid_status": sorted(rigid_status),
                    "all_status": sorted(all_status),
                    "rigid_report_kept": rigid_ops.get_last_report() is not None},
    }

    again = bpy.ops.object.resolve_intersections("EXEC_DEFAULT")
    again_kept = rigid_ops.get_last_report() is not None
    bpy.data.objects.remove(second)
    refused = bpy.ops.object.resolve_intersections("EXEC_DEFAULT")
    result["checks"]["B_refused_resolve_drops_report"] = {
        "ok": again == {"FINISHED"}
        and again_kept
        and refused == {"CANCELLED"}
        and rigid_ops.get_last_report() is None,
        "details": {"again": sorted(again), "refused": sorted(refused),
                    "report_kept": rigid_ops.get_last_report() is not None},
    }

    shell_before = shell_ops.get_last_report() is not None
    refused_all = bpy.ops.object.resolve_all_intersections("EXEC_DEFAULT")
    result["checks"]["C_refused_resolve_all_drops_report"] = {
        "ok": shell_before
        and refused_all == {"CANCELLED"}
        and shell_ops.get_last_report() is None,
        "details": {"refused": sorted(refused_all),
                    "report_kept": shell_ops.get_last_report() is not None},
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
