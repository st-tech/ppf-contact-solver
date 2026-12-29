# File: scenarios/bl_resolve_report_follows_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Resolve Intersections reports describe a scene an undo step can take
# back.
#
# The reports said which objects moved and that no overlap was left. An undo
# across the run put the objects back where they overlapped, and
# get_resolve_intersections_report (and the panel's Last run box) kept saying
# the run had cleared them.
#
#   A. ``run_is_reported`` -- a run over two overlapping cubes is read back.
#   B. ``undo_across_the_run_drops_the_report`` -- undoing the run puts the
#      cubes back and both reports read null.
#   C. ``unrelated_undo_keeps_the_report`` -- undoing a later step that did
#      not touch the moved cubes keeps the report.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# An undo step needs the event loop's undo stack.
NEEDS_EVENT_LOOP = True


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
        got = cleaning.get_resolve_intersections_report({})
        return got.get("resolve_intersections"), got.get("resolve_all_intersections")

    def place():
        return {n: tuple(bpy.data.objects[n].location) for n in ("First", "Second")}

    cube("First", 0.0)
    cube("Second", 0.5)
    made = group_tools.create_group({"name": "Blocks", "type": "SOLID"})
    group_tools.add_objects_to_group(
        {"group_uuid": made["group_uuid"], "object_names": ["First", "Second"]})
    start = place()

    bpy.ops.ed.undo_push(message="before Resolve")
    status = bpy.ops.object.resolve_intersections("EXEC_DEFAULT")
    bpy.ops.ed.undo_push(message="after Resolve")
    moved_to = place()
    rigid, everything = read()
    result["checks"]["A_run_is_reported"] = {
        "ok": status == {"FINISHED"} and moved_to != start
        and bool(rigid) and bool(rigid.get("moved")),
        "details": {"start": start, "moved_to": moved_to, "rigid": rigid},
    }

    # An unrelated later step, undone: the cubes stay where the run left them.
    bpy.data.objects.new("Noise", None)
    bpy.context.scene.collection.objects.link(bpy.data.objects["Noise"])
    bpy.ops.ed.undo_push(message="noise")
    bpy.ops.ed.undo()
    kept_rigid, _ = read()
    result["checks"]["C_unrelated_undo_keeps_the_report"] = {
        "ok": "Noise" not in bpy.data.objects and place() == moved_to
        and kept_rigid == rigid,
        "details": {"place": place(), "report": kept_rigid},
    }

    undos = 0
    while undos < 3 and place() != start:
        bpy.ops.ed.undo()
        undos += 1
    gone_rigid, gone_all = read()
    result["checks"]["B_undo_across_the_run_drops_the_report"] = {
        "ok": place() == start and gone_rigid is None and gone_all is None,
        "details": {"place": place(), "undos": undos, "rigid": gone_rigid},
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
