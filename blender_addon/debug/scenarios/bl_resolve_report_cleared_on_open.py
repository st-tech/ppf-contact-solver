# File: scenarios/bl_resolve_report_cleared_on_open.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Opening a file forgets the Resolve Intersections report of the file that was
# open.
#
# Background: the Mesh Cleaning panel shows the last Resolve Intersections
# (and Resolve All Intersections) run, kept by the add-on until the next run.
# Nothing dropped it when another file was opened, so the panel went on
# reporting overlapping pairs opened and objects moved that the new file never
# had.
#
#   A. resolve_report_cleared_on_open: a run over two overlapping cubes leaves
#      a report naming both; after opening an empty file neither the rigid nor
#      the shell report remains.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bmesh, bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    group_tools = __import__(pkg + ".mcp.handlers.group",
                             fromlist=["create_group"])
    cleaning_tools = __import__(pkg + ".mcp.handlers.mesh_cleaning",
                                fromlist=["resolve_intersections"])
    rigid_ops = __import__(pkg + ".mesh_ops.intersection_ops",
                           fromlist=["get_last_report"])
    shell_ops = __import__(pkg + ".mesh_ops.shell_intersection_ops",
                           fromlist=["get_last_report"])
    work = tempfile.mkdtemp()
    empty = os.path.join(work, "empty.blend")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=empty)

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
    reply = cleaning_tools.resolve_intersections({})
    before = rigid_ops.get_last_report()
    names = sorted(before["moved"]) if before else []
    expected = sorted([first.name, second.name])

    bpy.ops.wm.open_mainfile(filepath=empty)
    after_rigid = rigid_ops.get_last_report()
    after_shell = shell_ops.get_last_report()
    result["checks"]["A_resolve_report_cleared_on_open"] = {
        "ok": reply.get("status") == "success"
        and before is not None
        and names == expected
        and len(bpy.data.objects) == 0
        and after_rigid is None
        and after_shell is None,
        "details": {"added": added.get("status"), "reply": reply,
                    "moved": names,
                    "after_rigid": after_rigid, "after_shell": after_shell},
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
