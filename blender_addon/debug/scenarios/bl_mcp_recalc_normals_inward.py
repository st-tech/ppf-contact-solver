# File: scenarios/bl_mcp_recalc_normals_inward.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# recalculate_normals_outside on a surface wound consistently inward.
#
# It has no inconsistently wound edge before or after, and the repair counted
# only those: the faces were turned over while the button said nothing needed
# repairing and canceled (leaving no undo step), and the tool reported no
# change.
#
#   A. an_inward_cube_is_reported_changed: the faces face outward afterwards,
#      and the tool lists the object and returns FINISHED.
#   B. an_outward_cube_is_left_alone: a second call changes nothing and says so.
#   C. the_faces_are_read_in_slices: the repair yields while it reads them.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bmesh
    import bpy

    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    bpy.ops.mesh.primitive_cube_add()
    cube = bpy.context.active_object
    cube.name = "Inward"
    bm = bmesh.new()
    bm.from_mesh(cube.data)
    bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.to_mesh(cube.data)
    bm.free()

    def outward():
        cube.data.update()
        return sum(p.normal.dot(p.center) > 0 for p in cube.data.polygons)

    call = registry["recalculate_normals_outside"]["func"]
    before = outward()
    first = call({"object_names": ["Inward"]})
    check("A_an_inward_cube_is_reported_changed",
          before == 0 and outward() == 6
          and [c["object_name"] for c in first.get("changed", [])] == ["Inward"]
          and first.get("operator_status") == ["FINISHED"],
          {"before": before, "after": outward(), "reply": str(first)})

    second = call({"object_names": ["Inward"]})
    check("B_an_outward_cube_is_left_alone",
          outward() == 6 and second.get("changed_count") == 0,
          {"reply": str(second)})

    # The faces are read before and after in slices, so the button stays live.
    import types

    cleaning = __import__(pkg + ".mesh_ops.cleaning_ops", fromlist=["_CHUNK"])
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=20, y_subdivisions=20)
    grid = bpy.context.active_object
    cleaning._CHUNK, chunk = 10, cleaning._CHUNK
    try:
        steps = cleaning.MESH_OT_PPFRecalcNormals.repair_steps(
            types.SimpleNamespace(_edit=cleaning._edit_bmesh), grid)
        yields = sum(1 for _ in steps)
    finally:
        cleaning._CHUNK = chunk
    faces = len(grid.data.polygons)
    check("C_the_faces_are_read_in_slices", yields >= 2 * faces // 10,
          {"yields": yields, "faces": faces})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
