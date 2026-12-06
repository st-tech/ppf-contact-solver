# File: scenarios/bl_stitch_row_follows_topology_edit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Stitch Stiffness row of a group follows an Edit Mode change that turns
# edges loose while leaving the mesh's element counts as they were.
#
# Background: whether a group has loose-edge stitches was remembered per mesh
# and recomputed only when the vertex, edge, face or loop count changed.
# Filling a hole and deleting a face elsewhere in one Edit Mode session keeps
# all four counts, yet the deleted face's border edges become loose, so the
# row stayed disabled under "No loose-edge stitches" while Transfer sends
# those edges as stitches.
#
#   A. stitch_row_follows_count_preserving_edit: the group's answer before
#      and after such an edit, against a direct count of the edges no face
#      uses.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, bmesh, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    api_mod = __import__(pkg + ".ops.api", fromlist=["solver"])
    panels_mod = __import__(pkg + ".ui.dynamics.panels",
                            fromlist=["_group_has_stitch"])

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    # A 3 x 3 grid with its middle face removed: a hole, and no loose edge.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=3.0)
    grid = bpy.context.active_object
    grid.name = "StitchGrid"
    bm = bmesh.new()
    bm.from_mesh(grid.data)
    middle = min(bm.faces, key=lambda f: f.calc_center_median().length)
    bmesh.ops.delete(bm, geom=[middle], context="FACES_ONLY")
    bm.to_mesh(grid.data)
    bm.free()
    grid.data.update()

    cloth = api_mod.solver.create_group("Cloth", "SHELL")
    cloth.add(grid.name)
    group = groups_mod.get_addon_data(bpy.context.scene).object_group_0

    def loose_on_disk():
        used = {loop.edge_index for loop in grid.data.loops}
        return any(e.index not in used for e in grid.data.edges)

    def counts():
        me = grid.data
        return (len(me.vertices), len(me.edges), len(me.polygons), len(me.loops))

    bpy.context.view_layer.update()
    before = (bool(panels_mod._group_has_stitch(group)), loose_on_disk(), counts())

    # Fill the hole and delete a corner face, keeping every count.
    bpy.context.view_layer.objects.active = grid
    grid.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(grid.data)
    hole = [e for e in bm.edges
            if len(e.link_faces) == 1
            and all(abs(v.co.x) < 1.0 and abs(v.co.y) < 1.0 for v in e.verts)]
    bmesh.ops.edgeloop_fill(bm, edges=hole)
    corner = max(bm.faces, key=lambda f: f.calc_center_median().length)
    bmesh.ops.delete(bm, geom=[corner], context="FACES_ONLY")
    bmesh.update_edit_mesh(grid.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.context.view_layer.update()
    after = (bool(panels_mod._group_has_stitch(group)), loose_on_disk(), counts())

    result["checks"]["A_stitch_row_follows_count_preserving_edit"] = {
        "ok": before[:2] == (False, False) and after[:2] == (True, True)
        and before[2] == after[2],
        "details": {"before": before, "after": after, "hole_edges": len(hole)},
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
