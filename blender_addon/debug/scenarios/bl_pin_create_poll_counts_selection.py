# File: scenarios/bl_pin_create_poll_counts_selection.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Create pin button's poll reads the edit mesh's count of selected
# vertices, not every vertex.
#
# The poll runs on every redraw of the panel while a mesh is in Edit Mode, and
# a mesh with nothing selected made it walk every vertex (5.6 ms for 160k).
#
#   A. poll_walks_no_vertices: the poll opens no bmesh view of the edit mesh.
#   B. poll_follows_the_selection: it answers as the vertex walk did, for no
#      selection, one vertex, all, a vertex hidden, and after leaving Edit Mode.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: mode_set and the edit mesh need no window.

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bmesh
    dh = DriverHelpers(pkg, result)
    pin_ops = __import__(pkg + ".ui.dynamics.pin_ops", fromlist=["x"])
    plane = dh.reset_scene_to_pinned_plane(name="PollPlane")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=5, y_subdivisions=5)
    grid = bpy.context.active_object
    dh.api.solver.create_group("G", "SHELL").add(grid.name)
    poll = pin_ops.OBJECT_OT_CreatePinVertexGroup.poll
    bpy.ops.object.mode_set(mode="EDIT")
    me = grid.data

    def reference():
        bm = bmesh.from_edit_mesh(me)
        return any(v.select for v in bm.verts)

    opened = [0]
    real = bmesh.from_edit_mesh

    def counting(mesh):
        opened[0] += 1
        return real(mesh)

    def asked():
        bmesh.from_edit_mesh = counting
        opened[0] = 0
        try:
            answer = poll(bpy.context)
        finally:
            bmesh.from_edit_mesh = real
        return answer, opened[0]

    answers = {}
    bpy.ops.mesh.select_all(action="DESELECT")
    answers["none"] = (asked(), reference())
    bm = bmesh.from_edit_mesh(me)
    bm.verts.ensure_lookup_table()
    bm.verts[3].select_set(True)
    bmesh.update_edit_mesh(me)
    answers["one"] = (asked(), reference())
    bpy.ops.mesh.select_all(action="SELECT")
    answers["all"] = (asked(), reference())
    bpy.ops.mesh.hide(unselected=False)
    answers["all hidden"] = (asked(), reference())
    bpy.ops.mesh.reveal(select=False)
    answers["revealed, unselected"] = (asked(), reference())
    dh.record("A_poll_walks_no_vertices",
              all(a[0][1] == 0 for a in answers.values()),
              {k: v[0][1] for k, v in answers.items()})
    dh.record("B_poll_follows_the_selection",
              all(a[0][0] == a[1] for a in answers.values())
              and [answers[k][1] for k in ("none", "one", "all", "all hidden")]
              == [False, True, True, False],
              {k: [v[0][0], v[1]] for k, v in answers.items()})
    bpy.ops.object.mode_set(mode="OBJECT")
    dh.record("C_poll_refuses_outside_edit_mode", poll(bpy.context) is False, {})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
