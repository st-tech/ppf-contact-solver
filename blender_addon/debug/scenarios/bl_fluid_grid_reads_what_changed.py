# File: scenarios/bl_fluid_grid_reads_what_changed.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The fluid grid's preview reads the mesh of an object again only after that
# object changed. Any change in the scene, also of an object the fluid never
# sees, read every mesh again in the next redraw: 120 to 320 ms a redraw while
# an object was dragged past four cloths of 160000 vertices.
#
# Counted, not timed, at ``fluid_sim._triangles``. After each kind of change:
#
#   A. only_the_changed_objects_are_read.
#   B. the_triangles_are_those_of_a_fresh_read.
#
# No event loop, server or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import bmesh
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    preview = imp(".ui.dynamics.fluid_grid_preview")
    fluid_sim = imp(".core.fluid_sim")
    model = imp(".models.fluid_sims")

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene, objects = bpy.context.scene, bpy.data.objects
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    dh.api.solver.add_fluid_sim("Air", cell_size=0.1)
    for i in range(4):
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=6, y_subdivisions=6, size=1.0, location=(1.5 * i, 0, 0))
        bpy.context.active_object.name = "c%d" % i
        cloth.add("c%d" % i)
    cloth.param.fluid_sim = "Air"
    bpy.ops.mesh.primitive_cube_add(location=(0, 5, 0))
    bpy.context.active_object.name = "target"
    bpy.ops.mesh.primitive_cube_add(location=(0, 9, 0))
    bpy.context.active_object.name = "unrelated"
    parent = objects.new("parent", None)
    scene.collection.objects.link(parent)
    objects["c3"].parent = parent
    objects["c2"].shape_key_add(name="Basis")
    objects["c2"].shape_key_add(name="Up").data[3].co.z += 0.4
    wrap = objects["c1"].modifiers.new("Wrap", "SHRINKWRAP")
    wrap.target = objects["target"]
    bpy.context.view_layer.update()
    sim = dh.groups.get_addon_data(scene).state.fluid_sims[0]

    reads = []
    real = fluid_sim._triangles

    def counted(obj, depsgraph):
        reads.append(obj.name)
        return real(obj, depsgraph)

    fluid_sim._triangles = counted
    rows = []

    def after(label, change, want, update=True):
        preview.preview(bpy.context, sim)
        reads.clear()
        change()
        if update:
            bpy.context.view_layer.update()
        groups = model.influenced_groups(scene, sim)
        got = preview._surfaces(bpy.context, sim, groups)
        read = sorted(reads)
        fresh = fluid_sim.surfaces(bpy.context, sim, groups)
        rows.append({"change": label, "read": read, "want": want,
                     "fresh": all(np.array_equal(a, b) for a, b in zip(got, fresh))})

    def move(name, z=0.1):
        objects[name].location.z += z

    def edit_mesh():
        objects["c0"].data.vertices[0].co.z += 1.0
        objects["c0"].data.update()

    def swap_mesh():
        objects["c0"].data = objects["c0"].data.copy()
        objects["c0"].data.vertices[1].co.z += 1.0

    def edit_mode():
        bpy.context.view_layer.objects.active = objects["c0"]
        bpy.ops.object.mode_set(mode="EDIT")
        mesh = objects["c0"].data
        edited = bmesh.from_edit_mesh(mesh)
        edited.verts.ensure_lookup_table()
        edited.verts[2].co.z += 1.0
        bmesh.update_edit_mesh(mesh)
        bpy.ops.object.mode_set(mode="OBJECT")

    def hide_and_move():
        objects["c0"].hide_viewport = True
        bpy.context.view_layer.update()
        preview.preview(bpy.context, sim)
        move("c0")
        bpy.context.view_layer.update()
        objects["c0"].hide_viewport = False

    after("nothing", lambda: None, [])
    after("unrelated object", lambda: move("unrelated"), [])
    after("one cloth", lambda: move("c0"), ["c0"])
    after("one cloth, not evaluated", lambda: move("c0"), ["c0"], update=False)
    after("parent", lambda: move("parent"), ["c3"])
    after("modifier's target", lambda: move("target"), ["c1"])
    after("shape key", lambda: setattr(
        objects["c2"].data.shape_keys.key_blocks["Up"], "value", 0.5), ["c2"])
    after("mesh edit", edit_mesh, ["c0"])
    after("other mesh", swap_mesh, ["c0"])
    after("Edit Mode", edit_mode, ["c0"])
    # The first preview without c0 and this one both read here.
    after("moved while hidden", hide_and_move, ["c0"])
    after("frame", lambda: scene.frame_set(scene.frame_current + 3), None)

    dh.record("A_only_the_changed_objects_are_read",
              all(row["want"] is None or row["read"] == row["want"] for row in rows),
              {"rows": rows})
    dh.record("B_the_triangles_are_those_of_a_fresh_read",
              all(row["fresh"] for row in rows), {"rows": rows})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
