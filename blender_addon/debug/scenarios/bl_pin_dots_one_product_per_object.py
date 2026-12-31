# File: scenarios/bl_pin_dots_one_product_per_object.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The pin dots of a group are carried to world space in one product for all
# its objects and pins, not one product per pin or object. Every redraw on a new frame rebuilds the
# dots, and a pin of a few vertices cost more in setting its product up than
# in making it, so a scene of hundreds of pins spent half its rebuild there.
#
# Counted, not timed: the calls made to ``pins._world_positions_of``, and to
# ``pins._world_positions`` for the positions of a deformed object.
#
#   A. one_product_per_object: 4 pins and 16 pins on one object, and 16 pins
#      on each of 3 objects, make one call each, and the call gives bit for
#      bit what a product per object gives.
#   D. deformed_object_is_read_once: on an object with a deforming modifier
#      the evaluated mesh is read once for all its pins, at 4 and at 16.
#   B. dots_are_where_they_were: the dots, pin by pin in order, sit at the
#      world positions of the pinned vertices (also on an object carrying a
#      deforming modifier), and a pin with an operation is drawn as moving,
#      the others as held.
#   C. empty_and_missing_pins: a group whose pin has no vertices and one whose
#      vertex group is gone draw nothing and call the product no more than
#      the others.
#
# No event loop, window or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pins = imp(".ui.dynamics.overlay_geometry.pins")
    scene = bpy.context.scene
    real_product = pins._world_positions
    real_group_product = pins._world_positions_of
    unequal = []
    real_local = pins._local_positions
    calls = []
    reads = []

    def counting_local(mesh):
        reads.append(len(mesh.vertices))
        return real_local(mesh)

    def counting(matrix, local):
        calls.append(len(local))
        return real_product(matrix, local)

    def counting_group(matrices, counts, local):
        calls.append(len(local))
        got = real_group_product(matrices, counts, local)
        one_by_one = numpy.concatenate([
            real_product(m, part) for m, part in
            zip(matrices, numpy.split(local, numpy.cumsum(counts)[:-1]))])
        if got.tobytes() != one_by_one.tobytes():
            unequal.append(len(local))
        return got

    def make_object(name, npins, at, deform=False):
        mesh = bpy.data.meshes.new(name)
        n = 3 * npins + 8
        mesh.from_pydata([(i * 0.1, 0.05 * (i % 3), 0.0) for i in range(n)],
                         [(i, i + 1) for i in range(n - 1)], [])
        obj = bpy.data.objects.new(name, mesh)
        obj.location = at
        obj.rotation_euler = (0.3, 0.2, 0.1)
        obj.scale = (1.0, 1.5, 0.7)
        scene.collection.objects.link(obj)
        if deform:
            mod = obj.modifiers.new("bend", "SIMPLE_DEFORM")
            mod.deform_method = "BEND"
            mod.angle = 0.7
        return obj

    def pinned(group, obj, npins, moving=()):
        for k in range(npins):
            vg = obj.vertex_groups.new(name=f"P{k}")
            vg.add([3 * k, 3 * k + 1, 3 * k + 2 + (k % 2)], 1.0, "REPLACE")
            pin = group.create_pin(obj.name, f"P{k}")
            if k in moving:
                pin.spin(center=(0, 0, 0), axis=(0, 0, 1), angular_velocity=10)

    def build():
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        pins._members.clear()
        calls.clear()
        reads.clear()
        pins._world_positions = counting
        pins._world_positions_of = counting_group
        pins._local_positions = counting_local
        try:
            return pins._build_pin_data(scene, depsgraph)
        finally:
            pins._world_positions = real_product
            pins._world_positions_of = real_group_product
            pins._local_positions = real_local

    # ----- A, B -----
    rows, wrong, mesh_reads = [], [], {}
    for label, npins, nobj, deform in (
        ("4 pins", 4, 1, False), ("16 pins", 16, 1, False),
        ("16 pins x3", 16, 3, False), ("4 pins, deformed", 4, 1, True),
        ("16 pins, deformed", 16, 1, True),
    ):
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        group = dh.api.solver.create_group(f"G{label}", "SHELL")
        objs = []
        for i in range(nobj):
            obj = make_object(f"O{i}", npins, (i * 3.0, 0.0, 1.0), deform)
            group.add(obj.name)
            pinned(group, obj, npins, moving=(2, 5))
            objs.append(obj)
        data = build()
        rows.append({"case": label, "products": len(calls)})
        mesh_reads[label] = len(reads)
        chunks = data._chunks
        want = []
        for obj in objs:
            for k in range(npins):
                idx = [3 * k, 3 * k + 1, 3 * k + 2 + (k % 2)]
                want.append((k in (2, 5), [tuple(obj.matrix_world @ obj.data.vertices[i].co) for i in idx]))
        if len(chunks) != len(want):
            wrong.append((label, "chunks", len(chunks), len(want)))
            continue
        for (size, color, pos), (moves, cos) in zip(chunks, want):
            if (color == pins._MOVING_PIN) != moves:
                wrong.append((label, "color", tuple(color)))
            if not deform and not numpy.allclose(pos, numpy.array(cos), atol=1e-5):
                wrong.append((label, "position"))
    expected = {"4 pins": 1, "16 pins": 1, "16 pins x3": 1}
    dh.record("A_one_product_per_object",
              all(row["products"] == expected[row["case"]]
                  for row in rows if row["case"] in expected) and not unequal,
              {"rows": rows, "unequal": unequal})
    dh.record("D_deformed_object_is_read_once",
              mesh_reads["4 pins, deformed"] == mesh_reads["16 pins, deformed"] == 2,
              {"mesh_reads": mesh_reads})
    dh.record("B_dots_are_where_they_were", not wrong, {"wrong": wrong[:4]})

    # ----- C -----
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    group = dh.api.solver.create_group("GC", "SHELL")
    obj = make_object("OC", 4, (0.0, 0.0, 1.0))
    group.add(obj.name)
    pinned(group, obj, 4)
    obj.vertex_groups.remove(obj.vertex_groups["P1"])
    obj.vertex_groups["P2"].remove([6, 7, 8, 9])
    data = build()
    dh.record("C_empty_and_missing_pins", len(calls) <= 1 and len(data._chunks) == 2,
              {"products": len(calls), "chunks": len(data._chunks)})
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
