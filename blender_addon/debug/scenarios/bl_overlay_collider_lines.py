# File: scenarios/bl_overlay_collider_lines.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The invisible collider previews are rebuilt on every zoom step, played
# frame and object move. Their grids and wireframes are hundreds of lines
# each, built together in arrays.
#
#   A. lines_are_built_together: only the arrow shafts are thickened one line
#      at a time, and every grid, dash ring and wireframe is handed to the GPU
#      as one array, however many colliders there are.
#   B. corners_are_those_of_each_line: the arrays hold the corners
#      ``_line_to_tris`` gives line by line, a line of no length left out.
#
# The GPU calls are stood in for, so it runs headless too.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import math, traceback, types
import numpy as np
from mathutils import Vector
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import importlib
    api = importlib.import_module(pkg + ".ops.api").solver
    prefix = pkg + ".ui.dynamics.overlay_geometry."
    colliders = importlib.import_module(prefix + "colliders")
    primitives = importlib.import_module(prefix + "primitives")

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    handed = []
    singles = [0]
    real_line = primitives._line_to_tris

    def counted_line(*args):
        singles[0] += 1
        return real_line(*args)

    def keeping(shader, primitive, content):
        handed.append(content["pos"])
        return object()

    stand_in = types.SimpleNamespace(
        shader=types.SimpleNamespace(from_builtin=lambda name: None))
    saved = (colliders.gpu, colliders.batch_for_shader)
    colliders.gpu, colliders.batch_for_shader = stand_in, keeping
    primitives._line_to_tris = counted_line

    measured = []
    try:
        for count in (1, 3):
            api.clear_invisible_colliders()
            for i in range(count):
                api.add_wall((0.0, 0.0, -1.0 - i), (0.2, -0.3, 1.0))
                api.add_sphere((2.0, 0.0, float(i)), 1.0)
                api.add_sphere((-2.0, 0.0, float(i)), 0.5).hemisphere()
            handed.clear()
            singles[0] = 0
            colliders._build_collider_batches(10.0)
            arrays = [p for p in handed if isinstance(p, np.ndarray)]
            measured.append({
                "colliders": 3 * count,
                "one_at_a_time": singles[0],
                # One shaft a wall, six a sphere, five a hemisphere.
                "arrows": count * (1 + 6 + 5),
                "arrays": len(arrays),
                # Grid and four dash rings a wall, one wire a sphere.
                "expected_arrays": count * (5 + 1 + 1),
            })
    finally:
        colliders.gpu, colliders.batch_for_shader = saved
        primitives._line_to_tris = real_line
    check("A_lines_are_built_together",
          all(m["one_at_a_time"] == m["arrows"]
              and m["arrays"] == m["expected_arrays"] for m in measured),
          measured)

    def line_by_line(pairs, thickness):
        tris = []
        for a, b in pairs:
            tris.extend(real_line(a, b, thickness))
        return np.array(tris, dtype=np.float64).reshape(-1, 3)

    def same(got, want):
        return got.shape == want.shape and bool(
            np.abs(got - want).max(initial=0.0) <= 1e-5)

    segments, rings = 24, 16
    grid = primitives._sphere_grid(radius=1.3, segments=segments, rings=rings)
    pairs = [(grid[i][j], grid[i][(j + 1) % segments])
             for i in range(rings + 1) for j in range(segments)]
    pairs += [(grid[i][j], grid[i + 1][j])
              for j in range(segments) for i in range(rings)]
    wire = primitives._generate_sphere_wireframe(1.3, 0.02, segments, rings)
    want = line_by_line(pairs, 0.02)
    lines = [(Vector((0, 0, 0)), Vector((0, 0, 1))),
             (Vector((1, 1, 1)), Vector((1, 1, 1))),
             (Vector((1, 0, 0)), Vector((0, 0, 0.1))),
             (Vector((0, 0, 0)), Vector((0.3, -2.0, 0.0)))]
    mixed = primitives._segment_tris(
        [a for a, _ in lines], [b for _, b in lines], 0.05)
    check("B_corners_are_those_of_each_line",
          same(wire, want) and len(want) < 12 * len(pairs)
          and same(mixed, line_by_line(lines, 0.05)) and len(mixed) == 36,
          {"wire": len(wire), "want": len(want), "mixed": len(mixed)})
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
