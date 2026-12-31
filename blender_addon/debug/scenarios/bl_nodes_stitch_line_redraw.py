# File: scenarios/bl_nodes_stitch_line_redraw.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A stitch line drawn from a curve keeps the path it was drawn along when a
# graph read from the scene is applied, so that drawing the curve again adds no
# second line.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_drawn", "B_kept_after_apply", "C_drawn_again_is_the_same_line")

_DRIVER_BODY = r"""
try:
    sheets(1, cuts=8)
    uuid = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=uuid, object_names=["Cloth0"])
    curve = bpy.data.curves.new("Path", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(3)
    for point, co in zip(spline.points, ((-0.83, 0.11, 1.0), (-0.21, -0.52, 1.0), (0.33, 0.47, 1.0), (0.79, -0.17, 1.0))):
        point.co = (*co, 1.0)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Path", curve))
    first = must("add_stitch_line", object_name="Cloth0", curve_name="Path")
    mesh = bpy.data.objects["Cloth0"].data
    drawn = len(mesh.vertices)
    record("A_drawn", first["edge_count"] > 0, first)
    must("node_graph_from_scene", name="Read")
    line = next(n.name for n in bpy.data.node_groups["Read"].nodes if getattr(n, "type_id", "") == "stitch_line")
    edit("Read", {"op": "set", "id": line, "values": {"stretch": 1234.0}})
    must("apply_node_graph", name="Read")
    record("B_kept_after_apply", [row.stretch for row in bpy.data.objects["Cloth0"].ppf_stitch_lines] == [1234.0],
           {"changes": [r.stretch for r in bpy.data.objects["Cloth0"].ppf_stitch_lines]})
    must("add_stitch_line", object_name="Cloth0", curve_name="Path")
    lines = must("list_stitch_lines", object_name="Cloth0")["lines"]
    record("C_drawn_again_is_the_same_line", [l["name"] for l in lines] == [first["line"]] and len(mesh.vertices) == drawn,
           {"lines": [(l["name"], len(l["edges"])) for l in lines], "vertices": [drawn, len(mesh.vertices)]})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
