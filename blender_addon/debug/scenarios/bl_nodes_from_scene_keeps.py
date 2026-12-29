# File: scenarios/bl_nodes_from_scene_keeps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A stitch line has a color of its own, which Graph from Scene keeps.
#
#   A. a_stitch_line_keeps_its_color: the rebuilt line has the color set.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_a_stitch_line_keeps_its_color",)

_DRIVER_BODY = r"""
try:
    sheets(1)

    shirt = must("create_group", name="Shirt", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=shirt, object_names=["Cloth0"])
    must("add_stitch_line", object_name="Cloth0", edges=[[0, 1, 2]], name="Hem", color=[0.25, 0.5, 0.75])
    must("node_graph_from_scene", name="Third")
    planned = changes("Third")
    must("remove_stitch_line", object_name="Cloth0", line="Hem")
    reply = tool("apply_node_graph", name="Third")
    lines = must("list_stitch_lines", object_name="Cloth0")["lines"]
    record("A_a_stitch_line_keeps_its_color",
           not planned and reply.get("status") != "error" and len(lines) == 1
           and [round(c, 4) for c in lines[0]["color"]] == [0.25, 0.5, 0.75] and not changes("Third"),
           {"planned": planned, "reply": reply.get("message"), "lines": lines})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
