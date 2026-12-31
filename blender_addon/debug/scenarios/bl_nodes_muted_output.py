# File: scenarios/bl_nodes_muted_output.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A muted Solver Output node applies nothing, and Apply and Check say why.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_muted_is_refused", "B_unmuted_applies")

_DRIVER_BODY = r"""
try:
    sheets(1)
    graph("G", [node("o", "objects", names="Cloth0"), node("a", "group", name="a")],
          [("o.objects", "a.objects"), ("a.group", "Setup.groups")])
    bpy.data.node_groups["G"].nodes["Setup"].mute = True
    applied = tool("apply_node_graph", name="G")
    checked = tool("check_node_graph", name="G")
    record("A_muted_is_refused", applied.get("status") == "error" and "muted" in applied.get("message", "")
           and "muted" in str(checked.get("errors")) and not groups(), {"applied": applied, "checked": checked})
    bpy.data.node_groups["G"].nodes["Setup"].mute = False
    must("apply_node_graph", name="G")
    record("B_unmuted_applies", list(groups()) == ["a"], {"groups": list(groups())})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
