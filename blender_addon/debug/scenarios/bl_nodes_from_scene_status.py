# File: scenarios/bl_nodes_from_scene_status.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A graph just made from the scene is not "Edited since Apply": writing its
# nodes is no edit of the user's, and Apply has nothing to change. An edit of
# it after that says so.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_made_from_scene_is_applied", "B_an_edit_after_it_shows")

_DRIVER_BODY = r"""
try:
    sheets(1)
    graph("G", [node("o", "objects", names="Cloth0"), node("a", "group", name="a")],
          [("o.objects", "a.objects"), ("a.group", "Setup.groups")])
    must("apply_node_graph", name="G")
    must("node_graph_from_scene", name="Made")
    editor = mod("nodes.editor")
    tree = bpy.data.node_groups["Made"]

    def shown():
        bpy.context.view_layer.update()
        return [text for _icon, text in editor.status(bpy.context.scene, tree)]

    made = shown()
    record("A_made_from_scene_is_applied", made == ["Applied"], {"status": made})
    tree.nodes.new(tree.nodes[0].bl_idname)
    edited = shown()
    record("B_an_edit_after_it_shows", edited == ["Edited since Apply"], {"status": edited})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
