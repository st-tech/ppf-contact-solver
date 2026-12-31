# File: scenarios/bl_nodes_built_selection.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Nodes a tool makes arrive unselected, so dragging or deleting one node does
# not act on the whole graph.
#
#   A. create_leaves_no_node_selected: create_node_graph and Graph from Scene.
#   B. edit_keeps_the_selection: an edit that adds a node leaves the selection
#      the user made as it was.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_create_leaves_no_node_selected", "B_edit_keeps_the_selection")

_DRIVER_BODY = r"""
try:
    sheets(1)

    def selected(name):
        return sorted(n.name for n in bpy.data.node_groups[name].nodes if n.select)

    must("create_node_graph", name="Made", graph={
        "nodes": [{"id": "Sheet", "type": "objects", "values": {"names": "Cloth0"}},
                  {"id": "Cloth", "type": "group"}, {"id": "Setup", "type": "output"}],
        "links": [["Sheet.objects", "Cloth.objects"], ["Cloth.group", "Setup.groups"]]})
    made = selected("Made")
    must("apply_node_graph", name="Made")
    must("node_graph_from_scene", name="Read")
    read = selected("Read")
    record("A_create_leaves_no_node_selected", not made and not read, {"made": made, "read": read})

    bpy.data.node_groups["Made"].nodes["Cloth"].select = True
    must("edit_node_graph", name="Made", edits=[{"op": "add", "node": {"id": "Extra", "type": "float"}}])
    kept = selected("Made")
    record("B_edit_keeps_the_selection", kept == ["Cloth"], {"selected": kept})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
