# File: scenarios/bl_nodes_material_reroute.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# A Material node wired to its group through a reroute takes the type the group
# is given, as one wired straight does, whichever of the two links is drawn
# last.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_retyped_through_a_reroute", "B_drawn_into_the_reroute", "C_reroute_drawn_into_the_group")

_DRIVER_BODY = r"""
try:
    sheets(1)
    graph("G", [node("Mat", "material"), node("o", "objects", names="Cloth0"), node("a", "group", name="a")],
          [("o.objects", "a.objects"), ("Mat.material", "a.material"), ("a.group", "Setup.groups")])
    tree = bpy.data.node_groups["G"]
    mat, group = tree.nodes["Mat"], tree.nodes["a"]
    dot = tree.nodes.new("NodeReroute")
    tree.links.remove(group.inputs["material"].links[0])
    tree.links.new(mat.outputs[0], dot.inputs[0])
    tree.links.new(dot.outputs[0], group.inputs["material"])
    group.p_object_type = "SOLID"
    applied = tool("apply_node_graph", name="G")
    record("A_retyped_through_a_reroute", mat.p_object_type == "SOLID" and applied.get("status") != "error",
           {"material": mat.p_object_type, "applied": applied})

    # Blender calls insert_link on the two nodes of a link dragged in the
    # editor, not for one made here; a reroute has none.
    for check, last in (("B_drawn_into_the_reroute", "material"), ("C_reroute_drawn_into_the_group", "group")):
        mat = tree.nodes.new(mod("nodes.tree").NODE_PREFIX + "material")
        group = tree.nodes.new(mod("nodes.tree").NODE_PREFIX + "group")
        group.p_object_type = "SOLID"
        dot = tree.nodes.new("NodeReroute")
        if last == "material":
            tree.links.new(dot.outputs[0], group.inputs["material"])
            mat.insert_link(tree.links.new(mat.outputs[0], dot.inputs[0]))
        else:
            tree.links.new(mat.outputs[0], dot.inputs[0])
            group.insert_link(tree.links.new(dot.outputs[0], group.inputs["material"]))
        record(check, mat.p_object_type == "SOLID", {"material": mat.p_object_type})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
