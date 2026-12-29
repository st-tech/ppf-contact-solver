# File: scenarios/bl_nodes_action_menu.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The All Actions menu in a real Blender: each category menu is registered,
# each entry adds an Action node with that tool chosen, and the node has the
# inputs the tool requires and offers the rest.
#
# Pure add-on scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_every_category_menu_is_registered",
    "B_every_offered_tool_makes_a_node_with_its_inputs",
    "C_the_node_tools_list_the_same_menu",
)

_DRIVER_BODY = r"""
try:
    editor, tree_mod = mod("nodes.editor"), mod("nodes.tree")
    catalog = mod("nodes.facts").catalog()
    menu = mod("nodes.catalog").ACTION_MENU
    missing = [c for c, _ in menu if not hasattr(bpy.types, editor._action_menu_name(c))]
    record("A_every_category_menu_is_registered", not missing and bool(menu), {"missing": missing})

    tree = bpy.data.node_groups.new("Actions", tree_mod.TREE_ID)
    wrong = []
    for _, tools in menu:
        for name in tools:
            try:
                added = tree.nodes.new(tree_mod.NODE_PREFIX + "action")
                added.p_tool = name
                rows = catalog.inputs("action", added.props())
                held = {s.identifier for s in added.inputs}
                required = {n for n, s in rows.items() if not s.optional}
                offered = {s.name for s in added.addable()}
                if not required <= held or held | offered != set(rows):
                    wrong.append((name, sorted(required - held)))
                tree.nodes.remove(added)
            except Exception as exc:
                wrong.append((name, repr(exc)))
    record("B_every_offered_tool_makes_a_node_with_its_inputs", not wrong, {"wrong": wrong[:10]})

    listed = must("list_node_types")["actions"]
    record("C_the_node_tools_list_the_same_menu", listed == {c: list(t) for c, t in menu}, {"listed": sorted(listed)})
except Exception as exc:
    failed(exc)
"""

def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
