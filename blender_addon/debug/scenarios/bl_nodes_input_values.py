# File: scenarios/bl_nodes_input_values.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Lists of numbers are typed as text, and a number input starts at what the
# add-on starts it at, or holds nothing until it is given.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_numbers_as_text",
    "B_starts_at_the_panel_value",
    "C_no_start_is_required",
    "D_optional_gives_nothing",
    "E_set_button",
    "F_a_value_left_out_is_not_kept",
)

_DRIVER_BODY = r"""
try:
    sheets()
    tree_mod, pickers = mod("nodes.tree"), mod("nodes.pickers")

    def inp(graph_name, node_id, name):
        return next(s for s in tree_mod.find_tree(graph_name).nodes[node_id].inputs if s.identifier == name)

    def held(graph_name, node_id):
        rows = must("get_node_graph", name=graph_name)["graph"]["nodes"]
        return next(n for n in rows if n["id"] == node_id)["values"]

    def settle():
        bpy.context.view_layer.update()
        pickers.follow()

    def action(node_id, tool_name, **values):
        return node(node_id, "action", {"tool": tool_name}, **values)

    def errors(graph_name):
        return [e["message"] for e in must("check_node_graph", name=graph_name)["errors"]]


    graph("G", [action("a", "create_vertex_group", object_name="Cloth0", name="Edge", indices="0, 1 2"),
                action("b", "set_save_checkpoint_frames", frames="20, 21")],
          [("a.then", "b.after"), ("b.then", "Setup.actions")])
    record("A_numbers_as_text", held("G", "a")["indices"] == [0, 1, 2] and held("G", "b")["frames"] == [20, 21]
           and errors("G") == [], {"a": held("G", "a"), "b": held("G", "b"), "errors": errors("G")})
    graph("H", [action("c", "set_console_max_lines"), node("f", "fluid_sim", name="Air")],
          [("c.then", "Setup.actions")])
    tree = tree_mod.find_tree("H")
    tree.nodes["f"].rebuild(("cell_size",))
    record("B_starts_at_the_panel_value", held("H", "c") == {"max_console_lines": 60}
           and abs(held("H", "f").get("cell_size", 0) - 0.02) < 1e-6, {"c": held("H", "c"), "f": held("H", "f")})
    graph("I", [action("r", "remove_pin_operation", group_uuid="x", vertex_group_identifier="Cloth0::Edge")],
          [("r.then", "Setup.actions")])
    said = errors("I")
    record("C_no_start_is_required", "index" not in held("I", "r") and any("index" in m for m in said),
           {"values": held("I", "r"), "errors": said})
    graph("J", [node("s", "seam")], [])
    tree_mod.find_tree("J").nodes["s"].rebuild(("fold_angle",))
    record("D_optional_gives_nothing", "fold_angle" not in held("J", "s"), held("J", "s"))
    bpy.ops.ppf_nodes.set_value  # registered
    sock = inp("I", "r", "index")
    sock.value = 1
    record("E_set_button", held("I", "r").get("index") == 1, held("I", "r"))

    # A graph set without a value holds none, whatever the input held before.
    rows = [("grainline", "angle", 0.5), ("fold_lines", "runs", "[[1, 2]]"), ("objects", "names", ["Cloth0"])]
    graph("K", [node("n%d" % i, kind, **{name: value}) for i, (kind, name, value) in enumerate(rows)], [])
    must("set_node_graph", name="K", graph={"nodes": [node("Setup", "output")] + [
        node("n%d" % i, kind) for i, (kind, _, _) in enumerate(rows)], "links": []})
    left = {name: held("K", "n%d" % i).get(name) for i, (_, name, _) in enumerate(rows)}
    record("F_a_value_left_out_is_not_kept", not any(left.values()), left)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
