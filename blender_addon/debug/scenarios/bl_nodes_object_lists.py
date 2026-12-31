# File: scenarios/bl_nodes_object_lists.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The object lists of an action or a finished view node hold their objects.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_text_becomes_rows",
    "B_a_rename_is_followed",
    "C_an_object_list_wires_in",
    "D_saved_text_loads",
    "E_row_buttons",
    "F_blank_and_empty",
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


    graph("G", [action("a", "scan_meshes", object_names="Cloth0, Cloth1"),
                action("b", "arrange_on", collider=["Floor"], layers="Cloth1, Cloth0"),
                node("v", "finished_view", firm=[])], [("a.then", "b.after"), ("b.then", "Setup.actions")])
    sock = inp("G", "a", "object_names")
    record("A_text_becomes_rows", [r.object.name for r in sock.object_rows] == ["Cloth0", "Cloth1"]
           and held("G", "a")["object_names"] == ["Cloth0", "Cloth1"] and held("G", "b")["collider"] == ["Floor"],
           {"a": held("G", "a"), "b": held("G", "b")})
    bpy.data.objects["Cloth0"].name = "Shirt"
    settle()
    record("B_a_rename_is_followed", held("G", "a")["object_names"] == ["Shirt", "Cloth1"]
           and held("G", "b")["layers"] == ["Cloth1", "Shirt"] and errors("G") == [],
           {"a": held("G", "a"), "b": held("G", "b"), "errors": errors("G")})
    graph("W", [node("o", "objects", names="Cloth1, Cloth2"), action("a", "scan_meshes")],
          [("o.objects", "a.object_names"), ("a.then", "Setup.actions")])
    evaluated = mod("nodes.service").evaluated(tree_mod.find_tree("W"))
    got = [s["args"].get("object_names") for s in evaluated.actions]
    record("C_an_object_list_wires_in", got == [["Cloth1", "Cloth2"]] and not evaluated.errors,
           {"got": got, "errors": [e["message"] for e in evaluated.errors]})
    with tree_mod.writing():
        sock = inp("G", "a", "object_names")
        sock.object_rows.clear()
        sock.value = "Cloth2, Cloth1"
    pickers.load()
    bpy.data.objects["Cloth2"].name = "Coat"
    settle()
    record("D_saved_text_loads", held("G", "a")["object_names"] == ["Coat", "Cloth1"], held("G", "a"))
    bpy.ops.object.select_all(action="DESELECT")
    bpy.data.objects["Shirt"].select_set(True)
    editor = mod("nodes.editor")
    sock = inp("G", "a", "object_names")
    added = pickers.add_objects(sock, [bpy.data.objects["Shirt"]])
    record("E_row_buttons", added == 1 and held("G", "a")["object_names"] == ["Coat", "Cloth1", "Shirt"],
           held("G", "a"))
    record("F_blank_and_empty", held("G", "v")["firm"] == [] and "objects" not in held("G", "b"),
           {"v": held("G", "v"), "b": held("G", "b")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
