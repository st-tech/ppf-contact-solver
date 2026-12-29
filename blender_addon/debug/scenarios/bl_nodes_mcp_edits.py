# File: scenarios/bl_nodes_mcp_edits.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the graph tools change, and what they leave alone.
#
#   A. a_link_edit_keeps_reroutes: a reroute the artist drew on one input is
#      still there after another input is linked, and goes when its own input
#      is relinked.
#   B. rename_follows_its_users: rename_node_graph renames the graph, its
#      Subgraph users and the map shown; a taken or blank name is refused.
#   C. delete_takes_its_map_down: deleting the graph whose map is shown hides
#      it, and the reply names the graphs that used it.
#   D. malformed_input_is_named: wrong JSON types are refused in the graph's
#      words, with nothing created.
#   E. unknown_map_names_are_refused: get_node_maps of a node or input the
#      graph does not have.
#   F. linked_graph_is_read_only: a graph linked from another file is read,
#      and every change of it is refused.
#   H. list_nodes_give_their_names: check_node_graph reports what a find
#      node lists, wired into nothing, and empty for one that matches none.
#   G. linked_scene_takes_no_apply: a direct apply (Auto Apply, the Python
#      API) refuses a linked scene and writes nothing.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_link_edit_keeps_reroutes",
    "B_rename_follows_its_users",
    "C_delete_takes_its_map_down",
    "D_malformed_input_is_named",
    "E_unknown_map_names_are_refused",
    "F_linked_graph_is_read_only",
    "G_linked_scene_takes_no_apply",
    "H_list_nodes_give_their_names",
)

_DRIVER_BODY = r"""
import os
import tempfile

try:
    sheets()
    window = bpy.context.window

    # ----- A --------------------------------------------------------
    graph("Lay", [node("V", "math"), node("W", "math"), node("M", "math")],
          [("V.value", "M.a")])
    tree = bpy.data.node_groups["Lay"]
    reroute = tree.nodes.new("NodeReroute")
    reroute.name = "Mine"
    tree.links.clear()
    tree.links.new(tree.nodes["V"].outputs[0], reroute.inputs[0])
    tree.links.new(reroute.outputs[0], tree.nodes["M"].inputs[0])

    def into(name, index):
        return [l.from_node.name for l in tree.nodes[name].inputs[index].links]

    edit("Lay", link("W.value", "M.b"))
    kept = (into("M", 0), into("M", 1), "Mine" in tree.nodes)
    edit("Lay", link("W.value", "M.a"))
    moved = into("M", 0)
    record("A_a_link_edit_keeps_reroutes",
           kept == (["Mine"], ["W"], True) and moved == ["W"],
           {"kept": kept, "moved": moved})

    # ----- B --------------------------------------------------------
    # A graph used as a subgraph has no Solver Output of its own.
    must("create_node_graph", name="Inner",
         graph={"nodes": [node("Out", "graph_output", {"name": "R"})]})
    graph("Outer", [node("Sub", "subgraph", {"graph": "Inner"})], [])
    graph("Maps", [node("O", "objects", names="Cloth0"),
                   node("Mat", "material", {"object_type": "SHELL"}, bend=2.0),
                   node("G", "group", name="One")],
          [("O.objects", "G.objects"), ("Mat.material", "G.material"),
           ("G.group", "Setup.groups")])
    edit("Maps", {"op": "recipe", "recipe": "hem", "to": "Mat.bend"})
    must("show_node_map", name="Maps", socket="bend")
    shown = mod("nodes.map_view").shown
    inner = must("rename_node_graph", name="Inner", new_name="Deep")
    maps = must("rename_node_graph", name="Maps", new_name="Mapped")
    used = must("get_node_graph", name="Outer")["graph"]["nodes"]
    refused = [tool("rename_node_graph", name="Deep", new_name=n).get("status")
               for n in ("Outer", " ", "x" * 64)]
    record("B_rename_follows_its_users",
           inner["subgraph_users"] == ["Outer"]
           and [n["props"].get("graph") for n in used if n["type"] == "subgraph"] == ["Deep"]
           and must("check_node_graph", name="Outer")["valid"]
           and maps["name"] == "Mapped" and mod("nodes.map_view").shown_tree().name == "Mapped"
           and refused == ["error"] * 3 and "Deep" in bpy.data.node_groups,
           {"inner": inner, "shown": shown.get("tree"), "refused": refused})

    # ----- C --------------------------------------------------------
    gone = must("delete_node_graph", name="Mapped")
    users = must("delete_node_graph", name="Deep")
    record("C_delete_takes_its_map_down",
           not shown and not mod("nodes.map_view")._handlers
           and "subgraph_users" not in gone and users.get("subgraph_users") == ["Outer"],
           {"shown": shown.get("tree"), "gone": gone, "users": users})

    # ----- D --------------------------------------------------------
    out = node("Setup", "output")
    bad = {
        "nodes": {"nodes": 5},
        "links": {"nodes": [out], "links": 3},
        "values": {"nodes": [dict(out, values=[1])]},
        "props": {"nodes": [dict(out, props=[1])]},
        "location": {"nodes": [dict(out, location=["x", "y"])]},
        "type": {"nodes": [dict(out, type=["output"])]},
    }
    said = {k: tool("create_node_graph", name="Bad", graph=v) for k, v in bad.items()}
    edits = {
        "set values": {"op": "set", "id": "Setup", "values": [1]},
        "remove id": {"op": "remove", "id": ["Setup"]},
        "rename to": {"op": "rename", "id": "Setup", "to": 5},
    }
    said.update({k: tool("edit_node_graph", name="Lay", edits=[v]) for k, v in edits.items()})
    record("D_malformed_input_is_named",
           all(v.get("status") == "error" and "failed:" not in v["message"]
               for v in said.values()) and "Bad" not in bpy.data.node_groups,
           {k: v.get("message") for k, v in said.items()})

    # ----- E --------------------------------------------------------
    no_node = tool("get_node_maps", name="Lay", node="Nope")
    no_socket = tool("get_node_maps", name="Lay", socket="nope")
    none = tool("get_node_maps", name="Lay", node="M")
    record("E_unknown_map_names_are_refused",
           no_node.get("status") == "error" and "Nope" in no_node["message"]
           and no_socket.get("status") == "error" and "nope" in no_socket["message"]
           and none.get("maps") == [],
           {"node": no_node, "socket": no_socket, "none": none})

    # ----- H --------------------------------------------------------
    graph("Found", [node("F", "find_objects", pattern="Cloth*"),
                    node("N", "find_objects", pattern="Nope*")], [])
    lists = must("check_node_graph", name="Found").get("lists")
    record("H_list_nodes_give_their_names",
           lists == {"F": ["Cloth0", "Cloth1", "Cloth2"], "N": []}, {"lists": lists})

    # ----- F and G ---------------------------------------------------
    graph("Shared", [node("O", "objects", names="Cloth1"),
                     node("G", "group", name="Two")],
          [("O.objects", "G.objects"), ("G.group", "Setup.groups")])
    path = os.path.join(tempfile.mkdtemp(), "lib.blend")
    made = bpy.data.scenes.new("LS")
    made.collection.objects.link(bpy.data.objects["Cloth1"])
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    bpy.data.scenes.remove(made)
    bpy.data.node_groups.remove(bpy.data.node_groups["Shared"])
    with bpy.data.libraries.load(path, link=True) as (source, target):
        target.node_groups = ["Shared"]
        target.scenes = ["LS"]
    calls = {
        "set": ("set_node_graph", {"graph": {"nodes": [out]}}),
        "edit": ("edit_node_graph", {"edits": []}),
        "rename": ("rename_node_graph", {"new_name": "Mine"}),
        "delete": ("delete_node_graph", {}),
        "auto": ("set_node_graph_auto_apply", {"enabled": True}),
    }
    said = {k: tool(n, name="Shared", **a) for k, (n, a) in calls.items()}
    read = tool("get_node_graph", name="Shared")
    linked = bpy.data.node_groups.get("Shared")
    record("F_linked_graph_is_read_only",
           linked is not None and linked.library is not None and not linked.auto_apply
           and read.get("status") == "success"
           and all(v.get("status") == "error" and "linked" in v["message"] for v in said.values()),
           {k: v.get("message") for k, v in said.items()})

    scene = next(s for s in bpy.data.scenes if s.library is not None)
    window.scene = scene
    bpy.context.view_layer.update()
    groups_of = mod("models.groups")
    before = len(list(groups_of.iterate_active_object_groups(scene)))
    said_apply = ""
    if linked is not None:
        try:
            mod("nodes.service").apply(linked, scene=bpy.context.scene)
        except mod("nodes.graph").GraphError as exc:
            said_apply = str(exc)
    record("G_linked_scene_takes_no_apply",
           bpy.context.scene.library is not None and "linked" in said_apply
           and len(list(groups_of.iterate_active_object_groups(scene))) == before,
           {"said": said_apply, "scene": bpy.context.scene.name})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
