# File: scenarios/bl_nodes_held_names.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Groups, fluid simulators, pins and materials named by an input follow a rename.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_group_follows",
    "B_groups_follow",
    "C_pin_is_offered_and_follows",
    "D_uuid_stays",
    "E_saved_text_binds",
    "F_material_and_sim_follow",
    "G_a_shared_name_keeps_the_group",
    "H_every_simulator_name_follows",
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


    bpy.data.objects["Cloth0"].vertex_groups.new(name="Corner").add([0, 1], 1.0, "REPLACE")
    uid = must("create_group", type="SHELL", name="Cloth")["group_uuid"]
    must("add_objects_to_group", group_uuid=uid, object_names=["Cloth0"])
    must("add_fluid_sim", name="Air")
    bpy.data.materials.new("Thread")
    graph("G", [action("a", "copy_material_parameters", group_uuid="Cloth"),
                action("b", "set_force_field_targets", source="GROUPS", group_uuids="Cloth"),
                action("c", "add_pin_keyframe", group_uuid=uid, vertex_group_identifier="Cloth0::Corner"),
                node("t", "topstitch", material="Thread"),
                action("s", "remove_fluid_sim", name="Air")],
          [("a.then", "b.after"), ("b.then", "c.after"), ("c.then", "s.after"), ("s.then", "Setup.actions")])
    offered = pickers.suggestions(tree_mod.find_tree("G").nodes["c"], "vertex_group_identifier", "pin")
    groups_of = mod("models.groups")
    groups_of.get_active_group_by_uuid(bpy.context.scene, uid).name = "Fabric"
    record("A_group_follows", held("G", "a")["group_uuid"] == "Fabric", held("G", "a"))
    settle()
    record("B_groups_follow", held("G", "b")["group_uuids"] == ["Fabric"] and inp("G", "b", "group_uuids").value == "Fabric",
           held("G", "b"))
    bpy.data.objects["Cloth0"].name = "Shirt"
    bpy.data.objects["Shirt"].vertex_groups["Corner"].name = "Hem"
    settle()
    record("C_pin_is_offered_and_follows", "Cloth0::Corner" in offered
           and held("G", "c")["vertex_group_identifier"] == "Shirt::Hem", {"offered": offered, "c": held("G", "c")})
    record("D_uuid_stays", held("G", "c")["group_uuid"] == uid, held("G", "c"))
    with tree_mod.writing():
        s = inp("G", "a", "group_uuid")
        s.ref, s.value = "", "Fabric"
    pickers.load()
    groups_of.get_active_group_by_uuid(bpy.context.scene, uid).name = "Wool"
    settle()
    record("E_saved_text_binds", held("G", "a")["group_uuid"] == "Wool", held("G", "a"))
    bpy.data.materials["Thread"].name = "Silk"
    state = groups_of.get_addon_data(bpy.context.scene).state
    state.fluid_sims[0].name = "Wind"
    settle()
    record("F_material_and_sim_follow", held("G", "t")["material"] == "Silk" and held("G", "s")["name"] == "Wind",
           {"t": held("G", "t"), "s": held("G", "s")})

    # A name two groups carry names neither, so the input holds the UUID.
    other = must("create_group", type="SHELL", name="Body")["group_uuid"]
    of = lambda u: groups_of.get_active_group_by_uuid(bpy.context.scene, u)
    of(uid).name = "Body"
    settle()
    shared = held("G", "a")["group_uuid"], held("G", "b")["group_uuids"]
    of(uid).name = "Silk2"
    of(other).name = "Silk2"
    of(other).name = "Else"
    settle()
    record("G_a_shared_name_keeps_the_group", shared == (uid, [uid])
           and held("G", "a")["group_uuid"] in (uid, "Silk2") and held("G", "b")["group_uuids"] in ([uid], ["Silk2"]),
           {"shared": shared, "a": held("G", "a"), "b": held("G", "b")})
    graph("H", [action("g", "get_fluid_grid", name="Wind")], [("g.then", "Setup.actions")])
    settle()
    state.fluid_sims[0].name = "Gale"
    settle()
    record("H_every_simulator_name_follows", held("H", "g")["name"] == "Gale", held("H", "g"))
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
