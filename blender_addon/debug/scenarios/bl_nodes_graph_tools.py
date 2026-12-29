# File: scenarios/bl_nodes_graph_tools.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The graph tools an agent uses to build a node graph.
#
#   A. every_type_and_tool_describes_itself: get_node_type answers for each node
#      type under each choice of its properties, and for an action of every tool.
#   B. every_node_can_be_made: a graph with one node of each type reads back as
#      it was written.
#   C. edits_are_all_or_nothing: a batch whose last edit is wrong changes nothing.
#   D. bad_graphs_are_refused_by_node: an unknown type, input, link kind, value
#      past its limit and a loop each name the node.
#   E. a_subgraph_acts_as_its_nodes: a value and a group passed through one.
#   F. hand_made_groups_are_left_alone: an object in one is refused, and the
#      group is still there after another graph's Apply.
#   G. a_refused_step_is_reported_and_resumed: what came before it stays, and
#      the next Apply goes on.
#   H. undo_takes_an_apply_back: one step, record included.
#   I. graphs_survive_save_and_open: the graph and its record, so nothing is
#      planned after opening the file.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_every_type_and_tool_describes_itself",
    "B_every_node_can_be_made",
    "C_edits_are_all_or_nothing",
    "D_bad_graphs_are_refused_by_node",
    "E_a_subgraph_acts_as_its_nodes",
    "F_hand_made_groups_are_left_alone",
    "G_a_refused_step_is_reported_and_resumed",
    "H_undo_takes_an_apply_back",
    "I_graphs_survive_save_and_open",
)

_DRIVER_BODY = r"""
try:
    sheets()
    facts = mod("nodes.facts")
    catalog = facts.catalog()
    bad, asked = [], 0
    for kind in catalog.types.values():
        for props in [{}] + [{p.name: c} for p in kind.props for c in p.choices]:
            asked += 1
            if tool("get_node_type", type=kind.id, props=props).get("status") == "error":
                bad.append([kind.id, props])
    for name in catalog.facts.tool_names():
        asked += 1
        if tool("get_node_type", type="action", props={"tool": name}).get("status") == "error":
            bad.append(["action", name])
    record("A_every_type_and_tool_describes_itself", asked > 300 and not bad, {"asked": asked, "bad": bad[:6]})

    must("create_node_graph", name="Inner", graph={"nodes": [node("Setup", "output")]})
    every = [node("n " + k, k, {"graph": "Inner"} if k == "subgraph" else {}) for k in catalog.types if k != "output"]
    graph("Every", every, [])
    back = must("get_node_graph", name="Every")["graph"]
    again = tool("set_node_graph", name="Every", graph=back)
    record("B_every_node_can_be_made",
           len(back["nodes"]) == len(catalog.types) and again.get("status") != "error"
           and must("get_node_graph", name="Every")["graph"] == back, {"nodes": len(back["nodes"]), "again": again})

    graph("G", [node("o", "objects", names="Cloth0"), node("m", "material", {"object_type": "SHELL"}, friction=0.2),
                node("g", "group", name="One")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups")])
    before = must("get_node_graph", name="G")["graph"]
    reply = tool("edit_node_graph", name="G", edits=[
        {"op": "add", "node": node("extra", "float", value=1.0)}, {"op": "set", "id": "m", "values": {"friction": 0.4}},
        {"op": "link", "from": "extra.value", "to": "m.nothing"}])
    record("C_edits_are_all_or_nothing",
           reply.get("status") == "error" and must("get_node_graph", name="G")["graph"] == before, {"reply": reply})

    refusals = {}
    for label, edits, needle in (
        ("type", [{"op": "add", "node": {"id": "x", "type": "nope"}}], "nope"),
        ("input", [{"op": "set", "id": "m", "values": {"nope": 1}}], "nope"),
        ("kind", [link("o.objects", "g.material")], "g.material"),
        ("limit", [{"op": "set", "id": "m", "values": {"friction": 7.0}}], "friction"),
        ("loop", [{"op": "add", "node": node("a", "math")}, {"op": "add", "node": node("b", "math")},
                  link("a.value", "b.a"), link("b.value", "a.a")], "loop"),
    ):
        reply = tool("edit_node_graph", name="G", edits=edits)
        refusals[label] = reply.get("status") == "error" and needle in reply["message"]
        if not refusals[label]:
            refusals[label + " said"] = str(reply)[:300]
    record("D_bad_graphs_are_refused_by_node", all(refusals.values()) and len(refusals) == 5, refusals)

    must("create_node_graph", name="Cloth kit", graph={"nodes": [
        node("in", "graph_input", {"name": "grip", "kind": "FLOAT"}), node("who", "objects", names="Cloth1"),
        node("m", "material", {"object_type": "SHELL"}), node("g", "group", name="Kit"),
        node("out", "graph_output", {"name": "made", "kind": "GROUP"})],
        "links": [["in.value", "m.friction"], ["who.objects", "g.objects"], ["m.material", "g.material"], ["g.group", "out.value"]]})
    edit("G", {"op": "add", "node": node("kit", "subgraph", {"graph": "Cloth kit"}, grip=0.6)}, link("kit.made", "Setup.groups"))
    must("apply_node_graph", name="G")
    kit = groups().get("Kit")
    grip = must("get_group_material_properties", group_uuid=kit["uuid"])["properties"]["friction"] if kit else None
    grip = grip["value"] if isinstance(grip, dict) else grip
    record("E_a_subgraph_acts_as_its_nodes",
           kit is not None and members(kit) == ["Cloth1"] and abs(grip - 0.6) < 1e-5 and not changes("G"), {"grip": grip})

    mine = must("create_group", name="By hand", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=mine, object_names=["Cloth2"])
    edit("G", {"op": "set", "id": "o", "values": {"names": "Cloth0, Cloth2"}})
    refused = must("check_node_graph", name="G")
    applied = tool("apply_node_graph", name="G")
    edit("G", {"op": "set", "id": "o", "values": {"names": "Cloth0"}})
    must("apply_node_graph", name="G")
    record("F_hand_made_groups_are_left_alone",
           not refused["valid"] and refused["errors"][0]["node"] == "g" and "By hand" in refused["errors"][0]["message"]
           and applied.get("status") == "error" and members(groups()["By hand"]) == ["Cloth2"], {"errors": refused["errors"]})

    # A tool may refuse what Check did not see, so the steps before it are
    # written by then. The refusal is put in the tool's place to make one.
    obj = bpy.data.objects["Cloth0"]
    obj.shape_key_add(name="Basis")
    obj.shape_key_add(name="Bent")
    edit("G", {"op": "add", "node": node("ref", "bend_reference", {"source": "SHAPE_KEY"}, name="Bent")},
         {"op": "add", "node": node("push", "velocity", frame=1, direction=[1.0, 0.0, 0.0], speed=1.0)},
         link("ref.setting", "g.settings"), link("push.setting", "g.settings"),
         {"op": "set", "id": "m", "values": {"bend_rest_angle_source": "FROM_REFERENCE"}})
    entry = _registry["set_bend_reference_shape_key"]
    real = entry["func"]
    entry["func"] = lambda args: {"status": "error", "message": "no shape key, says the test"}
    try:
        reply = tool("apply_node_graph", name="G")
    finally:
        entry["func"] = real
    uuid = groups()["One"]["uuid"]
    kept = must("list_velocity_keyframes", group_uuid=uuid, object_name="Cloth0")["keyframes"]
    must("apply_node_graph", name="G")
    record("G_a_refused_step_is_reported_and_resumed",
           reply.get("status") == "error" and "ref" in reply["message"] and len(kept) == 1 and not changes("G"),
           {"reply": reply, "kept": len(kept)})

    if not bpy.app.background:
        edit("G", {"op": "remove", "id": "kit"})
        store = mod("nodes.tree").scene_nodes
        record_before = store().record
        must("apply_node_graph", name="G")
        gone = "Kit" not in groups()
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            bpy.ops.ed.undo()
        record("H_undo_takes_an_apply_back",
               gone and "Kit" in groups() and store().record == record_before
               and "delete group 'Kit'" in changes("G"), {"groups": sorted(groups())})
        must("apply_node_graph", name="G")
    else:
        # headless-ok: a background Blender keeps no undo history to step through.
        record("H_undo_takes_an_apply_back", True, {"skipped": "background Blender has no undo history"})

    import os
    path = os.path.join(PROBE_DIR, "nodes_graph_tools.blend")
    before = must("get_node_graph", name="G")["graph"]
    bpy.ops.wm.save_as_mainfile(filepath=path)
    bpy.ops.wm.open_mainfile(filepath=path)
    record("I_graphs_survive_save_and_open",
           must("get_node_graph", name="G")["graph"] == before and changes("G") == []
           and must("list_node_graphs")["scene_graph"] == "G", {"planned": changes("G")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
