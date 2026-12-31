# File: scenarios/bl_nodes_agent.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an agent learns from the graph tools, so that it never takes a graph
# that does nothing, or writes junk, for one that worked.
#
#   A. unset_values_are_refused_or_warned: a new collision window is valid,
#      an action with no container is an error; a velocity with no speed
#      and a group not wired to the output are warnings.
#   B. edits_report_what_they_did: a recipe names the nodes it added, a change
#      of type names what it dropped, and an error names its edit.
#   C. kept_places: a graph set without locations keeps the nodes it had
#      where they stand, and arrange lays them out by their links.
#   D. a_failed_apply_says_what_it_wrote.
#   E. discovery: the list names inputs, one type is read in part, required
#      inputs are marked, and a near name is offered.
#   F. map_values_come_in_pages.
#   G. action_arguments: a list is a list of names, the rest is checked as the
#      tool checks it before a run, and a socket saved as JSON keeps its value.
#   H. misplaced_names: a property given as a value or linked to, and an input
#      given as a property, are refused with where they go.
#   I. varying_values: a value per vertex or over time wired where one value is
#      taken names that input.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_unset_values_are_refused_or_warned",
    "B_edits_report_what_they_did",
    "C_kept_places",
    "D_a_failed_apply_says_what_it_wrote",
    "E_discovery",
    "F_map_values_come_in_pages",
    "G_action_arguments",
    "H_misplaced_names",
    "I_varying_values",
)

_DRIVER_BODY = r"""
try:
    sheets()

    def cloth(extra, links):
        return ([node("O", "objects", names="Cloth0"), node("G", "group", name="One")] + extra,
                [("O.objects", "G.objects"), ("G.group", "Setup.groups")] + links)

    # ----- A --------------------------------------------------------
    graph("Window", *cloth([node("W", "collision_window")], [("W.setting", "G.settings")]))
    window = must("check_node_graph", name="Window")
    graph("Act", [node("C", "action", {"tool": "connect_docker"})], [("C.then", "Setup.actions")])
    action = must("check_node_graph", name="Act")
    graph("Rest", *cloth([node("V", "velocity")], [("V.setting", "G.settings")]))
    rest = must("check_node_graph", name="Rest")
    graph("Loose", [node("O", "objects", names="Cloth0"), node("G", "group", name="One")],
          [("O.objects", "G.objects")])
    loose = must("check_node_graph", name="Loose")
    record("A_unset_values_are_refused_or_warned",
           window["valid"] and not action["valid"] and "container" in action["errors"][0]["message"]
           and rest["valid"] and any("at rest" in w["message"] for w in rest["warnings"])
           and loose["valid"] and [w["node"] for w in loose["warnings"]] == ["G"],
           {"window": window["errors"], "action": action["errors"], "rest": rest["warnings"],
            "loose": loose["warnings"]})

    # ----- B --------------------------------------------------------
    graph("Edit", *cloth([node("M", "material", {"object_type": "SHELL"}, bend=2.0)],
                         [("M.material", "G.material")]))
    made = edit("Edit", {"op": "recipe", "recipe": "hem", "to": "M.bend"})
    solid = edit("Edit", {"op": "set", "id": "M", "props": {"object_type": "SOLID"}})
    bad = tool("edit_node_graph", name="Edit", edits=[
        {"op": "set", "id": "M", "values": {"friction": 0.1}}, link("M.material", "G.mat")])
    record("B_edits_report_what_they_did",
           made.get("added") == ["Edge", "Range"]
           and solid.get("dropped") == ["link Range.value to M.bend"]
           and bad.get("status") == "error"
           and "edit 1: " in bad["message"],
           {"made": made, "solid": solid, "bad": bad.get("message")})

    # ----- C --------------------------------------------------------
    graph("Place", *cloth([], []))
    edit("Place", {"op": "set", "id": "O", "location": [-2000.0, 500.0]})
    held = must("get_node_graph", name="Place")["graph"]
    bare = {"nodes": [{k: v for k, v in n.items() if k != "location"} for n in held["nodes"]],
            "links": held["links"]}
    must("set_node_graph", name="Place", graph=bare)

    def at(graph_name):
        return {n["id"]: n["location"] for n in must("get_node_graph", name=graph_name)["graph"]["nodes"]}

    kept = at("Place")
    edit("Place", {"op": "arrange"})
    laid = at("Place")
    record("C_kept_places",
           kept["O"] == [-2000.0, 500.0] and laid["O"] != kept["O"]
           and laid["O"][0] < laid["G"][0] < laid["Setup"][0],
           {"kept": kept, "laid": laid})

    # ----- D --------------------------------------------------------
    apply_mod = mod("nodes.apply")

    def refuse():
        raise mod("nodes.graph").GraphError("no")

    planner = type("P", (), {})()
    planner.steps = [apply_mod.Step("make the first", lambda: None, "a"),
                     apply_mod.Step("make the second", refuse, "b")]
    said = ""
    try:
        apply_mod.run_steps(planner)
    except mod("nodes.graph").GraphError as exc:
        said = str(exc)
    record("D_a_failed_apply_says_what_it_wrote",
           "could not make the second" in said and "kept: make the first" in said, {"said": said})

    # ----- E --------------------------------------------------------
    listed = must("list_node_types")["categories"]
    rows = {t["type"]: t for types in listed.values() for t in types}
    part = must("get_node_type", type="velocity", inputs=["frame", "where"])
    marked = {s["name"]: s.get("required", False) for s in part["inputs"]}
    near = [tool("get_node_type", type="velocty"),
            tool("get_node_type", type="action", props={"tool": "transfer"}),
            tool("get_node_type", type="velocity", inputs=["spede"])]
    record("E_discovery",
           "friction" in rows["material"]["inputs"] and rows["group"]["outputs"] == ["group"]
           and marked == {"where": False, "frame": True}
           and all(v.get("status") == "error" and "did you mean" in v["message"]
                   and "failed:" not in v["message"] for v in near),
           {"marked": marked, "near": [v.get("message") for v in near]})

    # ----- F --------------------------------------------------------
    graph("Page", *cloth([node("M", "material", {"object_type": "SHELL"}, bend=2.0)],
                         [("M.material", "G.material")]))
    edit("Page", {"op": "recipe", "recipe": "hem", "to": "M.bend"})

    def page(**more):
        return must("get_node_maps", name="Page", include_values=True, **more)["maps"][0]["objects"][0]

    whole, first, last = page(), page(limit=10), page(offset=20, limit=10)
    refused = tool("get_node_maps", name="Page", include_values=True, limit=0)
    record("F_map_values_come_in_pages",
           len(whole["values"]) == 25 and "next_offset" not in whole
           and first["values"] == whole["values"][:10] and first["next_offset"] == 10
           and last["values"] == whole["values"][20:] and "next_offset" not in last
           and refused.get("status") == "error",
           {"first": first, "last": last, "refused": refused})

    # ----- G --------------------------------------------------------
    def action(tool_name, **values):
        return node("A", "action", {"tool": tool_name}, **values)

    def checked(name, step):
        graph(name, [step], [("A.then", "Setup.actions")])
        return must("check_node_graph", name=name)

    bad = [checked("Args%d" % i, step) for i, step in enumerate((
        action("set_save_checkpoint_frames", frames="ten, 20"),
        action("set_group_material_properties", group_uuid="One", properties="friction"),
        action("add_objects_to_group", group_uuid="One")))]
    good = checked("Args", action("add_objects_to_group", group_uuid="One", object_names="Cloth1, Cloth2"))
    kept = must("get_node_graph", name="Args")["graph"]
    kept = next(n for n in kept["nodes"] if n["id"] == "A")["values"]["object_names"]
    none = checked("Empty", action("set_intersection_allowance_objects", group_uuid="One",
                                   allowance="self", object_names=[]))

    # A file saved while the input was a JSON text keeps what it held.
    tree = bpy.data.node_groups["Args"]
    step = tree.nodes["A"]
    step.inputs.remove(step.inputs["object_names"])
    old = step.inputs.new(mod("nodes.tree").SOCKET_PREFIX + "ANY", "Object Names", identifier="object_names")
    old.value = '["Cloth1", "Cloth2"]'
    step.rebuild()
    now = step.inputs["object_names"]
    record("G_action_arguments",
           [b["errors"][0]["socket"] if b["errors"] else None for b in bad]
           == ["frames", "properties", "object_names"]
           and good["valid"] and kept == ["Cloth1", "Cloth2"] and none["valid"]
           and now.kind == "STRING" and [r.shown for r in now.object_rows] == ["Cloth1", "Cloth2"],
           {"bad": [b["errors"] for b in bad], "good": good["errors"], "kept": kept, "none": none["errors"],
            "socket": [now.kind, [r.shown for r in now.object_rows]]})

    # ----- H --------------------------------------------------------
    def refused(name, *nodes, links=()):
        return tool("create_node_graph", name=name, graph={
            "nodes": list(nodes), "links": [list(k) for k in links]}).get("message", "")

    said = [refused("H0", node("E", "expression", expression="1")),
            refused("H1", node("M", "material", object_type="SHELL")),
            refused("H2", node("M", "material", {"friction": 0.1})),
            refused("H3", node("F", "float"), node("M", "math", {"operation": "ADD"}),
                    links=[("F.value", "M.operation")]),
            tool("get_node_type", type="material", inputs=["object_type"]).get("message", "")]
    record("H_misplaced_names",
           all("is a property of node type" in s and "in props" in s for s in said[:2] + said[3:])
           and "is an input of node type material" in said[2] and "in values" in said[2],
           {"said": said})

    # ----- I --------------------------------------------------------
    graph("Vertex", *cloth([node("P", "pin", {"source": "SELECTION"}), node("V", "vertex_info"),
                            node("S", "separate_xyz"), node("C", "compare")],
                           [("V.position", "S.vector"), ("S.x", "C.a"), ("C.result", "P.where"),
                            ("P.pin", "G.pins")]))
    vertex = must("check_node_graph", name="Vertex")["errors"]
    graph("Timed", *cloth([node("T", "time"), node("W", "collision_window")],
                          [("T.frame", "W.frame_start"), ("W.setting", "G.settings")]))
    timed = must("check_node_graph", name="Timed")["errors"]
    record("I_varying_values",
           bool(vertex) and "P.where takes one value per object" in vertex[0]["message"]
           and "per_vertex" in vertex[0]["message"]
           and bool(timed) and "W.frame_start takes" in timed[0]["message"],
           {"vertex": vertex, "timed": timed})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
