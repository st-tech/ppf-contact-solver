# File: scenarios/bl_nodes_nozzle_wiring.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The air nozzle's handle and buttons on a graph wired otherwise than the
# button wires it.
#
#   A. reroutes_followed: with reroutes between the nodes, a speed drag still
#      writes the node, and Apply keeps the speed.
#   B. button_reads_reroutes: a second nozzle goes to the simulator the node
#      reaches through a reroute, not to the one picked in the panel.
#   C. combined_objects_named: a node that names the nozzle through another
#      node is told of the drag, as one Apply writes over it.
#   D. aim_world_kept: a drag adds no speed to a node that aims along the
#      world, which Apply would then refuse.
#   E. wired_aim_keeps_to_itself: the button gives a node whose aim is wired a
#      second node.
#   F. unreadable_graph_is_told: a graph with a loop is named by the drag and
#      refused by the button, not passed over in silence.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_reroutes_followed", "B_button_reads_reroutes", "C_combined_objects_named",
           "D_aim_world_kept", "E_wired_aim_keeps_to_itself", "F_unreadable_graph_is_told")

_DRIVER_BODY = r"""
try:
    import types

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    model = __import__(pkg + ".models.fluid_sims", fromlist=["_"])
    nozzle_nodes = __import__(pkg + ".nodes.nozzle", fromlist=["_"])
    groups = __import__(pkg + ".models.groups", fromlist=["_"])
    graph("G", [node("Air", "fluid_sim", name="Air"), node("Jet", "fluid_emitter")],
          [("Jet.emitter", "Air.emitters"), ("Air.scene", "Setup.scene")])
    tree = bpy.data.node_groups["G"]
    state = groups.get_addon_data(scene).state

    def press(cls, name):
        said = []
        context = types.SimpleNamespace(
            space_data=types.SimpleNamespace(edit_tree=tree), scene=scene, view_layer=bpy.context.view_layer,
            mode=bpy.context.mode)
        operator = types.SimpleNamespace(node=name, shape="ROUND", report=lambda kind, text: said.append(text))
        return cls.execute(operator, context), said

    def emitters(sim="Air"):
        held = model.sim_by_name(state, sim)
        return [(model.emitter_object(e).name, e.aim, round(e.speed, 3)) for e in held.emitters] if held else []

    def reroute(link):
        dot = tree.nodes.new("NodeReroute")
        source, target = link.from_socket, link.to_socket
        tree.links.remove(link)
        tree.links.new(source, dot.inputs[0])
        tree.links.new(dot.outputs[0], target)
        return dot

    press(nozzle_nodes.NODES_OT_AddNozzle, "Jet")
    first = bpy.context.view_layer.objects.active.name
    reroute(tree.nodes["Jet"].outputs["emitter"].links[0])
    reroute(tree.nodes["Jet"].inputs["objects"].links[0])
    must("apply_node_graph", name="G")
    bpy.ops.scene.fluid_nozzle_drag("EXEC_DEFAULT", what="SPEED", value=16.0)
    moved = tree.nodes["Jet"].inputs["speed"].value
    must("apply_node_graph", name="G")
    record("A_reroutes_followed", moved == 16.0 and emitters() == [(first, "OBJECT", 16.0)],
           {"node": moved, "got": emitters()})

    model.add_sim(state, "Other")
    state.fluid_sims_index = len(state.fluid_sims) - 1
    press(nozzle_nodes.NODES_OT_AddNozzle, "Jet")
    second = bpy.context.view_layer.objects.active.name
    record("B_button_reads_reroutes",
           [e[0] for e in emitters("Other")] == [] and second in [e[0] for e in emitters()]
           and tool("apply_node_graph", name="G").get("warnings") == []
           and sorted(e[0] for e in emitters()) == sorted([first, second]),
           {"other": emitters("Other"), "air": emitters()})

    # The first nozzle named through a Combine Objects node.
    combine = tree.nodes.new("PPFSolverNode_combine_objects")
    jet = tree.nodes["Jet"]
    source = jet.inputs["objects"].links[0].from_socket
    tree.links.remove(jet.inputs["objects"].links[0])
    tree.links.new(source, combine.inputs[0])
    tree.links.new(combine.outputs[0], jet.inputs["objects"])
    before, holding, _ = nozzle_nodes.follow_speed(first, "Air", 9.0)
    record("C_combined_objects_named", holding != "" or jet.inputs["speed"].value == 9.0,
           {"holding": holding, "speed": jet.inputs["speed"].value})

    for held in [s for s in jet.inputs if s.identifier == "speed"]:
        jet.inputs.remove(held)
    jet.rebuild(keep=("aim",))
    nozzle_nodes.nodes.set_socket_value(jet.inputs["aim"], "WORLD")
    before, holding, _ = nozzle_nodes.follow_speed(first, "Air", 7.0)
    record("D_aim_world_kept",
           before == {} and holding == "Jet" and jet.inputs.get("speed") is None
           and tool("apply_node_graph", name="G").get("status") != "error",
           {"holding": holding, "before": len(before)})

    lone = tree.nodes.new("PPFSolverNode_fluid_emitter")
    lone.rebuild(keep=("aim",))
    text = tree.nodes.new("PPFSolverNode_format_text")
    text.inputs[0].value = "WORLD"
    tree.links.new(text.outputs[0], lone.inputs["aim"])
    tree.links.new(lone.outputs["emitter"], tree.nodes["Air"].inputs["emitters"])
    count = len(tree.nodes)
    press(nozzle_nodes.NODES_OT_AddNozzle, lone.name)
    record("E_wired_aim_keeps_to_itself",
           not lone.inputs["objects"].is_linked and len(tree.nodes) == count + 2,
           {"linked": lone.inputs["objects"].is_linked, "nodes": len(tree.nodes) - count})

    one, two = (tree.nodes.new("PPFSolverNode_combine_objects") for _ in range(2))
    tree.links.new(one.outputs[0], two.inputs[0])
    tree.links.new(two.outputs[0], one.inputs[0])
    before, holding, unread = nozzle_nodes.follow_speed(first, "Air", 6.0)
    pressed, said = press(nozzle_nodes.NODES_OT_AddNozzle, "Jet")
    record("F_unreadable_graph_is_told",
           before == {} and unread is not None and unread[0] == "G" and pressed == {"CANCELLED"} and len(said) == 1,
           {"unread": unread, "pressed": sorted(pressed), "said": said})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
