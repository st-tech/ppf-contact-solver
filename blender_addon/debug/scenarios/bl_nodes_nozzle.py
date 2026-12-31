# File: scenarios/bl_nodes_nozzle.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The air nozzle from an Air Emitter node.
#
#   A. button_adds_one: the node's button adds a nozzle, wires it in with aim
#      OBJECT and a speed, and Apply keeps it so.
#   B. handle_moves_the_node: a speed drag writes the node's speed, which Apply
#      then keeps.
#   C. wired_speed_stays: a speed fed by a wire is left alone.
#   D. second_nozzle_has_its_own_node: the button adds another node.
#   E. selected_from_the_node: Select Nozzle picks its simulator and object.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_button_adds_one", "B_handle_moves_the_node", "C_wired_speed_stays",
           "D_second_nozzle_has_its_own_node", "E_selected_from_the_node", "F_a_velocity_node_keeps_to_itself")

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
        # The button's own code, in the context the node editor gives it.
        said = []
        context = types.SimpleNamespace(
            space_data=types.SimpleNamespace(edit_tree=tree), scene=scene, view_layer=bpy.context.view_layer,
            mode=bpy.context.mode)
        operator = types.SimpleNamespace(node=name, shape="ROUND", report=lambda kind, text: said.append(text))
        return cls.execute(operator, context), said

    def emitters():
        sim = model.sim_by_name(state, "Air")
        return [(model.emitter_object(e).name, e.aim, round(e.speed, 3)) for e in sim.emitters] if sim else []

    def speed(name):
        return round(tree.nodes[name].inputs["speed"].value, 3)

    result_a = press(nozzle_nodes.NODES_OT_AddNozzle, "Jet")
    first = bpy.context.view_layer.objects.active.name
    must("apply_node_graph", name="G")
    record("A_button_adds_one",
           emitters() == [(first, "OBJECT", 5.0)] and speed("Jet") == 5.0
           and tree.nodes["Jet"].inputs["aim"].value == "OBJECT", {"said": result_a[1], "got": emitters()})

    bpy.ops.scene.fluid_nozzle_drag("EXEC_DEFAULT", what="SPEED", value=16.0)
    moved = speed("Jet")
    must("apply_node_graph", name="G")
    record("B_handle_moves_the_node", moved == 16.0 and emitters() == [(first, "OBJECT", 16.0)],
           {"node": moved, "got": emitters()})

    number = tree.nodes.new("PPFSolverNode_float")
    number.inputs[0].value = 3.0
    tree.links.new(number.outputs[0], tree.nodes["Jet"].inputs["speed"])
    before, holding, _ = nozzle_nodes.follow_speed(first, "Air", 9.0)
    record("C_wired_speed_stays", before == {} and holding == "Jet" and speed("Jet") == 16.0,
           {"before": len(before), "holding": holding})
    tree.links.remove(tree.nodes["Jet"].inputs["speed"].links[0])

    press(nozzle_nodes.NODES_OT_AddNozzle, "Jet")
    second = bpy.context.view_layer.objects.active.name
    other = [n for n in tree.nodes if n.bl_idname == "PPFSolverNode_fluid_emitter" and n.name != "Jet"]
    must("apply_node_graph", name="G")
    record("D_second_nozzle_has_its_own_node",
           len(other) == 1 and second != first and sorted(e[0] for e in emitters()) == sorted([first, second]),
           {"nodes": [n.name for n in other], "got": emitters()})

    model.add_sim(state, "Other")
    done, said = press(nozzle_nodes.NODES_OT_SelectNozzle, "Jet")
    active = bpy.context.view_layer.objects.active
    record("E_selected_from_the_node",
           done == {"FINISHED"} and active.name == first and active.select_get()
           and model.active_sim(state).name == "Air", {"said": said, "active": active.name})

    # A node that holds a velocity, which no nozzle reads, keeps it: the nozzle
    # gets a node of its own, and the graph still applies.
    moving = tree.nodes.new("PPFSolverNode_fluid_emitter")
    moving.rebuild(keep=("velocity",))
    tree.links.new(moving.outputs["emitter"], tree.nodes["Air"].inputs["emitters"])
    press(nozzle_nodes.NODES_OT_AddNozzle, moving.name)
    third = bpy.context.view_layer.objects.active.name
    holds = nozzle_nodes._objects_of(moving)
    applied = tool("apply_node_graph", name="G")
    record("F_a_velocity_node_keeps_to_itself",
           holds == [] and applied.get("status") != "error"
           and (third, "OBJECT", 5.0) in emitters(), {"holds": holds, "applied": applied})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=240.0)
