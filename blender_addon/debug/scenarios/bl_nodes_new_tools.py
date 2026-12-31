# File: scenarios/bl_nodes_new_tools.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The node editor's reach over the tools that came with the air nozzle and the
# one-click Tailor buttons.
#
#   A. offered: Make Cloth, Make Body and the three nozzle tools are in the
#      Add menu, and every input a step of them adds holds a value they take.
#   B. run: a graph of those steps makes a cloth, a body and a nozzle, turns it
#      and sizes it.
#   C. tracer_follows: a Flow View node's box object follows a rename.
#   D. piece_follows: the piece of a Bar Tack step follows a rename.
#   E. bar_tack_vertices: a Bar Tack node with two vertices is applied, applied
#      once, and gone with its node.
#
# Pure add-on scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

_CHECKS = ("A_offered", "B_run", "C_tracer_follows", "D_piece_follows", "E_bar_tack_vertices",
           "F_unfollowable_pin")

_DRIVER_BODY = r"""
try:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    tree_mod = mod("nodes.tree")
    menu = {t for _, tools in mod("nodes.catalog").ACTION_MENU for t in tools}
    wanted = ("make_cloth", "make_body", "add_air_nozzle", "aim_air_nozzle", "resize_air_nozzle")
    scratch = bpy.data.node_groups.new("Scratch", tree_mod.TREE_ID)
    held = {}
    for name in wanted:
        step = scratch.nodes.new(tree_mod.NODE_PREFIX + "action")
        step.p_tool = name
        step.rebuild(keep=tuple(s.name for s in step.addable()))
        held[name] = {s.identifier: list(s.value) if hasattr(s.value, "__len__") and not isinstance(s.value, str)
                      else s.value for s in step.inputs if hasattr(s, "value")}
    starts = held["add_air_nozzle"]
    record("A_offered", set(wanted) <= menu and starts.get("shape") == "ROUND" and starts.get("radius", 0) > 0
           and starts.get("length", 0) > 0 and held["resize_air_nozzle"].get("radius", 0) > 0,
           {"missing": sorted(set(wanted) - menu), "held": held})
    bpy.data.node_groups.remove(scratch)

    def add(name, verts, faces):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata(verts, [], faces)
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        return obj

    NX, NZ = 8, 12
    flat = [(0.01 * i, -0.01 * j) for j in range(NZ + 1) for i in range(NX + 1)]
    faces = [(j * (NX + 1) + i, (j + 1) * (NX + 1) + i, (j + 1) * (NX + 1) + i + 1, j * (NX + 1) + i + 1)
             for j in range(NZ) for i in range(NX)]
    strap = add("Strap", [(x, 0.0, z) for x, z in flat], faces)
    bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.04, 0.2, 0.0))
    bpy.context.object.name = "Figure"
    bpy.context.view_layer.update()
    must("add_fluid_sim", name="Air")

    graph("Do", [
        node("cloth", "action", {"tool": "make_cloth"}, object_names="Strap"),
        node("body", "action", {"tool": "make_body"}, object_names="Figure"),
        node("jet", "action", {"tool": "add_air_nozzle"}, fluid_sim="Air", location=[0.5, 0.0, 0.0],
             name="Jet", shape="ROUND", radius=0.05),
    ], [("cloth.then", "body.after"), ("body.then", "jet.after"), ("jet.then", "Setup.actions")])
    # A step names an object that exists when the run starts, so the nozzle is
    # turned and sized by a second graph.
    graph("Turn", [
        node("aim", "action", {"tool": "aim_air_nozzle"}, fluid_sim="Air", object_name="Jet",
             point=[0.5, 0.0, 1.0]),
        node("size", "action", {"tool": "resize_air_nozzle"}, fluid_sim="Air", object_name="Jet", radius=0.08),
    ], [("aim.then", "size.after"), ("size.then", "Setup.actions")])
    actions = mod("nodes.actions")

    def rest():
        kinds = {g["name"]: g for g in must("get_active_groups")["groups"]}
        jet = bpy.data.objects.get("Jet")
        emitters = must("list_fluid_sims")["fluid_sims"][0]["emitters"]
        z = (jet.matrix_world.to_3x3().col[2].normalized()) if jet else None
        half = mod("models.nozzle").half_width(jet, 0) if jet else None
        record("B_run", sorted(kinds) == ["Body", "Cloth"] and [e["object"] for e in emitters] == ["Jet"]
               and z is not None and z.z > 0.999 and abs(half - 0.08) < 1e-4,
               {"groups": sorted(kinds), "emitters": emitters, "half": half,
                "status": [t for _, t in actions.status_lines("Turn")]})

        box = bpy.data.objects.new("Box", bpy.data.meshes.new("Box"))
        scene.collection.objects.link(box)
        box.data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 1)], [], [(0, 1, 2)])
        graph("Look", [node("view", "flow_view", kind="TRACERS", tracer_release="BOX", tracer_object="Box")],
              [("view.scene", "Setup.scene")])
        must("apply_node_graph", name="Look")
        box.name = "Crate"
        held = lambda graph_name, node_id, socket: tree_mod.socket_value(
            bpy.data.node_groups[graph_name].nodes[node_id].inputs[socket])
        value = held("Look", "view", "tracer_object")
        must("apply_node_graph", name="Look")
        state = mod("models.groups").get_addon_data(scene).state
        record("C_tracer_follows", value == "Crate" and state.flow_tracer_object == "Crate",
               {"node": value, "scene": state.flow_tracer_object})

        graph("Tack", [node("bar", "action", {"tool": "bar_tack"}, piece="Strap", a=[0.02, -0.02], b=[0.03, -0.02])],
              [("bar.then", "Setup.actions")])
        strap.name = "Ribbon"
        value = held("Tack", "bar", "piece")
        record("D_piece_follows", value == "Ribbon", {"node": value})

        # The graph below makes its own group.
        must("delete_all_groups")
        graph("T", [node("Cloth", "group", {"object_type": "SHELL"}), node("R", "objects", names=["Ribbon"]),
                    node("tack", "bar_tack", name="Bar", vertices="20, 21")],
              [("Cloth.group", "Setup.groups"), ("R.objects", "Cloth.objects"), ("R.objects", "tack.objects"),
               ("tack.scene", "Setup.scene")])
        must("apply_node_graph", name="T")

        def tacks():
            return [t.name for t in strap.ppf_tacks] if hasattr(strap, "ppf_tacks") else None

        made = [o.name for o in bpy.data.objects]
        again = changes("T")
        edit("T", {"op": "remove", "id": "tack"})
        must("apply_node_graph", name="T")
        gone = [o.name for o in bpy.data.objects]
        record("E_bar_tack_vertices", not again and len(made) > len(gone), {"again": again, "made": made, "gone": gone})

        must("delete_all_groups")
        strap.vertex_groups.new(name="x][y").add([0, 1], 1.0, "ADD")
        graph("P", [node("R", "objects", names=["Ribbon"]), node("Cloth", "group", {"object_type": "SHELL"}),
                    node("pin", "pin", vertex_group="x][y")],
              [("R.objects", "Cloth.objects"), ("Cloth.group", "Setup.groups"), ("pin.pin", "Cloth.pins")])
        said = must("check_node_graph", name="P")
        refused = tool("apply_node_graph", name="P")
        record("F_unfollowable_pin", not said["valid"] and refused.get("status") == "error"
               and not must("get_active_groups")["groups"], {"check": said["errors"], "apply": refused.get("message")})

    def session():
        for name in ("Do", "Turn"):
            must("run_node_actions", name=name)
            waited = 0.0
            while must("get_node_actions_status")["state"] == "RUNNING" and waited < 60.0:
                waited += 0.25
                yield 0.25
        rest()

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
