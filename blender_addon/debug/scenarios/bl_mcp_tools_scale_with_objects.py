# File: scenarios/bl_mcp_tools_scale_with_objects.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tools that go over every object of a scene cost in proportion to the objects.
# Several walked all pins, all rows of a group or the whole object list again
# for each object: Check Start Pose took 14 s on 2000 objects, and the graph
# made from them held Blender for 5 s.
#
# Each tool runs on a group of 30 pieces and on one of 120, and the lines of
# Python it runs are counted, which no machine's speed changes. Four times the
# pieces may run five times the lines. Lookups by name in ``bpy.data.objects``,
# each a walk of that list, may not grow with the pieces at all.
#
#   A. check_start_pose, with the walk round the body that finds what slides.
#   B. list_held_edges.
#   C. node_graph_from_scene.
#   D. check_node_graph, on a graph that asks of each object whether a list
#      holds it. The list is read once.
#   E. pin_hashes: what follows an undo, which reports every object as edited.
#   F. remove_all_objects_from_group, which drops the pins of all in one pass
#      and leaves nothing naming them.
#   G. clear_solver.
#   H. emitters_read_the_scene_once: whether an object can blow air is asked for
#      each emitter, by a list and by every redraw. Eight emitters may not cost
#      twice what one does.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)

CHECKS = (
    "A_check_start_pose", "B_list_held_edges", "C_node_graph_from_scene",
    "D_check_node_graph", "E_pin_hashes", "F_remove_all", "G_clear_solver",
    "H_emitters_read_the_scene_once",
)

_DRIVER_BODY = r"""
import sys

import numpy as np

FEW, MANY = 30, 120
evaluate = mod("nodes.evaluate")
planner = mod("nodes.apply").Planner
registry = mod("core.uuid_registry")


class Cost:
    # The lines and calls of the add-on run in the block, and the lookups by name in
    # bpy.data.objects made there.
    def __enter__(self):
        self.lines = self.lookups = 0

        def lines(frame, event, arg):
            if event == "line":
                self.lines += 1
            return lines

        def calls(frame, event, arg):
            return lines if pkg in frame.f_globals.get("__name__", "") else None

        def profile(frame, event, arg):
            # Each item a generator gives is a call of it, on no new line.
            if event == "call" and pkg in frame.f_globals.get("__name__", ""):
                self.lines += 1
            if event == "c_call" and arg.__name__ == "get" \
                    and type(getattr(arg, "__self__", None)).__name__ == "bpy_prop_collection" \
                    and "BlendDataObjects" in repr(arg.__self__):
                self.lookups += 1
        sys.setprofile(profile)
        sys.settrace(calls)
        return self

    def __exit__(self, *exc):
        sys.settrace(None)
        sys.setprofile(None)
        return False


def scene(count):
    for name in list(groups()):
        must("delete_group", group_uuid=groups()[name]["uuid"])
    for tree in list(bpy.data.node_groups):
        bpy.data.node_groups.remove(tree)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=12, ring_count=8, location=(0.0, -5.0, 0.0))
    bpy.context.object.name = "Body"
    corners = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], float)
    for i in range(count):
        mesh = bpy.data.meshes.new("Piece%03d" % i)
        mesh.from_pydata([tuple(c) for c in corners + (1.5 * i, 0, 1)], [], [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(mesh.name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="Pin").add([0], 1.0, "REPLACE")
    body = must("create_group", name="Body", type="STATIC")["group_uuid"]
    must("add_objects_to_group", group_uuid=body, object_names=["Body"])
    cloth = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    names = ["Piece%03d" % i for i in range(count)]
    must("add_objects_to_group", group_uuid=cloth, object_names=names)
    for name in names:
        must("add_pin_vertex_group", group_uuid=cloth, vertex_group_identifier=name + "::Pin")
    bpy.context.view_layer.update()
    graph("Listed", [
        node("All", "find_objects", pattern="Piece*"), node("Half", "objects", names=names[::2]),
        node("In", "in_objects"), node("Keep", "filter_objects"),
        node("Mat", "material", {"object_type": "SHELL"}), node("G", "group", {"object_type": "SHELL"}),
    ], [("Half.objects", "In.objects"), ("All.objects", "Keep.objects"), ("In.result", "Keep.keep"),
        ("Keep.objects", "G.objects"), ("Mat.material", "G.material"), ("G.group", "Setup.groups")])


def hashes():
    # As an undo leaves it: every object to be read again.
    registry.refresh_edited_pin_hashes()
    for obj in bpy.context.scene.objects:
        obj.data.update_tag()
    bpy.context.view_layer.update()
    pending = len(registry._edited_members)
    with Cost() as cost:
        registry.refresh_edited_pin_hashes()
    return cost, {"pending": pending}


def remove_all():
    cost, reply = measured("remove_all_objects_from_group", group_uuid=groups()["Cloth"]["uuid"])()
    left = must("list_pins", group_uuid=groups()["Cloth"]["uuid"])["pins"]
    white = all(tuple(o.color) == (1.0, 1.0, 1.0, 1.0) for o in bpy.data.objects if o.name != "Body")
    return cost, {"removed": reply["objects_removed"], "clean": not left and white and not members(groups()["Cloth"])}


def emitters():
    must("add_fluid_sim", name="Air")
    costs = []
    for i in range(8):
        bpy.ops.mesh.primitive_cube_add(size=0.1, location=(0.0, 3.0 + i, 0.0))
        must("set_fluid_emitter", fluid_sim="Air", object_name=bpy.context.object.name, velocity=[0.0, 0.0, 1.0])
        if i in (0, 7):
            must("list_fluid_sims")
            cost, reply = measured("list_fluid_sims")()
            costs.append(cost.lines)
    problems = [e["problem"] for e in reply["fluid_sims"][0]["emitters"]]
    return {"lines": costs, "problems": problems}


def measured(name, /, **args):
    def run():
        with Cost() as cost:
            reply = _registry[name]["func"](args)
        if reply.get("status") == "error":
            raise RuntimeError(name + ": " + reply["message"])
        return cost, reply
    return run


try:
    asked = {
        "A_check_start_pose": measured("check_start_pose"),
        "B_list_held_edges": measured("list_held_edges"),
        "C_node_graph_from_scene": measured("node_graph_from_scene", name="Read"),
        "D_check_node_graph": measured("check_node_graph", name="Listed"),
        "E_pin_hashes": hashes,
        "F_remove_all": remove_all,
        "G_clear_solver": measured("clear_solver"),
    }
    found = {}
    lists = {}
    for count in (FEW, MANY):
        scene(count)
        real, reads = evaluate.Evaluator.objects, [0]

        def objects(self, *args, **kwargs):
            reads[0] += 1
            return real(self, *args, **kwargs)
        for name, run in asked.items():
            if name[0] == "G":
                scene(count)
            run() if name[0] in "BD" else None  # what is read once per session
            reads[0], evaluate.Evaluator.objects = 0, objects
            try:
                cost, reply = run()
            finally:
                evaluate.Evaluator.objects = real
            found.setdefault(name, []).append((cost.lines, cost.lookups, reply))
            if name[0] == "D":
                lists[count] = reads[0]
    scene(MANY)
    air = emitters()
    record("H_emitters_read_the_scene_once", air["lines"][1] < 2 * air["lines"][0] and air["problems"] == [""] * 8, air)
    for name, (few, many) in found.items():
        growth = many[0] / max(1, few[0])
        ok = few[0] > 0 and growth <= 1.25 * MANY / FEW and many[1] <= few[1] + 2
        details = {"lines": [few[0], many[0]], "growth": round(growth, 2), "lookups": [few[1], many[1]]}
        if name[0] == "A":
            details["checked"] = len(many[2]["checked_objects"])
            ok = ok and details["checked"] == MANY + 1
        elif name[0] == "C":
            details["nodes"] = many[2]["node_count"]
            ok = ok and many[2]["not_in_graph"] == []
        elif name[0] == "D":
            details["list_reads"] = lists
            ok = ok and lists[MANY] == lists[FEW]
        elif name[0] == "E":
            details.update(many[2])
            ok = ok and many[2]["pending"] >= MANY
        elif name[0] == "F":
            details.update(many[2])
            ok = ok and many[2] == {"removed": MANY, "clean": True}
        elif name[0] == "G":
            details["groups"] = len(groups())
            ok = ok and many[2]["status"] == "success"
        record(name, ok, details)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, CHECKS)
