# File: scenarios/bl_nodes_scene_stale.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Graph from Scene over a scene that holds what nothing uses: it makes no node
# of it, says so, and leaves it where it is.
#
#   A. stale_items_are_reported_and_kept: pins and velocity of a group turned
#      STATIC, a pin whose vertex group is gone, windows behind a switch now
#      off, and a weight map that is off. A map a modifier's attribute feeds
#      is used, so it is a Weight Map node.
#   B. an_edit_of_a_map_leaves_the_one_that_is_off.
#   C. a_refused_write_keeps_what_it_cleared.
#   D. pins_of_different_objects_need_no_order.
#   E. a_long_keyframes_node_folds.
#   F. populating_over_a_graph_takes_the_scene_from_it.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_stale_items_are_reported_and_kept",
    "B_an_edit_of_a_map_leaves_the_one_that_is_off",
    "C_a_refused_write_keeps_what_it_cleared",
    "D_pins_of_different_objects_need_no_order",
    "E_a_long_keyframes_node_folds",
    "F_populating_over_a_graph_takes_the_scene_from_it",
)

_DRIVER_BODY = r"""
try:
    sheets(4)
    for i in range(4):
        for vg, verts in (("top", [0, 1]), ("side", [2, 3])):
            bpy.data.objects["Cloth%d" % i].vertex_groups.new(name=vg).add(verts, 1.0, "REPLACE")
    data = mod("models.groups").get_addon_data(bpy.context.scene)

    def group(name, *objects):
        uuid = must("create_group", name=name, type="SHELL")["group_uuid"]
        must("add_objects_to_group", group_uuid=uuid, object_names=list(objects))
        return uuid

    def live(uuid):
        return next(g for g in mod("models.groups").iterate_active_object_groups(bpy.context.scene) if g.uuid == uuid)

    def pin(uuid, obj, vertices):
        must("add_pin_vertex_group", group_uuid=uuid, vertex_group_identifier="[%s][%s]" % (obj, vertices))

    def velocity(uuid, obj, frame=1):
        must("add_velocity_keyframe", group_uuid=uuid, object_name=obj, frame=frame, direction=[1, 0, 0], speed=1.0)

    def graph_of(name):
        reply = must("node_graph_from_scene", name=name)
        return reply["not_in_graph"], must("get_node_graph", name=name)["graph"]

    def of(doc, kind):
        return [n for n in doc["nodes"] if n["type"] == kind]

    cloth = group("Cloth", "Cloth0", "Cloth1")
    wall = group("Wall", "Cloth2")
    pin(cloth, "Cloth0", "top")
    pin(cloth, "Cloth1", "top")
    pin(cloth, "Cloth0", "side")
    pin(cloth, "Cloth1", "side")
    bpy.data.objects["Cloth1"].vertex_groups.remove(bpy.data.objects["Cloth1"].vertex_groups["side"])
    pin(wall, "Cloth2", "top")
    velocity(wall, "Cloth2")
    must("set_group_type", group_uuid=wall, type="STATIC")
    must("set_use_collision_windows", group_uuid=cloth, enable=True)
    must("add_collision_window", group_uuid=cloth, object_name="Cloth0", frame_start=2, frame_end=9)
    must("set_use_collision_windows", group_uuid=cloth, enable=False)
    must("add_material_map", group_uuid=cloth, parameter="friction", source_type="VERTEX_GROUP",
         source_name="top", target_value=0.9, enabled=False)
    # An attribute the stored mesh has not: a Geometry Nodes modifier's to write.
    stored = live(cloth).material_maps.add()
    stored.parameter, stored.source_type, stored.source_name = "strain-limit", "ATTRIBUTE", "grown"

    def held():
        g, w = live(cloth), live(wall)
        return (len(g.pin_vertex_groups), len(w.pin_vertex_groups),
                len(w.assigned_objects[0].velocity_keyframes), g.use_collision_windows,
                len(g.assigned_objects[0].collision_windows),
                [(m.source_name, m.enabled) for m in g.material_maps])
    before = held()
    left, doc = graph_of("Stale")
    record("A_stale_items_are_reported_and_kept",
           len(left) == 5 and len(of(doc, "pin")) == 2
           and [n["values"]["source_name"] for n in of(doc, "weight_map")] == ["grown"] and not of(doc, "velocity")
           and not of(doc, "collision_window") and not of(doc, "map_range")
           and changes("Stale") == [] and held() == before, {"left": left, "held": held()})
    record("D_pins_of_different_objects_need_no_order",
           not [t for t in left if "order" in t], {"left": left})

    must("add_material_map", group_uuid=cloth, parameter="bend", source_type="VERTEX_GROUP",
         source_name="top", target_value=3.0)
    must("add_material_map", group_uuid=cloth, parameter="bend", source_type="VERTEX_GROUP",
         source_name="side", target_value=4.0, enabled=False)
    doc = graph_of("Mapped")[1]
    painted = next(n["id"] for n in of(doc, "weight_map") if n["values"]["parameter"] == "bend")
    edit("Mapped", {"op": "set", "id": painted, "values": {"target_value": 5.0}})
    must("apply_node_graph", name="Mapped")
    maps = sorted((m.parameter, m.source_name, m.enabled) for m in live(cloth).material_maps)
    # The panel map ran from 10 down to 3; it now runs from 10 to 5.
    ends = [live(cloth).bend] + [round(m.target_value, 4) for m in live(cloth).material_maps
                                 if m.parameter == "bend" and m.enabled]
    record("B_an_edit_of_a_map_leaves_the_one_that_is_off",
           maps == [("bend", "side", False), ("bend", "top", True), ("friction", "top", False),
                    ("strain-limit", "grown", True)]
           and ends == [10.0, 5.0], {"maps": maps, "ends": ends})

    velocity(cloth, "Cloth0")
    doc = graph_of("Moving")[1]
    moving = of(doc, "velocity")[0]["id"]
    # Two keys on one frame: the second is refused after the list was cleared.
    edit("Moving", {"op": "add", "node": node("Again", "velocity", frame=1, direction=[0, 1, 0], speed=2.0)},
         link("Again.setting", "Cloth.settings"), {"op": "set", "id": moving, "values": {"speed": 3.0}})
    refused = tool("apply_node_graph", name="Moving")
    keys = [(k.frame, round(k.speed, 4))
            for a in live(cloth).assigned_objects for k in a.velocity_keyframes if a.name == "Cloth0"]
    record("C_a_refused_write_keeps_what_it_cleared",
           refused.get("status") == "error" and keys == [(1, 1.0)], {"reply": refused, "keys": keys})

    graph("Long", [node("Keys", "keyframes", keys=", ".join("%d: %d" % (f, f) for f in range(1, 41))),
                   node("Scene", "scene_settings")],
          [("Keys.value", "Scene.wind_strength"), ("Scene.scene", "Setup.scene")])
    tree = bpy.data.node_groups["Long"]
    keyed = next(n for n in tree.nodes if n.type_id == "keyframes")
    height = mod("nodes.layout")._listed({"type": "keyframes", "values": {"keys": "1: 1, " * 40}})
    record("E_a_long_keyframes_node_folds",
           len(keyed.rows) == 40 and not keyed.show_all_rows and height < 12, {"rows": len(keyed.rows), "listed": height})

    examples = mod("ui.examples")
    examples.populate_example(bpy.context, examples.find_example("cards"), {}, "CURRENT", "NODES")
    first = mod("nodes.tree").scene_nodes().tree.name
    examples.populate_example(bpy.context, examples.find_example("noodle"), {}, "CURRENT", "NODES")
    second = mod("nodes.tree").scene_nodes().tree.name
    record("F_populating_over_a_graph_takes_the_scene_from_it",
           first != second and changes(second) == [], {"first": first, "second": second})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
