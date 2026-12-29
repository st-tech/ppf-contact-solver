# File: scenarios/bl_nodes_apply_fields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Apply writes a node graph into the add-on's own data, and a value may differ by
# object, by frame or by vertex.
#
#   A. constant_values_land: material, scene settings, a wall and a velocity.
#   B. applying_again_changes_nothing: the plan is empty after an Apply.
#   C. per_object_value_splits_the_group: one group per distinct value, each
#      object in the group that holds its value.
#   D. per_frame_value_is_keyframed: the curve passes through the formula.
#   E. per_vertex_value_is_a_weight_map: base and target are the least and the
#      greatest value, and the attribute holds the weights between.
#   F. selection_pins_vertices: the vertex group holds the chosen vertices, with
#      the operation wired in.
#   G. unlinking_takes_them_back: map, keyframes, pins and split groups go, and
#      the object lists are whole again.
#   H. a_panel_edit_is_put_back: a section changed since Apply is planned again
#      and only that one.
#   I. fold_lines_land_on_a_new_group: a graph sets fold lines on a piece whose
#      group it has yet to make.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_constant_values_land",
    "B_applying_again_changes_nothing",
    "C_per_object_value_splits_the_group",
    "D_per_frame_value_is_keyframed",
    "E_per_vertex_value_is_a_weight_map",
    "F_selection_pins_vertices",
    "G_unlinking_takes_them_back",
    "H_a_panel_edit_is_put_back",
    "I_fold_lines_land_on_a_new_group",
)

_DRIVER_BODY = r"""
try:
    sheets()
    nodes = [
        node("cloths", "objects", names="Cloth0, Cloth1, Cloth2"),
        node("mat", "material", {"object_type": "SHELL"}, shell_density=1.5, friction=0.3, bend=2.0),
        node("cloth", "group", name="Cloth"),
        node("floor", "objects", names="Floor"),
        node("stone", "material", {"object_type": "STATIC"}, friction=0.5),
        node("ground", "group", {"object_type": "STATIC"}, name="Ground"),
        node("wall", "wall", name="plane", position=[0.0, 0.0, -1.0], normal=[0.0, 0.0, 1.0]),
        node("scene", "scene_settings", frame_count=40, gravity=[0.0, 0.0, -5.0]),
        node("push", "velocity", frame=1, direction=[1.0, 0.0, 0.0], speed=2.0),
        node("by_object", "expression", {"expression": "0.1 + 0.2 * index"}),
        node("by_frame", "expression", {"expression": "where(frame < 20, 0.25, 0.75)"}),
        node("by_vertex", "expression", {"expression": "50 + 100 * u"}),
        node("first", "expression", {"expression": "i < 5"}),
        node("lift", "pin_operation", {"op_type": "MOVE_BY"}, delta=[0.0, 0.0, 1.0], frame_start=5, frame_end=20),
        node("hold", "pin", {"source": "SELECTION"}),
    ]
    graph("G", nodes, [
        ("cloths.objects", "cloth.objects"), ("mat.material", "cloth.material"), ("push.setting", "cloth.settings"),
        ("cloth.group", "Setup.groups"), ("floor.objects", "ground.objects"), ("stone.material", "ground.material"),
        ("ground.group", "Setup.groups"), ("wall.scene", "Setup.scene"), ("scene.scene", "Setup.scene"),
        ("first.value", "hold.selection"), ("lift.operation", "hold.operations"),
    ])
    must("apply_node_graph", name="G")
    held = groups()
    uuid = held["Cloth"]["uuid"]
    material = must("get_group_material_properties", group_uuid=uuid)["properties"]
    scene = must("get_scene_parameters")["parameters"]
    speed = must("list_velocity_keyframes", group_uuid=uuid, object_name="Cloth1")["keyframes"]
    walls = must("list_invisible_colliders")["colliders"]

    def near(a, b):
        return abs(float(a) - b) < 1e-5

    def value(row):
        return row["value"] if isinstance(row, dict) and "value" in row else row
    record("A_constant_values_land",
           members(held["Cloth"]) == ["Cloth0", "Cloth1", "Cloth2"] and held["Ground"]["object_type"] == "STATIC"
           and near(value(material["shell_density"]), 1.5) and near(value(material["friction"]), 0.3)
           and value(scene["frame_count"]) == 40 and near(value(scene["gravity"])[2], -5.0)
           and len(speed) == 1 and near(speed[0]["speed"], 2.0) and [w["name"] for w in walls] == ["plane"],
           {"groups": held, "speed": speed, "walls": walls})
    left = changes("G")
    again = must("apply_node_graph", name="G")
    record("B_applying_again_changes_nothing", not left and again["change_count"] == 0, {"left": left})

    edit("G", link("by_object.value", "mat.friction"))
    must("apply_node_graph", name="G")
    got = {}
    for g in must("get_active_groups")["groups"]:
        if g["object_type"] == "SHELL":
            held_value = must("get_group_material_properties", group_uuid=g["uuid"])["properties"]["friction"]
            got[tuple(members(g))] = round(float(value(held_value)), 5)
    record("C_per_object_value_splits_the_group",
           got == {("Cloth0",): 0.1, ("Cloth1",): 0.3, ("Cloth2",): 0.5} and not changes("G"), {"got": str(got)})

    edit("G", link("by_frame.value", "mat.friction"))
    must("apply_node_graph", name="G")
    uuid = groups()["Cloth"]["uuid"]
    keys = must("list_group_material_keyframes", group_uuid=uuid)["keyframes"].get("friction", [])
    rows = [(int(k["frame"]), round(k["value"], 5), k["interpolation"]) for k in keys]
    record("D_per_frame_value_is_keyframed",
           rows == [(1, 0.25, "LINEAR"), (19, 0.25, "LINEAR"), (20, 0.75, "LINEAR")] and not changes("G"), {"keys": rows})

    edit("G", link("by_vertex.value", "mat.bend"))
    must("apply_node_graph", name="G")
    maps = must("list_material_maps", group_uuid=uuid)["maps"]
    mesh = bpy.data.objects["Cloth1"].data
    source = maps[0]["source_name"] if maps else ""
    weights = [d.value for d in mesh.attributes[source].data] if source in mesh.attributes else []
    xs = [v.co.x for v in mesh.vertices]
    wanted = [(x - min(xs)) / (max(xs) - min(xs)) for x in xs]
    base = value(must("get_group_material_properties", group_uuid=uuid)["properties"]["bend"])
    record("E_per_vertex_value_is_a_weight_map",
           len(maps) == 1 and near(base, 50.0) and near(maps[0]["target_value"], 150.0)
           and len(weights) == len(wanted) and all(abs(a - b) < 1e-5 for a, b in zip(weights, wanted))
           and not changes("G"), {"maps": maps, "base": base})

    edit("G", link("hold.pin", "cloth.pins"))
    must("apply_node_graph", name="G")
    pins = must("list_pins", group_uuid=uuid)["pins"]
    obj = bpy.data.objects["Cloth2"]
    group = obj.vertex_groups.get("Node hold")
    chosen = [v.index for v in obj.data.vertices if group is not None and any(g.group == group.index for g in v.groups)]
    record("F_selection_pins_vertices",
           sorted(p["object_name"] for p in pins) == ["Cloth0", "Cloth1", "Cloth2"]
           and all(p["operation_count"] == 1 for p in pins) and chosen == [0, 1, 2, 3, 4] and not changes("G"),
           {"pins": pins, "chosen": chosen})

    edit("G", *[{"op": "unlink", "to": t} for t in ("mat.friction", "mat.bend", "cloth.pins")])
    must("apply_node_graph", name="G")
    held = groups()
    uuid = held["Cloth"]["uuid"]
    record("G_unlinking_takes_them_back",
           sorted(held) == ["Cloth", "Ground"] and members(held["Cloth"]) == ["Cloth0", "Cloth1", "Cloth2"]
           and not must("list_pins", group_uuid=uuid)["pins"] and not must("list_material_maps", group_uuid=uuid)["maps"]
           and not must("list_group_material_keyframes", group_uuid=uuid)["keyframes"] and not changes("G"),
           {"groups": sorted(held)})

    must("set_velocity_keyframe", group_uuid=uuid, object_name="Cloth1", index=0, speed=9.0)
    planned = changes("G")
    must("apply_node_graph", name="G")
    back = must("list_velocity_keyframes", group_uuid=uuid, object_name="Cloth1")["keyframes"][0]["speed"]
    record("H_a_panel_edit_is_put_back", planned == ["set velocity of Cloth1"] and near(back, 2.0),
           {"planned": planned, "speed": back})

    # A group the scene does not have yet: the plan is made before it exists.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, location=(0.0, -6.0, 1.0))
    bpy.context.object.name = "Fresh"
    graph("F", [node("sheet", "objects", names="Fresh"),
                node("crease", "fold_lines", runs="2, 7, 12, 17, 22", angle=90.0),
                node("g", "group", name="Pleated")],
          [("sheet.objects", "g.objects"), ("crease.setting", "g.settings"), ("g.group", "Setup.groups")])
    must("apply_node_graph", name="F")
    fresh = groups()["Pleated"]["uuid"]
    lines = lambda: [(l["angle"], l["vertices"]) for l in
                     must("list_fold_lines", group_uuid=fresh, object_name="Fresh")["lines"]]
    first, left = lines(), changes("F")
    edit("F", {"op": "set", "id": "crease", "values": {"angle": 120.0}})
    must("apply_node_graph", name="F")
    record("I_fold_lines_land_on_a_new_group",
           first == [(90.0, [2, 7, 12, 17, 22])] and not left and lines() == [(120.0, [2, 7, 12, 17, 22])]
           and not changes("F"), {"first": first, "left": left, "then": lines()})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
