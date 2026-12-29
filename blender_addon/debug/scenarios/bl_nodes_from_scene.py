# File: scenarios/bl_nodes_from_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Graph from Scene describes a setup made by hand, takes it over, and rebuilds it.
#
#   A. everything_is_in_the_graph: nothing is reported as left out.
#   B. taking_over_changes_nothing: the plan of the new graph is empty.
#   C. the_graph_rebuilds_the_scene: after Clear All, Apply makes a scene whose
#      own graph is the same one, values and links included.
#   D. rebuilt_scene_encodes_the_same: the solver parameters of the scene made
#      by hand and of the rebuilt one are equal, group identifiers aside.
#   E. removing_an_allowance_allows_no_one_else: without its Allow Intersection
#      node, an object is not allowed and no other object becomes allowed, in
#      one Apply.
#   F. a_merge_needs_grouped_objects: taking a merged object out of its group
#      is refused at the Merge node before anything is written, and a pair that
#      is in no group is reported, not put in the graph.
#   G. titles_are_the_names: a node is headed with a name as written, which its
#      id cannot hold.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_everything_is_in_the_graph",
    "B_taking_over_changes_nothing",
    "C_the_graph_rebuilds_the_scene",
    "D_rebuilt_scene_encodes_the_same",
    "E_removing_an_allowance_allows_no_one_else",
    "F_a_merge_needs_grouped_objects",
    "G_titles_are_the_names",
)

_DRIVER_BODY = r"""
try:
    sheets()
    bpy.ops.mesh.primitive_uv_sphere_add(segments=8, ring_count=6, location=(0.0, 9.0, 0.0))
    bpy.context.object.name = "Ball, big"
    corner = bpy.data.objects["Cloth0"].vertex_groups.new(name="corner")
    corner.add([0, 1, 2], 1.0, "REPLACE")
    for name in ("Cloth0", "Cloth1"):
        stiff = bpy.data.objects[name].vertex_groups.new(name="stiff")
        stiff.add([3, 4, 5], 0.5, "REPLACE")
        stiff.add([6, 7], 1.0, "REPLACE")

    def group(name, kind, *objects):
        uuid = must("create_group", name=name, type=kind)["group_uuid"]
        must("add_objects_to_group", group_uuid=uuid, object_names=list(objects))
        return uuid
    shirt = group("Shirt", "SHELL", "Cloth0", "Cloth1")
    sheet = group("Sheet", "SHELL", "Cloth2")
    floor = group("Floor", "STATIC", "Floor")
    ball = group("Ball", "PDRD", "Ball, big")
    one = {"group_uuid": shirt, "object_name": "Cloth0"}
    pin = {"group_uuid": shirt, "vertex_group_identifier": "[Cloth0][corner]"}
    must("set_group_material_properties", group_uuid=shirt, properties={"friction": 0.35, "bend": 3.0, "shell_density": 0.7})
    must("add_velocity_keyframe", **one, frame=5, direction=[1.0, 0.0, 0.0], speed=2.0)
    must("add_velocity_keyframe", **one, frame=20, direction=[0.0, 1.0, 0.0], speed=1.0)
    must("set_use_collision_windows", group_uuid=shirt, enable=True)
    must("add_collision_window", **one, frame_start=6, frame_end=9)
    must("add_pin_vertex_group", **pin)
    must("set_pin_settings", **pin, use_pull=True, pull_strength=3.0)
    must("add_pin_operation", **pin, op_type="MOVE_BY", delta=[0.0, 0.0, 1.0], frame_start=5, frame_end=60)
    must("add_pin_operation", **pin, op_type="SPIN", spin_angular_velocity=90.0, frame_start=5, frame_end=60)
    must("add_static_op", group_uuid=floor, object_name="Floor", op_type="SPIN", spin_angular_velocity=40.0, frame_start=5, frame_end=60)
    must("add_static_op", group_uuid=floor, object_name="Floor", op_type="MOVE_BY", delta=[1.0, 0.0, 0.0], frame_start=5, frame_end=60)
    must("set_object_locks", **one, lock_translation_enable=True, lock_translation_axis=[0.0, 1.0, 0.0])
    must("set_object_included", group_uuid=shirt, object_name="Cloth1", included=False)
    must("set_object_refine_in_passes", group_uuid=shirt, object_name="Cloth1", refine_in_passes=False)
    must("set_pdrd_hinge", group_uuid=ball, object_name="Ball, big", enable=True, pca_axis=1)
    must("set_scene_parameters", frame_count=60, frame_start=5, time_scale=0.5, gravity=[0.0, 0.0, -3.0])
    for frame, value in ((5, 0.1), (60, 0.9)):
        must("set_group_material_keyframe", group_uuid=shirt, property_name="friction", frame=frame, value=value,
             interpolation="LINEAR")
        must("set_scene_keyframe", setting="air_density", frame=frame, value=0.002 + 0.001 * value,
             interpolation="LINEAR")
    must("add_material_map", group_uuid=shirt, parameter="bend", source_type="VERTEX_GROUP", source_name="stiff",
         target_value=40.0)
    must("snap_to_vertices", object_a="Cloth0", object_b="Cloth2")
    must("set_merge_pair_properties", object_a="Cloth0", object_b="Cloth2", stitch_stiffness=0.5)
    must("add_invisible_sphere", position=[0.0, 0.0, -9.0], radius=0.4)
    must("add_collider_keyframe", index=0, frame=20, position=[0.0, 0.0, -8.0])
    must("add_collider_keyframe", index=0, frame=30, use_hold=True)
    must("add_collider_keyframe", index=0, frame=40, position=[0.0, 0.0, -7.0])
    must("add_invisible_wall", position=[0.0, 0.0, -20.0], normal=[0.0, 0.0, 1.0])
    must("add_dynamic_param", param_type="WIND")
    must("add_dynamic_param_keyframe", param_type="WIND", frame=40, wind_direction=[0.0, 1.0, 0.0], wind_strength=4.0)
    must("set_save_checkpoint_frames", frames=[20, 40])
    bpy.ops.object.effector_add(type="WIND", location=(0.0, 0.0, 3.0))
    bpy.context.object.name = "Fan"
    must("set_force_field_targets", source="Fan", group_uuids=[sheet])

    encoder = mod("core.encoder.params")
    pickle_of = getattr(encoder, "encode_param")

    def plain(value, names):
        # Group identifiers are new after the rebuild; what they name is not.
        if isinstance(value, dict):
            return {names.get(k, str(k)): plain(v, names) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [plain(v, names) for v in value]
        if hasattr(value, "tolist"):
            return plain(value.tolist(), names)
        if isinstance(value, float):
            return round(value, 5)
        if isinstance(value, str):
            # A pin group is called "<group identifier>:<pin>".
            head, colon, tail = value.partition(":")
            return names.get(head, head) + colon + tail
        return value

    def encoded():
        import cbor2
        names = {g["uuid"]: "group " + g["name"] for g in must("get_active_groups")["groups"]}
        return plain(cbor2.loads(pickle_of(bpy.context)), names)
    before = encoded()

    first = must("node_graph_from_scene", name="First")
    record("A_everything_is_in_the_graph", first["not_in_graph"] == [], {"left": first["not_in_graph"]})
    planned = changes("First")
    record("B_taking_over_changes_nothing", planned == [], {"planned": planned})

    def shape(name):
        doc = must("get_node_graph", name=name)["graph"]
        rows = {n["id"]: [n["type"], n["props"], n["values"]] for n in doc["nodes"]}
        for row in rows.values():
            if row[0] == "vertex_attribute":
                row[2].pop("name")  # Apply writes the weights under its own name.
        return rows, sorted(map(tuple, doc["links"]))
    want = shape("First")
    must("clear_solver")
    must("apply_node_graph", name="First")
    left = changes("First")
    must("node_graph_from_scene", name="Second")
    got = shape("Second")
    differ = [k for k in {*want[0], *got[0]} if want[0].get(k) != got[0].get(k)]
    record("C_the_graph_rebuilds_the_scene", not left and want == got,
           {"left": left, "nodes": {k: [want[0].get(k), got[0].get(k)] for k in differ[:4]}})

    after = encoded()

    def difference(a, b, path=""):
        if type(a) is not type(b):
            return [[path, str(a)[:80], str(b)[:80]]]
        if isinstance(a, dict):
            return [d for k in sorted({*a, *b}, key=str) for d in difference(a.get(k), b.get(k), path + "/" + str(k))]
        if isinstance(a, list) and len(a) == len(b):
            return [d for i, (x, y) in enumerate(zip(a, b)) for d in difference(x, y, path + "/" + str(i))]
        return [] if a == b else [[path, str(a)[:80], str(b)[:80]]]
    away = difference(before, after)
    record("D_rebuilt_scene_encodes_the_same", bool(before) and not away, {"differs": away[:8], "count": len(away)})

    must("clear_solver")
    sheets()
    bpy.data.objects["Cloth1"].name = "Cloth.001"
    bpy.data.objects["Cloth2"].name = "Cloth_001"
    pair = group("Pair", "SHELL", "Cloth0", "Cloth.001", "Cloth_001")
    must("set_group_material_properties", group_uuid=pair, properties={"allow_self_intersection": True})
    must("set_intersection_allowance_objects", group_uuid=pair, allowance="self", object_names=["Cloth0"])
    must("snap_to_vertices", object_a="Cloth0", object_b="Cloth.001")
    must("node_graph_from_scene", name="Third")

    def doc(name):
        return must("get_node_graph", name=name)["graph"]["nodes"]

    def allowance():
        g = mod("models.groups").get_active_group_by_uuid(bpy.context.scene, pair)
        return [g.allow_self_intersection_all_objects, [o.name for o in g.allow_self_intersection_objects]]
    titles = {n["values"]["names"][0]: n.get("label") for n in doc("Third")
              if n["type"] == "objects" and len(n["values"]["names"]) == 1}
    record("G_titles_are_the_names",
           titles.get("Cloth.001") == "Cloth.001" and titles.get("Cloth0") == "Cloth0"
           and any(n.get("label") == "Cloth0 to Cloth.001" for n in doc("Third")), {"titles": titles})

    edit("Third", *[{"op": "remove", "id": n["id"]} for n in doc("Third") if n["type"] == "allow_intersection"])
    must("apply_node_graph", name="Third")
    record("E_removing_an_allowance_allows_no_one_else",
           allowance() == [False, []] and changes("Third") == [], {"held": allowance(), "left": changes("Third")})

    objects = next(n["id"] for n in doc("Third") if n["type"] == "objects" and len(n["values"]["names"]) == 3)
    edit("Third", {"op": "set", "id": objects, "values": {"names": ["Cloth0", "Cloth_001"]}})
    refused = tool("apply_node_graph", name="Third")
    kept = [members(groups()["Pair"]), len(must("list_merge_pairs")["pairs"])]
    must("remove_merge_pair", object_a="Cloth0", object_b="Cloth.001")
    must("remove_object_from_group", group_uuid=pair, object_name="Cloth.001")
    must("add_merge_pair", object_a="Cloth0", object_b="Cloth.001")
    fourth = must("node_graph_from_scene", name="Fourth")
    record("F_a_merge_needs_grouped_objects",
           refused.get("status") == "error" and "in no group" in refused.get("message", "")
           and kept == [["Cloth.001", "Cloth0", "Cloth_001"], 1]
           and any("merge pair" in line for line in fourth["not_in_graph"])
           and not any(n["type"] == "merge" for n in doc("Fourth")) and changes("Fourth") == [],
           {"refused": refused.get("message"), "kept": kept, "left": fourth["not_in_graph"]})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
