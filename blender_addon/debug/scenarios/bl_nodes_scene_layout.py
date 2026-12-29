# File: scenarios/bl_nodes_scene_layout.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Graph from Scene makes is readable and holds each thing once.
#
#   A. a_keyed_setting_has_one_node: a keyed scene setting is one Keyframes node
#      into Scene Settings, and an edit of its keys applies.
#   B. nodes_are_headed_with_what_they_hold.
#   C. alike_materials_share_one_node: and a different one keeps its own.
#   D. each_name_pattern_is_matched_once.
#   E. the_default_pin_size_is_not_written: a changed one is.
#   F. the_graph_rebuilds_the_scene: after Clear All, Apply gives the same graph.
#   G. an_older_keyframe_list_is_reported.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_keyed_setting_has_one_node",
    "B_nodes_are_headed_with_what_they_hold",
    "C_alike_materials_share_one_node",
    "D_each_name_pattern_is_matched_once",
    "E_the_default_pin_size_is_not_written",
    "F_the_graph_rebuilds_the_scene",
    "G_an_older_keyframe_list_is_reported",
)

_DRIVER_BODY = r"""
try:
    sheets(5)
    for i in range(5):
        for vg, verts in (("top", [0, 1]), ("side", [2, 3])):
            bpy.data.objects["Cloth%d" % i].vertex_groups.new(name=vg).add(verts, 1.0, "REPLACE")

    def group(name, *objects, **material):
        uuid = must("create_group", name=name, type="SHELL")["group_uuid"]
        must("add_objects_to_group", group_uuid=uuid, object_names=list(objects))
        must("set_group_material_properties", group_uuid=uuid, properties=material)
        return uuid

    def pin(uuid, obj, vertices):
        must("add_pin_vertex_group", group_uuid=uuid, vertex_group_identifier="[%s][%s]" % (obj, vertices))
    shirt = group("Shirt", "Cloth0", "Cloth1", friction=0.3, bend=5.0)
    flag = group("Flag", "Cloth2", friction=0.3, bend=5.0)
    cape = group("Cape", "Cloth3", friction=0.3, bend=5.0)
    odd = group("Odd", "Cloth4", friction=0.9)
    pin(shirt, "Cloth0", "top")
    pin(shirt, "Cloth0", "side")
    pin(flag, "Cloth2", "top")
    must("add_dynamic_param", param_type="GRAVITY")
    must("add_dynamic_param_keyframe", param_type="GRAVITY", frame=30, gravity=[0.0, 0.0, 9.8])

    def graph_of(name):
        reply = must("node_graph_from_scene", name=name)
        return reply["not_in_graph"], must("get_node_graph", name=name)["graph"]

    def of(doc, kind):
        return [n for n in doc["nodes"] if n["type"] == kind]

    left, doc = graph_of("First")
    keys = of(doc, "keyframes")
    into = [b for a, b in doc["links"] if keys and a == keys[0]["id"] + ".value"]
    planned = changes("First")
    edit("First", {"op": "set", "id": keys[0]["id"], "values": {"keys": "1: 0 0 -5, 30: 0 0 5"}})
    must("apply_node_graph", name="First")
    held = must("list_dynamic_params")["dynamic_params"][0]["keyframes"]
    record("A_a_keyed_setting_has_one_node",
           not left and not planned and len(keys) == 1 and not of(doc, "dynamic_parameter")
           and into == ["Scene Settings.gravity"] and changes("First") == []
           and [round(k["gravity"][2], 4) for k in held] == [-5.0, 5.0],
           {"left": left, "planned": planned, "into": into, "held": held})

    labels = {n["id"]: n.get("label") for n in doc["nodes"]}
    record("B_nodes_are_headed_with_what_they_hold",
           labels["Setup"] is None and labels["Scene Settings"] is None and labels["Shirt"] == "Shirt"
           and labels["Cloth0 top pin"] == "Cloth0 top pin", {"labels": labels})

    materials = sorted(n["id"] for n in of(doc, "material"))
    feeds = sorted(b for a, b in doc["links"] if a == "Shirt and 2 more material.material")
    record("C_alike_materials_share_one_node",
           materials == ["Odd material", "Shirt and 2 more material"]
           and feeds == ["Cape.material", "Flag.material", "Shirt.material"], {"materials": materials, "feeds": feeds})

    patterns = [n["values"]["pattern"] for n in of(doc, "match_text")]
    record("D_each_name_pattern_is_matched_once", len(patterns) == len(set(patterns)), {"patterns": patterns})

    sizes = [n["values"].get("pin_size") for n in of(doc, "group")]
    data = mod("models.groups").get_addon_data(bpy.context.scene)
    next(g for g in mod("models.groups").iterate_active_object_groups(bpy.context.scene)
         if g.name == "Flag").pin_overlay_size = 20.0
    changed = {n["values"]["name"]: n["values"].get("pin_size") for n in of(graph_of("Sized")[1], "group")}
    record("E_the_default_pin_size_is_not_written",
           sizes == [None] * 4 and changed == {"Shirt": None, "Flag": 20.0, "Cape": None, "Odd": None},
           {"sizes": sizes, "changed": changed})

    def shape(doc):
        return {n["id"]: [n["type"], n["props"], n["values"], n.get("label")] for n in doc["nodes"]}, \
            sorted(map(tuple, doc["links"]))
    want = shape(graph_of("Before")[1])
    must("clear_solver")
    must("apply_node_graph", name="Before")
    after = changes("Before")
    got = shape(graph_of("After")[1])
    record("F_the_graph_rebuilds_the_scene", not after and want == got,
           {"left": after, "differ": [k for k in {*want[0], *got[0]} if want[0].get(k) != got[0].get(k)][:6]})

    old = data.state.dyn_params.add()
    old.param_type = "AIR_DENSITY"
    for frame in (1, 20):
        old.keyframes.add().frame = frame
    left = graph_of("Older")[0]
    record("G_an_older_keyframe_list_is_reported", left == ["the older keyframe list of AIR_DENSITY"], {"left": left})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
