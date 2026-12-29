# File: scenarios/bl_nodes_pins.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the pin, keyframe and collider nodes start at, keep and refuse.
#
#   A. a_new_center_starts_as_the_panels: the direction is -Z, no vertex is
#      named, and Check says so until one is.
#   B. a_center_survives_a_mode_change: the mode switched away and back.
#   C. a_vertex_is_picked_on_the_pin_object: another object's is refused.
#   D. a_new_group_takes_an_unused_name: one no object of the scene has.
#   E. dropdowns_name_choices_as_the_panels.
#   F. keys_follow_the_kind_and_lose_a_twice_keyed_frame.
#   G. a_key_added_keeps_a_held_curve.
#   H. a_muted_collider_is_not_drawn.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_new_center_starts_as_the_panels",
    "B_a_center_survives_a_mode_change",
    "C_a_vertex_is_picked_on_the_pin_object",
    "D_a_new_group_takes_an_unused_name",
    "E_dropdowns_name_choices_as_the_panels",
    "F_keys_follow_the_kind_and_lose_a_twice_keyed_frame",
    "G_a_key_added_keeps_a_held_curve",
    "H_a_muted_collider_is_not_drawn",
)

_DRIVER_BODY = r"""
try:
    sheets()
    tree_mod, view = mod("nodes.tree"), mod("nodes.collider_view")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    region = next(r for r in area.regions if r.type == "WINDOW")

    def here():
        return bpy.context.temp_override(window=window, area=area, region=region, space_data=space)

    graph("P", [node("o", "objects", names="Cloth0"), node("g", "group"), node("p", "pin", vertex_group="held"),
                node("op", "pin_operation", {"op_type": "SPIN"}, spin_center_mode="CENTROID")],
          [("o.objects", "g.objects"), ("op.operation", "p.operations"), ("p.pin", "g.pins"),
           ("g.group", "Setup.groups")])
    bpy.data.objects["Cloth0"].vertex_groups.new(name="held").add([0, 1], 1.0, "REPLACE")
    tree = tree_mod.find_tree("P")
    space.node_tree = tree

    def inp(made, name):
        return next((s for s in made.inputs if s.identifier == name), None)

    def messages():
        return [e["message"] for e in must("check_node_graph", name="P")["errors"]]

    op = tree.nodes["op"]
    inp(op, "spin_center_mode").choice = "MAX_TOWARDS"
    direction = list(inp(op, "spin_center_direction").value)
    toward = messages()
    inp(op, "spin_center_mode").choice = "VERTEX"
    vertex = inp(op, "spin_center_vertex").value
    unset = messages()
    record("A_a_new_center_starts_as_the_panels",
           direction == [0.0, 0.0, -1.0] and toward == [] and vertex == -1 and "names no vertex" in str(unset),
           {"direction": direction, "toward": toward, "vertex": vertex, "unset": unset})

    inp(op, "spin_center_mode").choice = "ABSOLUTE"
    inp(op, "spin_center").value = (1.0, 2.0, 3.0)
    inp(op, "spin_center_mode").choice = "CENTROID"
    inp(op, "spin_center_mode").choice = "ABSOLUTE"
    center = list(inp(op, "spin_center").value)
    record("B_a_center_survives_a_mode_change", center == [1.0, 2.0, 3.0], {"center": center})

    def pick_on(name):
        obj = bpy.data.objects[name]
        bpy.context.view_layer.objects.active = obj
        for o in bpy.context.view_layer.objects:
            o.select_set(o == obj)
        for part in (obj.data.vertices, obj.data.edges, obj.data.polygons):
            for row in part:
                row.select = False
        obj.data.vertices[3].select = True
        bpy.ops.object.mode_set(mode="EDIT")
        with here():
            try:
                said = str(bpy.ops.ppf_nodes.pick_center(node="op", socket="spin_center_vertex"))
            except RuntimeError as exc:
                said = str(exc)
        bpy.ops.object.mode_set(mode="OBJECT")
        return said

    inp(op, "spin_center_mode").choice = "VERTEX"
    other = pick_on("Cloth1")
    after_other = inp(op, "spin_center_vertex").value
    own = pick_on("Cloth0")
    record("C_a_vertex_is_picked_on_the_pin_object",
           "an object of the pin: Cloth0" in other and after_other == -1 and "FINISHED" in own
           and inp(op, "spin_center_vertex").value == 3,
           {"other": other, "after": after_other, "own": own})

    bpy.data.objects["Cloth2"].vertex_groups.new(name="pin").add([0], 1.0, "REPLACE")
    bpy.context.view_layer.objects.active = bpy.data.objects["Cloth0"]
    bpy.data.objects["Cloth0"].data.vertices[0].select = True
    bpy.ops.object.mode_set(mode="EDIT")
    with here():
        bpy.ops.ppf_nodes.pin_from_selection(node="p", socket="vertex_group")
    bpy.ops.object.mode_set(mode="OBJECT")
    named = inp(tree.nodes["p"], "vertex_group").value
    record("D_a_new_group_takes_an_unused_name", named == "pin.001", {"name": named})

    link_to = tree.nodes.new(tree_mod.NODE_PREFIX + "connection")
    link_to.rebuild(("server_type",))

    def labels(made, name):
        return [row[1] for row in tree_mod._choice_items(inp(made, name), None)]
    servers, modes = labels(link_to, "server_type"), labels(op, "spin_center_mode")
    record("E_dropdowns_name_choices_as_the_panels", servers[0] == "SSH" and "Windows Native" in servers
           and "Fixed" in modes, {"servers": servers, "modes": modes})

    keys = tree.nodes.new(tree_mod.NODE_PREFIX + "keyframes")
    keys.name = "k"
    text = inp(keys, "keys")
    text.value = "1: 0, 60: 2"
    keys.p_kind = "VECTOR"
    as_vector = [text.value, len(keys.rows)]
    keys.p_kind = "FLOAT"
    as_number = [text.value, len(keys.rows)]
    keys.rows[1].frame = 1
    twice = [len(keys.rows), text.value]
    with here():
        bpy.ops.ppf_nodes.remove_key(node="k", index=1)
    record("F_keys_follow_the_kind_and_lose_a_twice_keyed_frame",
           as_vector == ["1: 0 0 0, 60: 2 2 2", 2] and as_number == ["1: 0, 60: 2", 2]
           and twice == [2, "1: 0, 1: 2"] and text.value == "1: 0",
           {"vector": as_vector, "number": as_number, "twice": twice, "removed": text.value})

    keys.p_interpolation = "HOLD"
    text.value = "1: 0, 60: 1"
    bpy.context.scene.frame_set(30)
    with here():
        bpy.ops.ppf_nodes.add_key(node="k")
    record("G_a_key_added_keeps_a_held_curve", text.value == "1: 0, 30: 0, 60: 1", {"keys": text.value})

    wall = tree.nodes.new(tree_mod.NODE_PREFIX + "wall")
    view.toggle(tree, wall)
    live = len(view.items(bpy.context.scene))
    wall.mute = True
    muted = len(view.items(bpy.context.scene))
    view.hide()
    record("H_a_muted_collider_is_not_drawn", live == 1 and muted == 0, {"live": live, "muted": muted})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
