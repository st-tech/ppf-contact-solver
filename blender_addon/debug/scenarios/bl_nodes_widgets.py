# File: scenarios/bl_nodes_widgets.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The inputs and buttons of the pin, collider, keyframe and checkpoint nodes.
#
#   A. fixed_choices_are_dropdowns: a text or number input with fixed choices is
#      picked, the graph keeps the text or number, and an unknown saved text shows.
#   B. a_value_takes_no_blender_key: a key on a node value would be ignored, so
#      Blender refuses one.
#   C. an_operation_node_shows_its_inputs: a node added in the editor starts with
#      the main inputs, its frames at the starting frame, and the center input
#      follows the center mode.
#   D. check_refuses_what_apply_would: a center its mode does not read, and a
#      window that ends before it starts.
#   E. vertices_are_picked: the pin group and the centers come from Edit Mode.
#   F. keys_are_rows: a Keyframes node's rows follow its text and write it.
#   G. a_collider_is_placed_and_shown: from an object, from the cursor, drawn
#      before Apply, and animated from a button.
#   H. a_checkpoint_frame_is_added: the button appends the current frame.
#
#   I. the_nodes_draw: the dropdowns, rows and buttons draw with no error.
#   Q. a_collider_is_placed_over_mcp: edit_node_graph's place edit writes what
#      the Cursor and Object buttons write, leaves a linked input, and refuses
#      a missing object and a node that is no collider.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True  # The collider drawing needs a GPU context.

_CHECKS = (
    "A_fixed_choices_are_dropdowns",
    "B_a_value_takes_no_blender_key",
    "C_an_operation_node_shows_its_inputs",
    "D_check_refuses_what_apply_would",
    "E_vertices_are_picked",
    "F_keys_are_rows",
    "G_a_collider_is_placed_and_shown",
    "H_a_checkpoint_frame_is_added",
    "I_the_nodes_draw",
    "Q_a_collider_is_placed_over_mcp",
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

    graph("W", [], [])
    tree = tree_mod.find_tree("W")
    space.node_tree = tree

    def add(kind, name):
        made = tree.nodes.new(tree_mod.NODE_PREFIX + kind)
        made.name = name
        return made

    def inp(made, name):
        return next((s for s in made.inputs if s.identifier == name), None)

    def saved(name):
        return next(n for n in must("get_node_graph", name="W")["graph"]["nodes"] if n["id"] == name)

    def names(made):
        return [s.identifier for s in made.inputs]

    scene = bpy.context.scene
    scene.frame_start = 11
    must("set_scene_parameters", use_scene_frame_start=True)

    op = add("pin_operation", "op")
    op.p_op_type = "SPIN"
    shown = names(op)
    frames = [inp(op, "frame_start").value, inp(op, "frame_end").value]
    inp(op, "spin_center_mode").choice = "ABSOLUTE"
    absolute = names(op)
    inp(op, "spin_center_mode").choice = "VERTEX"
    vertex = names(op)
    offered = [s.name for s in op.addable()]
    record("C_an_operation_node_shows_its_inputs",
           shown == ["frame_start", "frame_end", "spin_axis", "spin_angular_velocity", "spin_center_mode"]
           and frames == [11, 70] and "spin_center" in absolute and "spin_center_vertex" in vertex
           and "spin_center" not in vertex and "spin_center_direction" not in offered
           and list(inp(op, "spin_axis").value) == [1.0, 0.0, 0.0],
           {"shown": shown, "frames": frames, "absolute": absolute, "vertex": vertex, "offered": offered})

    hinge = add("hinge", "hinge")
    hinge.rebuild(("pca_axis",))
    inp(hinge, "pca_axis").choice = "0"
    stored = [inp(op, "spin_center_mode").value, inp(hinge, "pca_axis").value, saved("op")["values"]["spin_center_mode"]]
    inp(op, "spin_center_mode").value = "bogus"
    unknown = inp(op, "spin_center_mode").choice
    inp(op, "spin_center_mode").value = "absolute"
    folded = inp(op, "spin_center_mode").choice
    inp(op, "spin_center_mode").choice = "VERTEX"
    record("A_fixed_choices_are_dropdowns",
           stored == ["VERTEX", 0, "VERTEX"] and unknown == "bogus" and folded == "ABSOLUTE",
           {"stored": stored, "unknown": unknown, "folded": folded})

    wall = add("wall", "wall")
    refused = []
    for name in ("position", "normal"):
        try:
            inp(wall, name).keyframe_insert("value", frame=1)
            refused.append(False)
        except (TypeError, RuntimeError):
            refused.append(True)
    record("B_a_value_takes_no_blender_key", refused == [True, True], {"refused": refused})

    def errors(made_nodes, links):
        must("set_node_graph", name="E", graph={"nodes": [node("Setup", "output")] + made_nodes,
                                                "links": [list(k) for k in links]})
        return [e["message"] for e in must("check_node_graph", name="E")["errors"]]

    bpy.data.objects["Cloth0"].vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
    graph("E", [], [])

    def pinned(**values):
        return errors([node("o", "objects", names="Cloth0"), node("g", "group"),
                       node("p", "pin", vertex_group="pin"), node("op", "pin_operation", {"op_type": "SPIN"}, **values)],
                      [("o.objects", "g.objects"), ("op.operation", "p.operations"), ("p.pin", "g.pins"),
                       ("g.group", "Setup.groups")])
    mismatch = pinned(spin_center_mode="CENTROID", spin_center=[1, 2, 3])
    backwards = pinned(frame_start=50, frame_end=10)
    two = pinned(spin_center=[1, 2, 3], spin_center_vertex=1)
    fine = pinned(spin_center=[1, 2, 3])
    record("D_check_refuses_what_apply_would",
           "spin_center is read only" in str(mismatch) and "frame_end must be after frame_start" in str(backwards)
           and "different center modes" in str(two) and fine == [],
           {"mismatch": mismatch, "backwards": backwards, "two": two, "fine": fine})

    cloth = bpy.data.objects["Cloth1"]
    bpy.context.view_layer.objects.active = cloth
    for o in bpy.context.view_layer.objects:
        o.select_set(o == cloth)
    for v in cloth.data.vertices:
        v.select = v.index < 2
    for e in cloth.data.edges:
        e.select = False
    for f in cloth.data.polygons:
        f.select = False
    bpy.ops.object.mode_set(mode="EDIT")
    pin = add("pin", "pin")
    with here():
        made = bpy.ops.ppf_nodes.pin_from_selection(node="pin", socket="vertex_group")
        try:
            many = bpy.ops.ppf_nodes.pick_center(node="op", socket="spin_center_vertex")
        except RuntimeError as exc:
            many = str(exc)
        inp(op, "spin_center_mode").choice = "ABSOLUTE"
        picked = bpy.ops.ppf_nodes.pick_center(node="op", socket="spin_center")
    center = [round(c, 4) for c in inp(op, "spin_center").value]
    bpy.ops.object.mode_set(mode="OBJECT")
    group = cloth.vertex_groups.get(inp(pin, "vertex_group").value)
    members_of = [v.index for v in cloth.data.vertices if group and any(g.group == group.index for g in v.groups)]
    wanted = [round(sum((cloth.matrix_world @ cloth.data.vertices[i].co)[a] for i in (0, 1)) / 2, 4) for a in range(3)]
    record("E_vertices_are_picked",
           made == {"FINISHED"} and picked == {"FINISHED"} and inp(pin, "vertex_group").value == "pin.001"  # Cloth0 holds "pin".
           and members_of == [0, 1] and "exactly one" in str(many) and center == wanted,
           {"members": members_of, "center": center, "wanted": wanted, "many": str(many)})

    keys = add("keyframes", "k")
    text = inp(keys, "keys")
    text.value = "11: 0, 71: 6"
    read = [(r.frame, r.value) for r in keys.rows]
    keys.rows[1].value = 9.0
    written = text.value
    scene.frame_set(41)
    with here():
        bpy.ops.ppf_nodes.add_key(node="k")
        added = text.value
        bpy.ops.ppf_nodes.remove_key(node="k", index=0)
    removed = text.value
    keys.p_kind = "VECTOR"
    text.value = "11: 0 0 1"
    keys.rows[0].vector = (0.0, 2.0, 3.0)
    vector = text.value
    must("edit_node_graph", name="W", edits=[{"op": "set", "id": "k", "values": {"keys": "1: 1 1 1, 5: 2 2 2"}}])
    from_mcp = len(keys.rows)
    record("F_keys_are_rows",
           read == [(11.0, 0.0), (71.0, 6.0)] and written == "11: 0, 71: 9" and added == "11: 0, 41: 4.5, 71: 9"
           and removed == "41: 4.5, 71: 9" and vector == "11: 0 2 3" and from_mcp == 2,
           {"read": read, "written": written, "added": added, "removed": removed, "vector": vector})

    floor = bpy.data.objects["Floor"]
    bpy.context.view_layer.objects.active = floor
    scene.cursor.location = (1.0, 2.0, 3.0)
    ball = add("sphere", "ball")
    with here():
        bpy.ops.ppf_nodes.place_collider(node="wall", source="OBJECT")
        at_object = [list(inp(wall, "position").value), list(inp(wall, "normal").value)]
        bpy.ops.ppf_nodes.place_collider(node="ball", source="OBJECT")
        radius = inp(ball, "radius").value
        bpy.ops.ppf_nodes.place_collider(node="ball", source="CURSOR")
        at_cursor = list(inp(ball, "position").value)
        bpy.ops.ppf_nodes.show_collider(node="ball")
    drawn = view.items(scene)
    before_apply = must("list_invisible_colliders")
    batches = mod("ui.dynamics.overlay_geometry.colliders")._build_collider_batches(10.0, drawn)
    with here():
        bpy.ops.ppf_nodes.show_collider(node="ball")
        bpy.ops.ppf_nodes.animate_input(node="ball", socket="position")
    linked = inp(ball, "position").is_linked
    source = inp(ball, "position").links[0].from_node if linked else None
    animated = inp(source, "keys").value if source else ""
    record("G_a_collider_is_placed_and_shown",
           at_object == [[0.0, 6.0, 0.0], [0.0, 0.0, 1.0]] and radius == 0.5 and at_cursor == [1.0, 2.0, 3.0]
           and len(drawn) == 1 and drawn[0].collider_type == "SPHERE" and len(batches) > 0 and not view.shown
           and not before_apply.get("colliders") and animated.startswith("11: 1 2 3, "),
           {"object": at_object, "radius": radius, "cursor": at_cursor, "drawn": len(drawn), "keys": animated})

    def place(node_id, source, **more):
        return tool("edit_node_graph", name="W", edits=[{"op": "place", "id": node_id, "from": source, **more}])

    scene.cursor.location = (4.0, 5.0, 6.0)
    for name in ("wall", "ball"):
        must("edit_node_graph", name="W", edits=[{"op": "set", "id": name, "values": {"position": [9, 9, 9]}}])
    wired = place("ball", "cursor")  # position is keyed by now
    place("wall", "cursor")
    by_cursor = list(inp(wall, "position").value)
    placed = place("wall", "object", object="Floor")
    by_object = [list(inp(wall, "position").value), list(inp(wall, "normal").value)]
    refusals = [place("wall", "object"), place("wall", "object", object="Nothing"),
                place("wall", "cursor", object="Floor"), place("k", "cursor")]
    record("Q_a_collider_is_placed_over_mcp",
           by_cursor == [4.0, 5.0, 6.0] and by_object == [[0.0, 6.0, 0.0], [0.0, 0.0, 1.0]]
           and placed.get("status") != "error" and wired.get("left_as_wired") == ["ball.position"]
           and all(r.get("status") == "error" for r in refusals)
           and list(inp(wall, "position").value) == [0.0, 6.0, 0.0],
           {"cursor": by_cursor, "object": by_object, "wired": wired, "refusals": refusals})

    mark = add("checkpoints", "c")
    inp(mark, "frames").value = "20"
    scene.frame_set(33)
    with here():
        bpy.ops.ppf_nodes.add_checkpoint_frame(node="c")
        bpy.ops.ppf_nodes.add_checkpoint_frame(node="c")
    record("H_a_checkpoint_frame_is_added", inp(mark, "frames").value == "20, 33", {"frames": inp(mark, "frames").value})

    # Blender prints an exception of a draw function and goes on, so each is counted.
    drawn, broken = set(), []
    of_node, of_socket = tree_mod._Node.draw_buttons, tree_mod._Socket.draw

    def draw_node(self, context, layout):
        try:
            of_node(self, context, layout)
            drawn.add(self.type_id)
        except Exception as exc:
            broken.append(repr(exc))

    def draw_socket(self, context, layout, node, text):
        try:
            of_socket(self, context, layout, node, text)
        except Exception as exc:
            broken.append(repr(exc))
    tree_mod._Node.draw_buttons, tree_mod._Socket.draw = draw_node, draw_socket
    for at, made in enumerate(tree.nodes):
        made.location = (260.0 * (at % 4), -320.0 * (at // 4))
    with here():
        bpy.ops.node.view_all()
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=2)
    tree_mod._Node.draw_buttons, tree_mod._Socket.draw = of_node, of_socket
    record("I_the_nodes_draw", {"pin_operation", "wall", "keyframes", "hinge", "checkpoints"} <= drawn and not broken,
           {"drawn": sorted(drawn), "broken": broken[:4]})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
