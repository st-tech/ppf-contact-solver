# File: scenarios/bl_nodes_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Weight maps made by nodes.
#
#   A. every_source_gives_its_values: image, UV, the distance to an object and to
#      the open edge, and a painted vertex group, against values worked out here.
#   B. every_mappable_setting_takes_a_map: on each group type that has one, the
#      setting's map is written, and the solver is sent its per-vertex weights.
#   C. each_object_has_its_own_map: one material, a different field per object.
#   D. a_map_changes_over_time: a map that varies by vertex and frame gets samples.
#   E. a_recipe_goes_in_with_one_edit: each recipe is wired in and evaluates, from
#      the setting's own value, and into a pin's selection as a yes or no.
#   F. show_map_colors_the_objects: what is shown follows an edit and Hide.
#   G. a_source_that_is_not_there_is_named: no UV map, image, object or open edge.
#   H. show_map_follows_the_frame: a map over time draws the sample nearest the
#      scene's frame, and an error elsewhere in the graph does not take it away.
#   I. a_formula_that_cannot_be_read_keeps_its_inputs: and their links.
#   J. what_a_map_cannot_mean_is_said: a vertex group that is not there, a named
#      object's transform, and the group a painted recipe starts from.
#   K. the_add_menu_adds_every_map_recipe: unwired, at the editor's cursor.
#   L. show_map_joins_the_pins_of_an_object: two pin nodes' selections on one.
#   M. a_curve_takes_no_value_per_vertex: it is refused, not written as 0.
#   N. show_map_follows_a_mesh_edit: a painted group is read again once it rests.
#   O. edit_mode_keeps_a_map_it_cannot_read: a UV, image or attribute map says to
#      leave Edit Mode, and the map on screen stays.
#   P. positions_are_those_the_solver_starts_from: a shape key and an armature
#      move what Position and Distance read, a count-changing modifier is left
#      out as Transfer does, and Apply reads on the starting frame from anywhere.
#   Q. show_map_draws_where_the_object_is_seen: and reading it again after an
#      edit of the scene leaves a parked timeline alone.
#   R. only_a_write_moves_the_timeline: a pose edit not keyed yet at another
#      frame survives Check, Show Map, get_node_maps and Auto Apply, which say
#      to go to the starting frame and go on once there. A fetched cloth, a rig
#      nothing animates and emptied animation data are read where the timeline
#      stands, and are not drawn anew on each frame.
#   T. a_constraint_moves_only_with_what_it_reads: a still IK rig is accepted,
#      and one whose target, or the end of its chain, is animated is refused. So
#      is a target shaped by a collection operand or by geometry nodes that read
#      an object or the time, and not one with Smooth by Angle.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_every_source_gives_its_values",
    "B_every_mappable_setting_takes_a_map",
    "C_each_object_has_its_own_map",
    "D_a_map_changes_over_time",
    "E_a_recipe_goes_in_with_one_edit",
    "F_show_map_colors_the_objects",
    "G_a_source_that_is_not_there_is_named",
    "H_show_map_follows_the_frame",
    "I_a_formula_that_cannot_be_read_keeps_its_inputs",
    "J_what_a_map_cannot_mean_is_said",
    "K_the_add_menu_adds_every_map_recipe",
    "L_show_map_joins_the_pins_of_an_object",
    "M_a_curve_takes_no_value_per_vertex",
    "N_show_map_follows_a_mesh_edit",
    "O_edit_mode_keeps_a_map_it_cannot_read",
    "P_positions_are_those_the_solver_starts_from",
    "Q_show_map_draws_where_the_object_is_seen",
    "R_only_a_write_moves_the_timeline",
    "S_what_stands_still_is_read_anywhere",
    "T_a_constraint_moves_only_with_what_it_reads",
)

_DRIVER_BODY = r"""
import os

import numpy as np

try:
    dh = DriverHelpers(pkg, result)
    sheets(count=2)
    cloth = bpy.data.objects["Cloth0"]
    world = np.array([cloth.matrix_world @ v.co for v in cloth.data.vertices])
    flat = world - world.min(axis=0)
    side = float(flat[:, 0].max())
    image = bpy.data.images.new("Ramp", 2, 1)
    image.pixels[:] = [0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0]
    painted = cloth.vertex_groups.new(name="Painted")
    for i in range(len(world)):
        painted.add([i], i / len(world), "REPLACE")

    def values(source, props=None, **given):
        # The value a source node gives at each vertex of Cloth0, through a bend input.
        out = given.pop("output")
        if "Probe" in bpy.data.node_groups:
            must("delete_node_graph", name="Probe")
        graph("Probe", [node("o", "objects", names="Cloth0"), node("m", "material"), node("g", "group", name="G"),
                        node("s", source, props, **given)],
              [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
               ("s." + out, "m.bend")])
        rows = must("get_node_maps", name="Probe", node="m", socket="bend", include_values=True)["maps"]
        return np.array(rows[0]["objects"][0]["values"])

    top = bpy.data.objects["Floor"]
    corners = np.array([top.matrix_world @ v.co for v in top.data.vertices])
    apart = np.maximum(np.maximum(corners.min(axis=0) - world, world - corners.max(axis=0)), 0.0)
    rim = np.minimum(np.minimum(flat[:, 0], side - flat[:, 0]), np.minimum(flat[:, 1], side - flat[:, 1]))
    wanted = {
        "u": (values("uv", output="u"), flat[:, 0] / side),
        "image": (values("image_texture", {"outside": "EXTEND"}, image="Ramp", output="value"),
                  np.clip(2.0 * flat[:, 0] / side - 0.5, 0.0, 1.0)),
        "surface": (values("distance", object="Floor", output="distance"), np.linalg.norm(apart, axis=1)),
        "origin": (values("distance", {"to": "ORIGIN"}, object="Floor", output="distance"),
                   np.linalg.norm(world - np.array(top.location), axis=1)),
        "edge": (values("open_edge_distance", output="distance"), rim),
        "painted": (values("vertex_attribute", name="Painted", output="value"), np.arange(len(world)) / len(world)),
    }
    off = {k: float(np.abs(a - b).max()) for k, (a, b) in wanted.items()}
    record("A_every_source_gives_its_values", max(off.values()) < 1e-5, {"off": off})
    must("delete_node_graph", name="Probe")

    # Tilted, so the cloths have a height for a gradient to follow.
    for obj in (cloth, bpy.data.objects["Cloth1"]):
        obj.rotation_euler.x = 0.8
    bpy.context.view_layer.update()
    table = mod("models.material_maps").MATERIAL_MAP_BASE_PROP
    bad, count = [], 0
    for kind in ("SHELL", "SOLID", "ROD"):
        marked = {i["name"]: i for i in must("get_node_type", type="material", props={"object_type": kind})["inputs"]
                  if i.get("per_vertex")}
        expected = {p[kind] for p in table.values() if kind in p}
        if set(marked) != expected:
            bad.append([kind, sorted(set(marked) ^ expected)])
        body = "Floor" if kind == "SOLID" else "Cloth0"
        if kind == "ROD":
            bpy.ops.mesh.primitive_circle_add(vertices=8, location=(0, -6, 1), rotation=(0.8, 0, 0))
            body = bpy.context.object.name = "Ring"
            bpy.context.view_layer.update()
            drawn = mod("nodes.map_view")._shape(bpy.context.object, None)
            if (len(drawn[0]), drawn[1], len(drawn[2])) != (8, "LINES", 8):
                bad.append([kind, "Show Map draws", drawn[1], len(drawn[2])])
        name = "Maps " + kind
        # Fold Share goes with Keeps Folds, which sets the bend plasticity itself, so it takes a turn of its own.
        folds = {"fold_share"}
        for turn in (set(marked) - folds, set(marked) & folds):
            if not turn:
                continue
            graph(name, [node("o", "objects", names=body), node("m", "material", {"object_type": kind}),
                         node("g", "group", {"object_type": kind}, name=kind)],
                  [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups")])
            edit(name, *({"op": "recipe", "recipe": "gradient", "to": "m." + n} for n in sorted(turn)))
            must("apply_node_graph", name=name)
            held = must("list_material_maps", group_uuid=groups()[kind]["uuid"])["maps"]
            count += len(held)
            if len(held) != len(turn) or changes(name):
                bad.append([kind, [m["parameter"] for m in held], changes(name)])
            sent = json.dumps(dh.decode_addon_blob(dh.encode_payload()[1]), default=lambda v: np.asarray(v).tolist())
            wire = mod("models.material_maps").SOLVER_KEY       # a few are sent under another name
            missing = [k for k, p in table.items() if p.get(kind) in turn and wire.get(k, k) not in sent]
            if missing:
                bad.append([kind, "not sent", missing])
            must("clear_solver")
            must("delete_node_graph", name=name)
    record("B_every_mappable_setting_takes_a_map", not bad and count > 15, {"bad": bad, "maps": count})

    graph("Own", [node("o", "objects", names="Cloth0, Cloth1"), node("m", "material"), node("g", "group", name="G"),
                  node("f", "expression", {"expression": "where(index < 0.5, 1 + u, 3 + v)"})],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"), ("f.value", "m.bend")])
    must("apply_node_graph", name="Own")
    maps = must("get_node_maps", name="Own")["maps"]
    reach = {o["object_name"]: (round(o["minimum"], 4), round(o["maximum"], 4)) for o in maps[0]["objects"]}
    record("C_each_object_has_its_own_map",
           len(maps) == 1 and reach == {"Cloth0": (1.0, 2.0), "Cloth1": (3.0, 4.0)}
           and sorted(groups()) == ["G"] and not changes("Own"), {"reach": str(reach)})

    edit("Own", {"op": "set", "id": "m", "props": {"map_samples": 3}},
         {"op": "recipe", "recipe": "sweep", "to": "m.bend", "low": 1.0, "high": 5.0})
    must("apply_node_graph", name="Own")
    held = must("list_material_maps", group_uuid=groups()["G"]["uuid"])["maps"]
    frames = must("get_node_maps", name="Own")["maps"][0]["frames"]
    record("D_a_map_changes_over_time", len(held) == 1 and frames == 3 and len(held[0]["samples"]) >= 2
           and not changes("Own"), {"maps": held, "frames": frames})

    fill = {"painted": {"id": "Weight", "values": {"name": "Painted"}},
            "image": {"id": "Image", "values": {"image": "Ramp"}},
            "near": {"id": "Distance", "values": {"object": "Floor"}},
            "per_object": {"id": "Match", "values": {"pattern": "Cloth0"}},
            "near_range": {"id": "Range", "values": {"from_max": 14.0}}}
    lost = []
    for recipe in must("list_map_recipes")["recipes"]:
        for target in ("m.bend", "p.selection"):
            must("delete_node_graph", name="Own")
            graph("Own", [node("o", "objects", names="Cloth0, Cloth1"), node("m", "material", bend=2.0),
                          node("g", "group", name="G"), node("p", "pin", {"source": "SELECTION"})],
                  [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
                   ("p.pin", "g.pins")])
            more = [{"op": "set", **fill[k]} for k in (recipe["recipe"], recipe["recipe"] + "_range") if k in fill]
            edits = [{"op": "recipe", "recipe": recipe["recipe"], "to": target}, *more]
            if recipe["recipe"] == "sweep" and target == "p.selection":
                reply = tool("edit_node_graph", name="Own", edits=edits)
                if "cannot change with time" not in reply.get("message", ""):
                    lost.append([recipe["recipe"], target, reply])
                continue
            edit("Own", *edits)
            socket = target.partition(".")[2]
            rows = must("get_node_maps", name="Own", socket=socket)["maps"]
            low, high = (2.0, 20.0) if socket == "bend" else (0.0, 1.0)
            if not rows or not all(low - 1e-6 <= r["low"] < r["high"] <= high + 1e-6 for r in rows):
                lost.append([recipe["recipe"], target, [(r["low"], r["high"]) for r in rows]])
    record("E_a_recipe_goes_in_with_one_edit", not lost, {"lost": lost})

    view = mod("nodes.map_view")
    edit("Own", {"op": "recipe", "recipe": "gradient", "to": "m.friction", "low": 0.1, "high": 0.4},
         {"op": "recipe", "recipe": "hem", "to": "m.bend", "low": 3.0, "high": 6.0},
         {"op": "recipe", "recipe": "gradient", "to": "p.selection"})
    first = must("show_node_map", name="Own", socket="bend")
    held = dict(view.shown["weights"])
    edit("Own", {"op": "unlink", "to": "m.bend"})
    mod("nodes.editor")._auto_apply_now()
    gone = not view.shown and not view._handlers
    flatly = tool("show_node_map", name="Own", socket="bend")
    must("show_node_map", name="Own", socket="selection")
    must("show_node_map", name="Own")
    record("F_show_map_colors_the_objects",
           first["low"] == 3.0 and first["high"] == 6.0 and sorted(held) == ["Cloth0", "Cloth1"]
           and view.colors(np.array([0.0, 1.0]))[:, :3].tolist() == [[0, 0, 1], [1, 0, 0]] and gone
           and flatly["status"] == "error" and "no map to show" in flatly["message"] and not view.shown,
           {"first": first, "gone": gone, "flat": flatly})

    refused = {}
    for source, given, output, word in (
            ("image_texture", {"image": "Nowhere"}, "value", "no image 'Nowhere'"),
            ("uv", {"uv_map": "Second"}, "u", "no UV map 'Second'"),
            ("distance", {"object": "Nowhere"}, "distance", "no object 'Nowhere'")):
        try:
            values(source, output=output, **given)
            refused[source] = "taken"
        except RuntimeError as exc:
            if word not in str(exc) or "s" not in str(exc):
                refused[source] = str(exc)
    edit("Probe", {"op": "set", "id": "o", "values": {"names": "Floor"}}, {"op": "remove", "id": "s"},
         {"op": "recipe", "recipe": "hem", "to": "m.bend"})
    closed = must("check_node_graph", name="Probe")["errors"]
    if not closed or "no open edge" not in closed[0]["message"] or closed[0]["node"] != "Edge":
        refused["open_edge_distance"] = closed
    record("G_a_source_that_is_not_there_is_named", not refused, {"wrong": refused})

    graph("Moving", [node("o", "objects", names="Cloth0"), node("m", "material", {"map_samples": 4}),
                     node("g", "group", name="G"), node("bad", "objects", names="Nowhere"),
                     node("h", "group", name="H")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
           ("bad.objects", "h.objects"), ("h.group", "Setup.groups")])
    edit("Moving", {"op": "recipe", "recipe": "sweep", "to": "m.bend", "low": 1.0, "high": 5.0})
    scene = bpy.context.scene
    scene.frame_set(1)
    first = must("show_node_map", name="Moving", socket="bend")
    early = view.shown["weights"]["Cloth0"].copy()
    scene.frame_set(10000)
    late = view.shown["weights"]["Cloth0"].copy()
    last = view.shown["frame"]
    partial = must("get_node_maps", name="Moving")
    must("show_node_map", name="Moving")
    record("H_show_map_follows_the_frame",
           last > first.get("frame", last) and float(np.abs(early - late).max()) > 0.1
           and "Nowhere" in first["errors"][0]["message"] and partial["errors"] and len(partial["maps"]) == 1
           and view._on_frame not in bpy.app.handlers.frame_change_post,
           {"first": first, "last": last, "partial": partial.get("errors")})

    graph("Typed", [node("f", "float", value=2.0), node("e", "expression", {"expression": "amp + 1"}),
                    node("o", "objects", names="Cloth0"), node("m", "material"), node("g", "group", name="G")],
          [("f.value", "e.amp"), ("e.value", "m.bend"), ("o.objects", "g.objects"), ("m.material", "g.material"),
           ("g.group", "Setup.groups")])
    made = bpy.data.node_groups["Typed"]
    box = made.nodes["e"]
    held = lambda: ([s.identifier for s in box.inputs], len(made.links))
    before = held()
    box.p_expression = "amp +"
    broken = held()
    wrong = tool("check_node_graph", name="Typed")
    kept = tool("get_node_graph", name="Typed")
    box.p_expression = "amp + other"
    after = held()
    record("I_a_formula_that_cannot_be_read_keeps_its_inputs",
           before == broken == (["amp"], 5) and after == (["amp", "other"], 5)
           and "cannot be read" in str(wrong) and kept.get("status") != "error",
           {"before": before, "broken": broken, "after": after, "check": wrong})

    graph("Said", [node("o", "objects", names="Cloth0"), node("m", "material"), node("g", "group", name="G"),
                   node("a", "vertex_attribute", name="Nothing"), node("t", "object_transform", object="Floor"),
                   node("x", "separate_xyz"), node("s", "math", {"operation": "ADD"})],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
           ("t.location", "x.vector"), ("x.y", "s.a"), ("a.value", "s.b"), ("s.value", "m.bend")])
    said = must("check_node_graph", name="Said")
    texts = [w["message"] for w in said["warnings"]]
    cloth.vertex_groups.active_index = painted.index
    bpy.context.view_layer.objects.active = cloth
    must("create_node_graph", name="Brush")
    brush = bpy.data.node_groups["Brush"]
    weight = brush.nodes.new("PPFSolverNode_vertex_attribute")
    mod("nodes.editor")._paint_with_active_group(bpy.context, [weight])
    named = next(s for s in weight.inputs if s.identifier == "name").value
    record("J_what_a_map_cannot_mean_is_said",
           said["groups"][0]["material"]["bend"] == 6.0 and named == "Painted"
           and any("no vertex group or float attribute 'Nothing'" in t for t in texts)
           and any("at every vertex of Cloth0" in t for t in texts),
           {"warnings": texts, "bend": said["groups"][0]["material"], "named": named})

    tree_mod = mod("nodes.tree")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    region = next(r for r in area.regions if r.type == "WINDOW")
    must("create_node_graph", name="Menu")
    menu = bpy.data.node_groups["Menu"]
    space.node_tree = menu
    wrong = {}
    for recipe in mod("nodes.recipes").RECIPES:
        before = len(menu.nodes)
        with bpy.context.temp_override(window=window, area=area, region=region, space_data=space):
            try:
                done = bpy.ops.ppf_nodes.add_recipe(recipe=recipe.id)
            except RuntimeError as exc:
                done = str(exc)
        if done != {"FINISHED"} or len(menu.nodes) - before != len(recipe.nodes):
            wrong[recipe.id] = [str(done), len(menu.nodes) - before]
    record("K_the_add_menu_adds_every_map_recipe", not wrong, {"wrong": wrong})

    graph("Pins", [node("o", "objects", names="Cloth0"), node("g", "group", name="G"),
                   node("p", "pin", {"source": "SELECTION"}), node("q", "pin", {"source": "SELECTION"}),
                   node("low", "expression", {"expression": "u < 0.01"}),
                   node("high", "expression", {"expression": "u > 0.99"})],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups"), ("low.value", "p.selection"),
           ("high.value", "q.selection"), ("p.pin", "g.pins"), ("q.pin", "g.pins")])
    pinned = {}
    for only in ("p", "q", ""):
        must("show_node_map", name="Pins", socket="selection", node=only)
        pinned[only] = set(np.flatnonzero(view.shown["weights"]["Cloth0"]).tolist())
    must("show_node_map", name="Pins")
    record("L_show_map_joins_the_pins_of_an_object",
           pinned["p"] and pinned["q"] and not pinned["p"] & pinned["q"] and pinned[""] == pinned["p"] | pinned["q"],
           {k: sorted(v) for k, v in pinned.items()})

    bpy.ops.curve.primitive_bezier_curve_add(location=(0.0, -12.0, 0.0))
    bpy.context.object.name = "Bezier"
    refused = {}
    for label, source in (("random", node("s", "random", {"domain": "VERTEX"}, minimum=10.0, maximum=20.0)),
                          ("group", node("s", "vertex_attribute", name="Painted"))):
        graph("Curve " + label, [node("o", "objects", names="Bezier"), node("m", "material", {"object_type": "ROD"}),
                                 node("g", "group", {"object_type": "ROD"}, name="Wire"), source],
              [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
               ("s.value", "m.bend")])
        refused[label] = [e["message"] for e in must("check_node_graph", name="Curve " + label)["errors"]]
    record("M_a_curve_takes_no_value_per_vertex",
           all(rows and "use a mesh or Hair Curves" in rows[0] for rows in refused.values()), refused)

    sheet = bpy.data.objects["Cloth0"]
    group = sheet.vertex_groups.new(name="Brush")
    group.add([0, 1], 1.0, "REPLACE")
    graph("Painting", [node("o", "objects", names="Cloth0"), node("m", "material"), node("g", "group", name="Brush"),
                    node("s", "vertex_attribute", name="Brush")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
           ("s.value", "m.bend")])
    must("show_node_map", name="Painting", socket="bend")
    bpy.context.view_layer.update()
    before = float(view.shown["weights"]["Cloth0"].sum())
    group.add([2, 3, 4], 1.0, "REPLACE")
    sheet.data.update()
    bpy.context.view_layer.update()
    waiting = bpy.app.timers.is_registered(view._reread)
    if waiting:
        view._reread()
        bpy.app.timers.unregister(view._reread)
    after = float(view.shown["weights"]["Cloth0"].sum())
    # Reading the map again is not itself an edit, or it would never rest.
    bpy.context.view_layer.update()
    again = bpy.app.timers.is_registered(view._reread)
    must("show_node_map", name="Painting")
    record("N_show_map_follows_a_mesh_edit", (before, after, waiting, again) == (2.0, 5.0, True, False),
           {"before": before, "after": after, "waiting": waiting, "again": again})

    held = sheet.data.attributes.new("Held", "FLOAT", "POINT")
    for i, row in enumerate(held.data):
        row.value = float(i % 3)
    wrong = {}
    bpy.context.view_layer.objects.active = sheet
    for label, source, output in (
            ("attribute", node("s", "vertex_attribute", name="Held"), "value"),
            ("image", node("s", "image_texture", image="Ramp"), "value"),
            ("uv", node("s", "uv"), "u")):
        name = "Editing " + label
        graph(name, [node("o", "objects", names="Cloth0"), node("m", "material"), node("g", "group", name="G"),
                     source],
              [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups"),
               ("s." + output, "m.bend")])
        must("show_node_map", name=name, socket="bend")
        bpy.ops.object.mode_set(mode="EDIT")
        try:
            view.refresh(bpy.data.node_groups[name])
            kept = bool(view.shown)
            checked = [e["message"] for e in must("check_node_graph", name=name)["errors"]]
            clicked = tool("show_node_map", name=name, socket="bend")
        finally:
            bpy.ops.object.mode_set(mode="OBJECT")
        said = "leave Edit Mode on Cloth0 first"
        if not (kept and checked and said in checked[0] and said in clicked.get("message", "")):
            wrong[label] = {"kept": kept, "check": checked, "show": clicked}
        must("show_node_map", name=name)
    record("O_edit_mode_keeps_a_map_it_cannot_read", not wrong, wrong)

    scene = bpy.context.scene
    scene.frame_set(1)

    def grid(name, location, size):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=size, location=location)
        bpy.context.object.name = name
        return bpy.context.object

    flag = grid("Flag", (0.0, -20.0, 0.0), 2.0)
    flag.shape_key_add(name="Basis")
    stand = flag.shape_key_add(name="Stand")
    for point in stand.data:
        point.co.z = point.co.y
    stand.value = 1.0
    body = grid("Body", (0.0, -20.0, 0.0), 0.2)
    armature = bpy.data.armatures.new("Bones")
    rig = bpy.data.objects.new("Rig", armature)
    scene.collection.objects.link(rig)
    rig.location = body.location
    bpy.context.view_layer.objects.active = rig
    bpy.ops.object.mode_set(mode="EDIT")
    bone = armature.edit_bones.new("B")
    bone.head, bone.tail = (0.0, 0.0, 0.0), (0.0, 1.0, 0.0)
    bpy.ops.object.mode_set(mode="OBJECT")
    body.vertex_groups.new(name="B").add(range(len(body.data.vertices)), 1.0, "REPLACE")
    body.modifiers.new("Armature", "ARMATURE").object = rig
    pose = rig.pose.bones["B"]
    pose.location = (5.0, 0.0, 0.0)
    pose.keyframe_insert("location", frame=1)
    pose.location = (-5.0, 0.0, 0.0)
    pose.keyframe_insert("location", frame=40)
    scene.frame_set(1)

    def changes_at_start():
        frame = scene.frame_current
        scene.frame_set(1)
        left = changes("Posed")
        scene.frame_set(frame)
        return left

    def read(source, output, **given):
        if "Posed" in bpy.data.node_groups:
            must("delete_node_graph", name="Posed")
        graph("Posed", [node("o", "objects", names="Flag"), node("m", "material"), node("g", "group", name="Posed"),
                        node("s", source, **given), node("x", "separate_xyz"),
                        node("up", "math", {"operation": "ADD"}, b=10.0)],
              [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups")]
              + ([("s.position", "x.vector"), ("x." + output, "up.a"), ("up.value", "m.bend")]
                 if source == "vertex_info"
                 else [("s." + output, "m.bend")]))
        rows = must("get_node_maps", name="Posed", include_values=True)["maps"]
        return np.array(rows[0]["objects"][0]["values"])

    near = read("distance", "distance", object="Body")
    points = np.array([flag.matrix_world @ v.co for v in stand.data])
    nearest = points[int(np.argmin(near)), 0]
    height = read("vertex_info", "z") - 10.0
    normals = mod("nodes.world").World(scene).vertices("Flag")[1]
    body.modifiers.new("Subdivision", "SUBSURF").levels = 1
    subdivided = read("distance", "distance", object="Body")
    record("P_positions_are_those_the_solver_starts_from",
           nearest == 1.0
           and np.allclose(height, points[:, 2], atol=1e-5)
           and np.allclose(np.abs(normals @ (0.0, -1.0, 1.0)), np.sqrt(2.0), atol=1e-4)
           and np.allclose(subdivided, near, atol=1e-5) and all(m.show_viewport for m in body.modifiers),
           {"nearest_x": float(nearest), "subdivided": float(np.abs(subdivided - near).max())})

    scene.frame_set(1)
    read("distance", "distance", object="Body")
    must("show_node_map", name="Posed", socket="bend")
    drawn = view._shape(flag, view.shown["posed"]["Flag"])[0]
    seen_z = float(drawn[:, 2].max())
    bpy.context.view_layer.update()
    waiting = bpy.app.timers.is_registered(view._reread)
    if waiting:
        bpy.app.timers.unregister(view._reread)
    scene.frame_set(40)
    pose.location = (2.0, 0.0, 0.0)  # Not keyed: a move of the timeline would drop it.
    held = view.shown["weights"]["Flag"].copy()
    view._reread()
    bpy.context.view_layer.update()
    kept = (scene.frame_current, round(pose.location.x, 3), bool(view.shown),
            bool(np.allclose(view.shown.get("weights", {}).get("Flag", 0), held)))
    looped = bpy.app.timers.is_registered(view._reread)
    must("show_node_map", name="Posed")
    scene.frame_set(1)
    record("Q_show_map_draws_where_the_object_is_seen",
           abs(seen_z - 1.0) < 1e-5 and kept == (40, 2.0, True, True),
           {"seen_z": seen_z, "kept": kept, "waiting": waiting, "looped": looped})

    editor = mod("nodes.editor")
    read("distance", "distance", object="Body")
    must("apply_node_graph", name="Posed")
    tree = bpy.data.node_groups["Posed"]
    tree.auto_apply = True
    scene.frame_set(40)
    pose.location = (2.0, 0.0, 0.0)  # Not keyed.
    at = lambda: (scene.frame_current, round(pose.location.x, 3))
    why = "go to the starting frame 1 to read Body"
    seen = {}
    checked = must("check_node_graph", name="Posed")
    seen["check"] = (at(), why in str(checked["errors"]))
    shown = tool("show_node_map", name="Posed", socket="bend")
    seen["show"] = (at(), why in shown.get("message", ""))
    maps = tool("get_node_maps", name="Posed")
    seen["maps"] = (at(), why in maps.get("message", ""))
    editor._auto_apply_now()
    said = [text for _, text in editor.status(scene, tree)]
    seen["auto"] = (at(), any("Auto Apply waits" in text and "starting frame 1" in text for text in said))
    if bpy.app.timers.is_registered(editor._auto_apply):
        bpy.app.timers.unregister(editor._auto_apply)
    scene.frame_set(1)
    resumed = bpy.app.timers.is_registered(editor._auto_apply)
    editor._auto_apply_now()
    after = [text for _, text in editor.status(scene, tree)]
    # An Apply is asked for, so it reads the starting frame and comes back.
    edit("Posed", {"op": "set", "id": "o", "values": {"names": "Flag"}})
    scene.frame_set(40)
    must("apply_node_graph", name="Posed")
    wrote = (scene.frame_current, changes_at_start())
    tree.auto_apply = False
    # Nothing below changes with the frame, so each is read at frame 40.
    still = {}
    pc2 = mod("core.pc2")
    state = mod("models.groups").get_addon_data(scene).state
    start = state.frame_start
    state.use_scene_frame_start, state.frame_start = False, 5

    def parked(label, subject):
        must("show_node_map", name="Posed", socket="bend")
        bpy.context.view_layer.update()
        view._batches.clear()
        view._batches.update({n: None for n in view.shown["weights"]})
        scene.frame_set(41)
        kept_batches = sorted(view._batches)
        scene.frame_set(40)
        reply = tool("get_node_maps", name="Posed")
        checked = must("check_node_graph", name="Posed")
        still[label] = {"maps": reply.get("status"), "check": checked["errors"], "batches": kept_batches,
                        "drawn": sorted(view.shown["weights"]), "moves": mod("nodes.world").changes_over_time(subject)}
        must("show_node_map", name="Posed")

    edit("Posed", {"op": "set", "id": "o", "values": {"names": "Flag"}})
    rig.animation_data_clear()
    pose.location = (5.0, 0.0, 0.0)
    body.modifiers.remove(body.modifiers["Subdivision"])
    scene.frame_set(40)
    parked("static_rig", body)
    body.animation_data_create()
    flag.animation_data_create()
    parked("empty_animation", flag)
    flag.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE").show_viewport = True
    pc2.sync_cache_visibility_keys(flag, 5)
    keyed = bool(mod("core.utils").get_id_fcurves(flag))
    scene.frame_set(40)
    # The cache is what the view shows, so its drawing follows the frame.
    must("show_node_map", name="Posed", socket="bend")
    view._batches.clear()
    view._batches["Flag"] = None
    scene.frame_set(41)
    redrawn = "Flag" not in view._batches
    scene.frame_set(40)
    reply = tool("get_node_maps", name="Posed")
    checked = must("check_node_graph", name="Posed")
    fetched = {"keyed": keyed, "maps": reply.get("status"), "check": checked["errors"], "redrawn": redrawn}
    must("show_node_map", name="Posed")
    flag.modifiers.remove(flag.modifiers[pc2.MODIFIER_NAME])
    # An animated target of a still rig does move what is read.
    empty = bpy.data.objects.new("Aim", None)
    scene.collection.objects.link(empty)
    empty.keyframe_insert("location", frame=1)
    rig.parent = empty
    moving = mod("nodes.world").changes_over_time(body)
    rig.parent = None
    state.use_scene_frame_start, state.frame_start = True, start

    def empty_at(name, location):
        made = bpy.data.objects.new(name, None)
        made.location = location
        scene.collection.objects.link(made)
        return made

    moves = mod("nodes.world").changes_over_time
    goal = empty_at("Goal", (0.5, -19.5, 0.0))
    reach = pose.constraints.new("IK")
    reach.target = goal
    pose.constraints.new("LIMIT_ROTATION")
    scene.frame_set(40)
    parked("still_ik", body)
    chain = {"still_ik": moves(body)}
    far = empty_at("Far", (1.0, -19.0, 0.0))
    goal.constraints.new("COPY_LOCATION").target = far
    chain["still_chain"] = moves(body)
    # A cycle of constraints ends, still while nothing on it is animated.
    loop = far.constraints.new("COPY_ROTATION")
    loop.target = goal
    chain["still_cycle"] = moves(body)
    far.keyframe_insert("location", frame=1)
    chain["animated_end_of_cycle"] = moves(body)
    far.constraints.remove(loop)
    chain["animated_end_of_chain"] = moves(body)
    refused = must("check_node_graph", name="Posed")["errors"]
    far.animation_data_clear()
    goal.constraints.clear()
    goal.keyframe_insert("location", frame=1)
    chain["animated_ik_target"] = moves(body)
    goal.animation_data_clear()
    reach.target = None
    pose.constraints.new("FOLLOW_PATH")
    chain["follows_path"] = moves(body)
    for held in list(pose.constraints):
        pose.constraints.remove(held)

    # A target's shape may come from what its modifiers read.
    mover = grid("Mover", (0.0, -24.0, 0.0), 1.0)
    mover.keyframe_insert("location", frame=1)
    target = grid("Target", (0.0, -26.0, 0.0), 1.0)
    subject = empty_at("Follower", (0.0, -26.0, 0.0))
    subject.constraints.new("SHRINKWRAP").target = target

    def both():
        # As what a constraint reads, and as what a distance is measured to.
        return (moves(subject), moves(target))

    def nodes_on(build):
        tree = bpy.data.node_groups.new("Shape", "GeometryNodeTree")
        tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        end = tree.nodes.new("NodeGroupOutput")
        tree.links.new(build(tree), end.inputs[0])
        target.modifiers.new("Nodes", "NODES").node_group = tree
        found = both()
        target.modifiers.clear()
        return found

    def from_object(tree):
        read_object = tree.nodes.new("GeometryNodeObjectInfo")
        read_object.inputs["Object"].default_value = mover
        return read_object.outputs["Geometry"]

    def timed_cube(tree):
        cube = tree.nodes.new("GeometryNodeMeshCube")
        tree.links.new(tree.nodes.new("GeometryNodeInputSceneTime").outputs["Frame"], cube.inputs["Size"])
        return cube.outputs["Mesh"]

    shaped = {}
    operands = bpy.data.collections.new("Operands")
    scene.collection.children.link(operands)
    operands.objects.link(mover)
    boolean = target.modifiers.new("Boolean", "BOOLEAN")
    boolean.operand_type, boolean.collection = "COLLECTION", operands
    shaped["boolean_collection"] = both()
    target.modifiers.clear()
    shaped["object_info"] = nodes_on(from_object)
    shaped["scene_time"] = nodes_on(timed_cube)
    # Particle Instance copies its vertices off an emitter that itself stands still.
    target.modifiers.new("Instance", "PARTICLE_INSTANCE").object = grid("Emitter", (0.0, -28.0, 0.0), 1.0)
    shaped["particle_instance"] = both()
    target.modifiers.clear()
    essentials = os.path.join(bpy.utils.system_resource("DATAFILES"), "assets", "nodes",
                              "geometry_nodes_essentials.blend")
    with bpy.data.libraries.load(essentials) as (held_by_file, wanted_from_file):
        wanted_from_file.node_groups = ["Smooth by Angle"]
    target.modifiers.new("Smooth by Angle", "NODES").node_group = wanted_from_file.node_groups[0]
    shaped["smooth_by_angle"] = both()
    target.modifiers.clear()
    record("T_a_constraint_moves_only_with_what_it_reads",
           chain == {"still_ik": False, "still_chain": False, "still_cycle": False, "animated_end_of_cycle": True,
                     "animated_end_of_chain": True, "animated_ik_target": True, "follows_path": True}
           and shaped == {"boolean_collection": (True, True), "object_info": (True, True), "scene_time": (True, True),
                          "particle_instance": (True, True), "smooth_by_angle": (False, False)}
           and still["still_ik"]["maps"] == "success" and not still["still_ik"]["check"]
           and "go to the starting frame" in str(refused),
           {"moves": chain, "shaped": shaped, "still_ik": still["still_ik"], "refused": refused})

    record("S_what_stands_still_is_read_anywhere",
           all(s["maps"] == "success" and not s["check"] and s["batches"] == s["drawn"] and not s["moves"]
               for s in still.values())
           and fetched == {"keyed": True, "maps": "success", "check": [], "redrawn": True} and moving,
           {"still": still, "fetched": fetched, "moving": moving})

    record("R_only_a_write_moves_the_timeline",
           all(v == ((40, 2.0), True) for v in seen.values()) and resumed
           and not any("Auto Apply waits" in text for text in after) and wrote == (40, []),
           {"seen": seen, "said": said, "resumed": resumed, "after": after, "wrote": wrote})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
