# File: scenarios/bl_nodes_material.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Material, Dynamics Group and padlock nodes, against what the panels do.
#
#   A. rod_defaults_are_a_rod_groups: the ROD inputs start from what a new ROD
#      group holds, and a setting taken off a node goes back to that.
#   B. inputs_read_as_the_panel_labels_them: labels, tooltips, angle and percent
#      widgets, and a widget that holds a value to its limits.
#   C. add_setting_starts_from_the_base: an added setting takes the preset's
#      value, and one behind a checkbox brings the checkbox.
#   D. an_empty_material_takes_the_group_type: and a type change says what it
#      removed, keeping Poisson's ratio.
#   E. idle_values_warn_and_padlocks_take_labels.
#   F. the_scene_graph_leaves_out_a_plain_look.
#   G. a_group_type_change_carries: an empty material follows the group, and a
#      group that leaves ROD holds what a new one of its type does.
#   H. a_hand_padlock_is_not_overwritten.
#   I. a_pin_strength_turns_pull_on.
#   J. a_value_leaves_with_its_padlock: both taken off the graph at once.
#   K. a_scene_graph_padlock_comes_off: a padlock Graph from Scene read.
#   L. a_merge_setting_taken_off_goes_back to its default.
#   M. a_merge_survives_a_move between groups, in the Apply that moves.
#   N. a_muted_padlock_node_keeps_the_material.
#   O. all_objects_does_not_fight_an_allow_node.
#
# No server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_rod_defaults_are_a_rod_groups",
    "B_inputs_read_as_the_panel_labels_them",
    "C_add_setting_starts_from_the_base",
    "D_an_empty_material_takes_the_group_type",
    "E_idle_values_warn_and_padlocks_take_labels",
    "F_the_scene_graph_leaves_out_a_plain_look",
    "G_a_group_type_change_carries",
    "H_a_hand_padlock_is_not_overwritten",
    "I_a_pin_strength_turns_pull_on",
    "J_a_value_leaves_with_its_padlock",
    "K_a_scene_graph_padlock_comes_off",
    "L_a_merge_setting_taken_off_goes_back",
    "M_a_merge_survives_a_move",
    "N_a_muted_padlock_node_keeps_the_material",
    "O_all_objects_does_not_fight_an_allow_node",
)

_DRIVER_BODY = r"""
try:
    sheets()
    tree_mod, editor = mod("nodes.tree"), mod("nodes.editor")
    catalog = mod("nodes.facts").catalog()
    rod = bpy.data.meshes.new("Rod")
    rod.from_pydata([(0, 0, 0), (1, 0, 0), (2, 0, 0)], [(0, 1), (1, 2)], [])
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Rod", rod))

    def near(a, b):
        return abs(float(a) - b) < 1e-5

    def held(uuid, *names):
        rows = must("get_group_material_properties", group_uuid=uuid)["properties"]
        return [rows[n]["value"] for n in names]

    graph("R", [node("o", "objects", names="Rod"), node("m", "material", {"object_type": "ROD"}),
                node("g", "group", {"object_type": "ROD"}, name="Strand")],
          [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups")])
    starts = {n: s.default for n, s in catalog.inputs("material", {"object_type": "ROD"}).items()}
    must("apply_node_graph", name="R")
    uuid = groups()["Strand"]["uuid"]
    fresh = held(uuid, "bend", "contact_offset")
    edit("R", {"op": "set", "id": "m", "values": {"bend": 5.0, "contact_offset": 0.01}})
    must("apply_node_graph", name="R")
    edit("R", {"op": "set", "id": "m", "values": {"bend": None, "contact_offset": None}})
    must("apply_node_graph", name="R")
    back = held(uuid, "bend", "contact_offset")
    record("A_rod_defaults_are_a_rod_groups",
           near(starts["bend"], fresh[0]) and near(starts["contact_offset"], fresh[1])
           and near(back[0], fresh[0]) and near(back[1], fresh[1]),
           {"starts": [starts["bend"], starts["contact_offset"]], "fresh": fresh, "back": back})

    tree = bpy.data.node_groups.new("T", tree_mod.TREE_ID)
    mat = tree.nodes.new(tree_mod.NODE_PREFIX + "material")
    for name in ("shell_density", "bend_plasticity_threshold", "strain_limit_percent", "friction", "contact_gap_rat"):
        mat.rebuild((name,))
    by = {s.identifier: s for s in mat.inputs}
    specs = catalog.inputs("material", {"object_type": "SHELL"})
    widgets = {n: tree_mod.widget_of(specs[n]) for n in by if n != "base"}
    by["friction"].ui = 7.0
    record("B_inputs_read_as_the_panel_labels_them",
           by["shell_density"].name == "Density (kg/m\u00b2)" and by["shell_density"].description
           and widgets["bend_plasticity_threshold"] == "ui_angle" and widgets["strain_limit_percent"] == "ui_percent"
           and widgets["contact_gap_rat"] == "ui_fine" and near(by["friction"].value, 1.0),
           {"name": by["shell_density"].name, "widgets": widgets, "friction": by["friction"].value})

    preset = tree.nodes.new(tree_mod.NODE_PREFIX + "material_preset")
    preset.inputs["preset"].value = "Cotton"
    base = tree.nodes.new(tree_mod.NODE_PREFIX + "material")
    tree.links.new(preset.outputs[0], base.inputs["base"])
    editor.add_setting(base, "friction")
    editor.add_setting(base, "inflate_pressure")
    got = {s.identifier: s.value for s in base.inputs if s.identifier != "base"}
    record("C_add_setting_starts_from_the_base",
           near(got.get("friction", -1), 0.35) and got.get("enable_inflate") is True, {"got": got})

    group = tree.nodes.new(tree_mod.NODE_PREFIX + "group")
    group.p_object_type = "SOLID"
    empty = tree.nodes.new(tree_mod.NODE_PREFIX + "material")
    link = tree.links.new(empty.outputs[0], group.inputs["material"])
    # Blender calls this for a link dragged in the editor, not for one made here.
    empty.insert_link(link)
    taken = empty.p_object_type
    editor.add_setting(empty, "solid_poisson_ratio")
    editor.add_setting(empty, "solid_density")
    empty.inputs["solid_poisson_ratio"].value = 0.2
    empty.p_object_type = "SHELL"
    kept = empty.inputs.get("shell_poisson_ratio")
    said = tree_mod.cautions.get(tree.session_uid, {}).get(empty.name, [])
    record("D_an_empty_material_takes_the_group_type",
           taken == "SOLID" and kept is not None and near(kept.value, 0.2) and len(said) == 1 and "Density" in said[0],
           {"taken": taken, "said": said})

    graph("W", [node("o", "objects", names="Cloth0"),
                node("m", "material", stitch_stiffness=3.0, bend_plasticity=0.7, enable_bend_plasticity=True,
                     bend_rest_angle_source="FROM_REFERENCE"),
                node("l", "lock_material", parameters="Friction, young's modulus"),
                node("g", "group")],
          [("o.objects", "g.objects"), ("m.material", "l.material"), ("l.material", "g.material"),
           ("g.group", "Setup.groups")])
    reply = must("check_node_graph", name="W")
    text = " | ".join(w["message"] for w in reply["warnings"])
    record("E_idle_values_warn_and_padlocks_take_labels",
           not reply["errors"] and "loose-edge" in text and "FROM_REFERENCE" not in text,
           {"errors": reply["errors"], "warnings": text})

    made = must("node_graph_from_scene", name="S")
    doc = must("get_node_graph", name="S")["graph"]
    looks = [sorted(n["values"]) for n in doc["nodes"] if n["type"] == "group"]
    record("F_the_scene_graph_leaves_out_a_plain_look",
           looks and not any({"color", "alpha", "show_color", "pin_size"} & set(v) for v in looks), {"looks": looks})
    group.p_object_type = "SHELL"
    follower = tree.nodes.new(tree_mod.NODE_PREFIX + "material")
    fed = tree.nodes.new(tree_mod.NODE_PREFIX + "group")
    tree.links.new(follower.outputs[0], fed.inputs["material"])
    fed.p_object_type = "SOLID"

    def typed(kind):
        if not bpy.data.node_groups.get("Y"):
            graph("Y", [node("o", "objects", names="Cloth1"), node("m", "material", {"object_type": kind}),
                        node("g", "group", {"object_type": kind}, name="Turns")],
                  [("o.objects", "g.objects"), ("m.material", "g.material"), ("g.group", "Setup.groups")])
        else:
            edit("Y", {"op": "set", "id": "m", "props": {"object_type": kind}},
                 {"op": "set", "id": "g", "props": {"object_type": kind}})
        must("apply_node_graph", name="Y")
        uuid = groups()["Turns"]["uuid"]
        live = mod("models.groups").get_active_group_by_uuid(bpy.context.scene, uuid)
        return [*held(uuid, "bend", "contact_offset"), live.use_group_bounding_box_diagonal]

    must("delete_group", group_uuid=groups()["Strand"]["uuid"])
    first = typed("SHELL")
    typed("ROD")
    again = typed("SHELL")
    record("G_a_group_type_change_carries", follower.p_object_type == "SOLID" and first == again,
           {"follower": follower.p_object_type, "first": first, "again": again})

    uuid = groups()["Turns"]["uuid"]
    must("set_group_material_properties", group_uuid=uuid, properties={"friction": 0.9})
    must("set_group_material_locks", group_uuid=uuid, locks={"friction": True})
    edit("Y", {"op": "set", "id": "m", "values": {"friction": 0.3}})
    refused = must("check_node_graph", name="Y")["errors"]
    edit("Y", {"op": "add", "node": node("l", "lock_material", parameters="friction")},
         {"op": "link", "from": "m.material", "to": "l.material"},
         {"op": "link", "from": "l.material", "to": "g.material"})
    must("apply_node_graph", name="Y")
    record("H_a_hand_padlock_is_not_overwritten",
           len(refused) == 1 and "padlocked" in refused[0]["message"] and near(held(uuid, "friction")[0], 0.3),
           {"refused": refused, "friction": held(uuid, "friction")})

    bpy.data.objects["Cloth2"].vertex_groups.new(name="top").add([0], 1.0, "REPLACE")
    graph("P", [node("o", "objects", names="Cloth2"), node("p", "pin", vertex_group="top", pull_strength=2.0,
                                                          pin_duration=20),
                node("g", "group", name="Pinned")],
          [("o.objects", "g.objects"), ("p.pin", "g.pins"), ("g.group", "Setup.groups")])
    must("apply_node_graph", name="P")
    pin = must("list_pins", group_uuid=groups()["Pinned"]["uuid"])["pins"][0]
    hung = tree.nodes.new(tree_mod.NODE_PREFIX + "pin")
    editor.add_setting(hung, "pull_strength")
    record("I_a_pin_strength_turns_pull_on",
           pin["use_pull"] and pin["use_pin_duration"] and hung.inputs["use_pull"].value,
           {"pin": pin})

    def live(name):
        return mod("models.groups").get_active_group_by_uuid(bpy.context.scene, groups()[name]["uuid"])

    def unlock_node(graph_name, lock, material, group):
        edit(graph_name, {"op": "remove", "id": lock}, {"op": "link", "from": material + ".material", "to": group + ".material"})

    for group in groups().values():
        must("delete_group", group_uuid=group["uuid"])
    graph("J", [node("o", "objects", names="Cloth0"), node("m", "material", friction=0.9),
                node("l", "lock_material", parameters="friction"), node("g", "group", name="Held")],
          [("o.objects", "g.objects"), ("m.material", "l.material"), ("l.material", "g.material"),
           ("g.group", "Setup.groups")])
    must("apply_node_graph", name="J")
    plain = catalog.inputs("material", {"object_type": "SHELL"})["friction"].default
    edit("J", {"op": "set", "id": "m", "values": {"friction": None}})
    unlock_node("J", "l", "m", "g")
    must("apply_node_graph", name="J")
    record("J_a_value_leaves_with_its_padlock",
           near(live("Held").friction, plain) and not live("Held").lock_friction,
           {"friction": live("Held").friction, "locked": live("Held").lock_friction})

    must("set_group_material_properties", group_uuid=groups()["Held"]["uuid"], properties={"friction": 0.8})
    must("set_group_material_locks", group_uuid=groups()["Held"]["uuid"], locks={"friction": True})
    must("node_graph_from_scene", name="K")
    doc = must("get_node_graph", name="K")["graph"]
    ids = {n["type"]: n["id"] for n in doc["nodes"]}
    unlock_node("K", ids["lock_material"], ids["material"], ids["group"])
    must("apply_node_graph", name="K")
    record("K_a_scene_graph_padlock_comes_off", not live("Held").lock_friction,
           {"locked": live("Held").lock_friction})

    must("delete_group", group_uuid=groups()["Held"]["uuid"])
    bpy.data.objects["Cloth1"].location.x = bpy.data.objects["Cloth0"].location.x + 2.01
    graph("L", [node("o", "objects", names="Cloth0, Cloth1"), node("a", "objects", names="Cloth0"),
                node("b", "objects", names="Cloth1"), node("g", "group", name="Seamed"),
                node("j", "merge", stitch_stiffness=5.0, show_stitch=False)],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups"), ("a.objects", "j.a"),
           ("b.objects", "j.b"), ("j.scene", "Setup.scene")])
    must("apply_node_graph", name="L")
    given = must("list_merge_pairs")["pairs"][0]
    edit("L", {"op": "set", "id": "j", "values": {"stitch_stiffness": None, "show_stitch": None}})
    must("apply_node_graph", name="L")
    taken = must("list_merge_pairs")["pairs"][0]
    record("L_a_merge_setting_taken_off_goes_back",
           near(given["stitch_stiffness"], 5.0) and not given["show_stitch"]
           and near(taken["stitch_stiffness"], 1.0) and taken["show_stitch"] and not changes("L"),
           {"given": given, "taken": taken})

    edit("L", {"op": "set", "id": "o", "values": {"names": "Cloth0"}},
         {"op": "add", "node": node("h", "group", name="Other")}, {"op": "link", "from": "b.objects", "to": "h.objects"},
         {"op": "link", "from": "h.group", "to": "Setup.groups"})
    must("apply_node_graph", name="L")
    moved = must("list_merge_pairs")["pairs"]
    record("M_a_merge_survives_a_move",
           len(moved) == 1 and moved[0]["stitch_row_count"] > 0 and not changes("L"), {"pairs": moved})

    for group in groups().values():
        must("delete_group", group_uuid=group["uuid"])
    graph("N", [node("o", "objects", names="Cloth0, Cloth1"), node("a", "objects", names="Cloth0"),
                node("m", "material", friction=0.3, allow_self_intersection=True),
                node("l", "lock_material", parameters="friction"), node("g", "group", name="Muted"),
                node("in", "in_objects"), node("w", "allow_intersection", {"allowance": "self"})],
          [("o.objects", "g.objects"), ("m.material", "l.material"), ("l.material", "g.material"),
           ("a.objects", "in.objects"), ("in.result", "w.where"), ("w.setting", "g.settings"),
           ("g.group", "Setup.groups")])
    must("apply_node_graph", name="N")
    edit("N", {"op": "set", "id": "l", "mute": True})
    must("apply_node_graph", name="N")
    record("N_a_muted_padlock_node_keeps_the_material",
           near(live("Muted").friction, 0.3) and not live("Muted").lock_friction,
           {"friction": live("Muted").friction, "locked": live("Muted").lock_friction})

    edit("N", {"op": "set", "id": "m", "values": {"allow_self_intersection_all_objects": True}})
    both = must("check_node_graph", name="N")["errors"]
    edit("N", {"op": "set", "id": "m", "values": {"allow_self_intersection_all_objects": False}})
    must("apply_node_graph", name="N")
    edit("N", {"op": "set", "id": "m", "values": {"allow_self_intersection_all_objects": None}})
    must("apply_node_graph", name="N")
    every = live("Muted").allow_self_intersection_all_objects
    record("O_all_objects_does_not_fight_an_allow_node",
           len(both) == 1 and "Allow Intersection" in both[0]["message"] and not every and not changes("N"),
           {"errors": both, "all_objects": every, "changes": changes("N")})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
