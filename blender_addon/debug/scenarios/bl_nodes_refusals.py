# File: scenarios/bl_nodes_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Apply's tools would refuse, said by Check before anything is written,
# and the pin button on one object of several.
#
#   A. check_refuses_it: each setting its tool refuses is an error of Check,
#      and Apply writes no group.
#   B. empty_settings_apply: Object Locks and Tetrahedralizer with nothing set.
#   C. a_pin_of_one_object_is_limited: New from Selected Vertices wires Where to
#      the edited object when the pin reaches another one.
#   D. a_refused_write_keeps_the_pin: an Apply a pin's tool refuses leaves the
#      pin's settings and operations, and leaves no new pin. What Check did not
#      foresee is stood in for by asking it nothing.
#   E. windows_are_judged_from_the_start_frame: Check takes and refuses what
#      the operation tools do in a scene that starts later than frame 1.
#   F. graph_from_scene_keeps_windows: an End of frame 60 is still said, so an
#      edit keeps the window.
#   G. a_held_pin_value_applies: a pin setting at its default, set alone, is no
#      write for Apply to be refused for.
#   H. a_dynamic_parameter_reapplies: an edited Dynamic Parameter node writes
#      its new keys, a keyframe added by hand is taken back off, and removing
#      the node removes the keys.
#   I. graph_from_scene_hides_the_preview_size: the arrow counts kept while
#      Visualize is off are not written to another scene.
#   J. a_curve_pin_says_how_to_make_one: a selection and an unknown vertex group
#      on a curve are refused with the tool that pins a curve, and the pin that
#      tool makes then applies.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_check_refuses_it",
    "B_empty_settings_apply",
    "C_a_pin_of_one_object_is_limited",
    "D_a_refused_write_keeps_the_pin",
    "E_windows_are_judged_from_the_start_frame",
    "F_graph_from_scene_keeps_windows",
    "G_a_held_pin_value_applies",
    "H_a_dynamic_parameter_reapplies",
    "I_graph_from_scene_hides_the_preview_size",
    "J_a_curve_pin_says_how_to_make_one",
)

_DRIVER_BODY = r"""
try:
    sheets()

    def built(name, object_type, extra, links):
        graph(name, [node("o", "objects", names="Cloth0"), node("g", "group", {"object_type": object_type})] + extra,
              [("o.objects", "g.objects"), ("g.group", "Setup.groups")] + links)

    def one(kind, props=None, /, **values):
        return [node("s", kind, props, **values)], [("s.setting", "g.settings")]

    def spin(**values):
        return ([node("p", "pin", vertex_group="pin"), node("op", "pin_operation", {"op_type": "SPIN"}, **values)],
                [("op.operation", "p.operations"), ("p.pin", "g.pins")])

    def pin_of(**values):
        return [node("p", "pin", vertex_group="pin", **values)], [("p.pin", "g.pins")]

    def scene_part(part):
        return [part], [(part["id"] + ".scene", "Setup.scene")]

    def keyed(part, socket, keys, kind="FLOAT"):
        nodes, links = scene_part(part)
        track = part["id"] + "_keys"
        return (nodes + [node(track, "keyframes", {"kind": kind} if kind == "VECTOR" else {}, keys=keys)],
                links + [(track + ".value", part["id"] + "." + socket)])

    def both(first, second):
        return first[0] + second[0], first[1] + second[1]

    bpy.data.objects["Cloth0"].vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
    refused = {
        "pin_tracking_shell": ("SHELL", pin_of(track_rest_pose_deformation=True)),
        "pin_tracking_partial": ("SOLID", pin_of(track_rest_pose_deformation=True)),
        "pin_threshold_shell": ("SHELL", pin_of(fix_weight_threshold=0.25)),
        "locks_static": ("STATIC", one("object_locks", lock_translation_enable=True)),
        "locks_axis_switch_off": ("SHELL", one("object_locks", lock_translation_axis=[0, 0, 1])),
        "hinge_shell": ("SHELL", one("hinge")),
        "tet_shell": ("SHELL", one("tetrahedralizer", tet_backend="TETGEN")),
        "tet_other_backend": ("SOLID", one("tetrahedralizer", tetgen_min_ratio=1.5)),
        "rest_mix_no_keys": ("SHELL", one("rest_shape", source="SHAPE_KEY_MIX")),
        "velocity_static": ("STATIC", one("velocity", speed=1.0, direction=[1, 0, 0])),
        "velocity_no_direction": ("SHELL", one("velocity", speed=1.0)),
        "window_static": ("STATIC", one("collision_window")),
        "static_spin_no_axis": ("STATIC", one("static_operation", {"op_type": "SPIN"}, spin_axis=[0, 0, 0])),
        "pin_spin_no_axis": ("SHELL", spin(spin_axis=[0, 0, 0])),
        "pin_spin_no_vertex": ("SHELL", spin(spin_center_vertex=999)),
        "wind_no_direction": ("SHELL", scene_part(node("s", "scene_settings", wind_strength=5.0))),
        "scene_gravity_taken": ("SHELL", scene_part(node(
            "s", "scene_settings", gravity=[0, 0, -1], use_scene_gravity=True))),
        "momentum_without_shell": ("SOLID", scene_part(node("s", "scene_settings", inactive_momentum_frames=5))),
        "keyed_gravity_taken": ("SHELL", keyed(
            node("s", "scene_settings", use_scene_gravity=True), "gravity", "1: 0 0 -9, 20: 0 0 -1", "VECTOR")),
        "schedule_gravity_taken": ("SHELL", both(
            keyed(node("d", "dynamic_parameter", {"param_type": "GRAVITY"}), "gravity",
                  "1: 0 0 -9, 20: 0 0 -1", "VECTOR"),
            scene_part(node("s", "scene_settings", use_scene_gravity=True)))),
        "schedule_value_out_of_range": ("SHELL", keyed(
            node("d", "dynamic_parameter", {"param_type": "AIR_DENSITY"}), "value", "1: 0.001, 20: 2")),
        "preview_size_while_hidden": ("SHELL", scene_part(node("s", "force_field", preview_resolution=[3, 3, 3]))),
        "no_such_collection": ("SHELL", scene_part(node("s", "force_field", collection="Nope"))),
        "collider_duration_off": ("SHELL", scene_part(node("s", "wall", name="W", active_duration=7))),
        "checkpoint_past_the_timeline": ("SHELL", scene_part(node("s", "checkpoints", frames="2000000"))),
    }
    said = {}
    for name, (object_type, (extra, links)) in refused.items():
        built(name, object_type, extra, links)
        errors = must("check_node_graph", name=name)["errors"]
        applied = tool("apply_node_graph", name=name)
        said[name] = [bool(errors), applied.get("status") == "error" and not groups()]
    record("A_check_refuses_it", all(v == [True, True] for v in said.values()), said)

    empty = {}
    for kind, object_type in (("object_locks", "SHELL"), ("tetrahedralizer", "SOLID")):
        extra, links = one(kind)
        built("empty_" + kind, object_type, extra, links)
        applied = tool("apply_node_graph", name="empty_" + kind)
        empty[kind] = [applied.get("status"), applied.get("message", ""), changes("empty_" + kind)]
        must("delete_group", group_uuid=next(iter(applied["group_uuids"].values())))
        must("delete_node_graph", name="empty_" + kind)
    record("B_empty_settings_apply", all(v[0] == "success" and v[2] == [] for v in empty.values()), empty)

    tree_mod = mod("nodes.tree")
    window = bpy.context.window_manager.windows[0]
    area = max(window.screen.areas, key=lambda a: a.width * a.height)
    area.ui_type = tree_mod.TREE_ID
    space = area.spaces.active
    graph("P", [node("o", "objects", names=["Cloth1", "Cloth2"]), node("g", "group"), node("p", "pin")],
          [("o.objects", "g.objects"), ("p.pin", "g.pins"), ("g.group", "Setup.groups")])
    space.node_tree = tree_mod.find_tree("P")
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
    region = next(r for r in area.regions if r.type == "WINDOW")
    with bpy.context.temp_override(window=window, area=area, region=region, space_data=space):
        bpy.ops.ppf_nodes.pin_from_selection(node="p", socket="vertex_group")
    bpy.ops.object.mode_set(mode="OBJECT")
    reply = must("check_node_graph", name="P")
    pins = [p for g in reply["groups"] for p in g["pins"]]
    record("C_a_pin_of_one_object_is_limited",
           not reply["errors"] and [p["object"] for p in pins] == ["Cloth1"],
           {"errors": reply["errors"], "pins": pins})

    def pinned(name, obj, **values):
        graph(name, [node("o", "objects", names=obj), node("g", "group", name=name),
                     node("p", "pin", vertex_group="pin", **values),
                     node("op", "pin_operation", {"op_type": "MOVE_BY"}, delta=[0, 0, 1])],
              [("o.objects", "g.objects"), ("op.operation", "p.operations"), ("p.pin", "g.pins"),
               ("g.group", "Setup.groups")])

    def held(uuid, obj):
        pins = must("list_pins", group_uuid=uuid)["pins"]
        ops = [must("list_pin_operations", group_uuid=uuid,
                    vertex_group_identifier=p["vertex_group_identifier"])["operations"] for p in pins]
        return [(p["pull_strength"], p["use_pull"]) for p in pins], ops

    for obj in ("Cloth0", "Cloth2"):
        if "pin" not in bpy.data.objects[obj].vertex_groups:
            bpy.data.objects[obj].vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")

    # Only a SOLID pin tracks its rest pose: the tool's refusal, met by Apply.
    refusals = mod("nodes.refusals")
    asked, refusals.pin_settings = refusals.pin_settings, lambda *a: ""
    pinned("D", "Cloth0", pull_strength=3.0)
    uuid = next(iter(must("apply_node_graph", name="D")["group_uuids"].values()))
    before = held(uuid, "Cloth0")
    edit("D", {"op": "set", "id": "p", "values": {"track_rest_pose_deformation": True}})
    changed = tool("apply_node_graph", name="D")
    after = held(uuid, "Cloth0")
    pinned("D2", "Cloth2", track_rest_pose_deformation=True)
    added = tool("apply_node_graph", name="D2")
    other = groups().get("D2", {})
    new_pins = must("list_pins", group_uuid=other["uuid"])["pins"] if other else []
    record("D_a_refused_write_keeps_the_pin",
           changed.get("status") == "error" and before == after and len(after[1][0]) == 1
           and added.get("status") == "error" and other and new_pins == [],
           {"before": before, "after": after, "changed": changed.get("message"),
            "added": added.get("message"), "new_pins": new_pins})
    refusals.pin_settings = asked
    for group in groups().values():
        must("delete_group", group_uuid=group["uuid"])

    state = mod("ui.state_types")
    default = state.PinVertexGroupItem.bl_rna.properties["fix_weight_threshold"].default
    pinned("G", "Cloth0", fix_weight_threshold=default)
    errors = must("check_node_graph", name="G")["errors"]
    held_reply = tool("apply_node_graph", name="G")
    record("G_a_held_pin_value_applies", not errors and held_reply.get("status") == "success",
           {"errors": errors, "reply": held_reply.get("message"), "default": default})
    for group in groups().values():
        must("delete_group", group_uuid=group["uuid"])

    must("set_scene_parameters", use_scene_frame_start=False, frame_start=30)
    pinned("E", "Cloth0")
    edit("E", {"op": "set", "id": "op", "values": {"frame_start": 70}})
    late = must("check_node_graph", name="E")["errors"]
    edit("E", {"op": "set", "id": "op", "values": {"frame_start": None, "frame_end": 20}})
    early = must("check_node_graph", name="E")["errors"]
    record("E_windows_are_judged_from_the_start_frame", not late and bool(early), {"late": late, "early": early})

    edit("E", {"op": "set", "id": "op", "values": {"frame_end": 60}})
    uuid = next(iter(must("apply_node_graph", name="E")["group_uuids"].values()))
    must("node_graph_from_scene", name="F")
    nodes = must("get_node_graph", name="F")["graph"]["nodes"]
    op = next(n for n in nodes if n["type"] == "pin_operation")
    edit("F", {"op": "set", "id": op["id"], "values": {"delta": [0, 0, 2]}})
    must("apply_node_graph", name="F")
    window_held = [(o["frame_start"], o["frame_end"], o["delta"][2]) for o in held(uuid, "Cloth0")[1][0]]
    record("F_graph_from_scene_keeps_windows", window_held == [(30, 60, 2.0)],
           {"node": op["values"], "held": window_held})
    def schedule():
        return [(k["frame"], round(k["value"], 4)) for row in must("list_dynamic_params")["dynamic_params"]
                for k in row["keyframes"]]

    must("set_scene_parameters", frame_start=1)

    def air(name, keys):
        nodes, links = keyed(node("d", "dynamic_parameter", {"param_type": "AIR_DENSITY"}), "value", keys)
        graph(name, nodes, links)

    air("H", "1: 0.001, 20: 0.002")
    seen = []
    must("apply_node_graph", name="H")
    seen.append(schedule())
    edit("H", {"op": "set", "id": "d_keys", "values": {"keys": "1: 0.001, 30: 0.005"}})
    seen.append(tool("apply_node_graph", name="H").get("message", ""))
    seen.append(schedule())
    must("add_dynamic_param_keyframe", param_type="AIR_DENSITY", frame=40, value=0.009)
    must("apply_node_graph", name="H")
    seen.append(schedule())
    edit("H", {"op": "remove", "id": "d"})
    must("apply_node_graph", name="H")
    seen.append(schedule())
    record("H_a_dynamic_parameter_reapplies",
           seen[0] == [(1, 0.001), (20, 0.002)] and seen[2] == seen[3] == [(1, 0.001), (30, 0.005)]
           and seen[4] == [], {"seen": seen})

    must("set_force_field_settings", new_script=True, visualize=True, preview_resolution=[3, 4, 5])
    must("set_force_field_settings", visualize=False)
    must("node_graph_from_scene", name="I")
    fields = next(n for n in must("get_node_graph", name="I")["graph"]["nodes"] if n["type"] == "force_field")
    must("detach_node_graph")
    held_state = bpy.context.scene.zozo_contact_solver.state
    held_state.force_field_preview_resolution = (8, 8, 8)
    held_state.force_field_script = None
    applied = tool("apply_node_graph", name="I")
    record("I_graph_from_scene_hides_the_preview_size",
           "preview_resolution" not in fields["values"] and applied.get("status") == "success"
           and held_state.force_field_script is not None,
           {"values": fields["values"], "applied": applied.get("message")})

    must("detach_node_graph")
    data = bpy.data.curves.new("Rope", "CURVE")
    data.dimensions = "3D"
    spline = data.splines.new("POLY")
    spline.points.add(5)
    for i, point in enumerate(spline.points):
        point.co = (i * 0.2, 0.0, 1.0, 1.0)
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Rope", data))
    graph("J", [node("o", "objects", names="Rope"), node("g", "group", {"object_type": "ROD"}, name="Ropes")],
          [("o.objects", "g.objects"), ("g.group", "Setup.groups")])
    must("apply_node_graph", name="J")

    def pinned(props, extra=(), links=(), /, **values):
        edit("J", {"op": "add", "node": node("p", "pin", props, **values)},
             *({"op": "add", "node": n} for n in extra), link("p.pin", "g.pins"), *(link(*k) for k in links))
        reply = must("check_node_graph", name="J")
        edit("J", {"op": "remove", "id": "p"}, *({"op": "remove", "id": n["id"]} for n in extra))
        return [e["message"] for e in reply["errors"]]

    selected = pinned({"source": "SELECTION"}, [node("e", "expression", {"expression": "u < 0.01"})],
                      [("e.value", "p.selection")])
    unknown = pinned({"source": "VERTEX_GROUP"}, vertex_group="End")
    must("add_pin_vertex_group", group_uuid=groups()["Ropes"]["uuid"],
         vertex_group_identifier="Rope::End", indices=[0])
    made = pinned({"source": "VERTEX_GROUP"}, vertex_group="End")
    record("J_a_curve_pin_says_how_to_make_one",
           all(said and all("add_pin_vertex_group" in m for m in said) for said in (selected, unknown))
           and made == [], {"selection": selected, "unknown": unknown, "made": made})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
