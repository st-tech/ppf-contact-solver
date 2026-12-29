# File: scenarios/bl_api_mcp_parity.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scripting API and the MCP tool that does the same job refuse the same
# calls and write the same things, and a call either refuses writes nothing.
#
# Background: the API methods below kept their own copy of what the tool
# does, and the copies had drifted. solver.create_group made the group and
# only then refused an unknown type, leaving the group behind, and with every
# slot taken renamed the group made last; Pin.move_by/spin/scale/torque added
# an operation to a keyframed pin and mixed a torque with the other kinds,
# which add_pin_operation refuses; Group.create_pin took a pin the group
# already held without a word; set_force_field_targets narrowed the script
# with none chosen; solver.param wrote a setting the timeline keys; and the
# dynamic parameter and invisible collider keyframe builders added the
# keyframe first and then refused its value, leaving a keyframe of defaults.
#
#   A. create_group_refuses_before_creating: type BOGUS raises ValueError and
#      no group exists; a full table raises and renames nobody.
#   B. pin_ops_follow_add_pin_operation: torque then move_by, a spin center
#      vertex past the mesh, and any operation on a keyframed pin are
#      refused with the operation list unchanged; a plain move_by lands at
#      index 0, and a frame below 1 is stored as 1 (Blender's clamp).
#   C. create_pin_refuses_a_held_pin: the second create_pin of one pin raises
#      and the list keeps one entry.
#   D. force_field_targets_follow_the_box: the script with none chosen is
#      refused, narrowing it with one chosen lands, null is always accepted.
#   E. keyed_scene_setting_refused: a keyed step_size is refused, value and
#      keys untouched; an unkeyed setting lands; after solver.clear() the
#      write lands.
#   F. dyn_keyframe_refused_before_adding: a gravity of two numbers, a
#      missing value and a strength on a scalar leave the keyframe count as
#      it was; a good one lands; a hold stores the scene's value.
#   G. collider_keyframe_refused_before_adding: a position of two numbers
#      leaves the keyframe count as it was; a good one lands.
#   I. add_refuses_an_unknown_name: Group.add of a name that matches no
#      object raises RuntimeError and adds nothing (the page said it skipped
#      the name and raised nothing); a real one lands.
#   H. second_check_refused_while_one_runs: check_force_field_script while a
#      check runs raises, as the tool does, instead of returning the first
#      text's answer.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def attempt(fn):
    try:
        fn()
    except Exception as exc:
        return type(exc).__name__ + ": " + str(exc)[:240]
    return None


groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
scene = bpy.context.scene
state = groups.get_addon_data(scene).state


def active_groups():
    return [g for g in groups.iterate_object_groups(scene) if g.active]


def make_mesh(name):
    data = bpy.data.meshes.new(name)
    data.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)], [], [(0, 1, 2), (1, 3, 2)])
    obj = bpy.data.objects.new(name, data)
    scene.collection.objects.link(obj)
    vg = obj.vertex_groups.new(name="v")
    vg.add([0, 1], 1.0, "REPLACE")
    return obj


def pin_item(group_uuid):
    return groups.get_group_by_uuid(scene, group_uuid).pin_vertex_groups[0]


def op_types(group_uuid):
    return [o.op_type for o in pin_item(group_uuid).operations]


def check(name, fn):
    try:
        ok, details = fn()
        record(name, ok, details)
    except Exception:
        record(name, False, {"error": traceback.format_exc()[-700:]})


def a():
    api.clear()
    before = len(active_groups())
    exc = attempt(lambda: api.create_group("X", "BOGUS"))
    after_bad = len(active_groups())
    made = api.create_group("Cloth", "SHELL")
    ok = (exc is not None and exc.startswith("ValueError") and after_bad == before
          and made.name == "Cloth" and made.type == "SHELL")
    n_max = groups.N_MAX_GROUPS
    last = None
    while len(active_groups()) < n_max:
        last = api.create_group("fill", "SOLID")
    names = [g.name for g in active_groups()]
    full_exc = attempt(lambda: api.create_group("Renamed", "ROD"))
    names_after = [g.name for g in active_groups()]
    types_after = sorted(g.object_type for g in active_groups())
    ok = ok and full_exc is not None and full_exc.startswith("ValueError") \
        and names == names_after and "ROD" not in types_after
    api.clear()
    return ok, {"bad_type": exc, "groups_after_bad": [before, after_bad],
                "full": full_exc, "renamed": names != names_after}


def b():
    api.clear()
    make_mesh("B")
    grp = api.create_group("G", "SHELL")
    grp.add("B")
    pin = grp.create_pin("B", "v")
    out = {}
    pin.move_by((0, 0, 1), frame_start=0, frame_end=30)
    item = pin_item(grp.uuid)
    out["accepted"] = [op_types(grp.uuid), item.operations[0].frame_start]
    ok = op_types(grp.uuid) == ["MOVE_BY"] and item.operations[0].frame_start == 1
    out["torque_after_move"] = attempt(lambda: pin.torque(1.0))
    ok = ok and out["torque_after_move"] is not None and op_types(grp.uuid) == ["MOVE_BY"]
    out["spin_vertex"] = attempt(lambda: pin.spin(center_vertex=99))
    ok = ok and out["spin_vertex"] is not None and op_types(grp.uuid) == ["MOVE_BY"]
    out["spin_vertex_ok"] = attempt(lambda: pin.spin(center_vertex=2))
    ok = ok and out["spin_vertex_ok"] is None and op_types(grp.uuid) == ["SPIN", "MOVE_BY"]
    out["scale_clamped"] = attempt(lambda: pin.scale(factor=0.0001))
    ok = ok and out["scale_clamped"] is None and abs(item.operations[0].scale_factor - 0.01) < 1e-6
    # A torque pin takes nothing else.
    make_mesh("B2")
    grp2 = api.create_group("G2", "SHELL")
    grp2.add("B2")
    pin2 = grp2.create_pin("B2", "v")
    pin2.torque(1.0)
    out["move_after_torque"] = attempt(lambda: pin2.move_by((0, 0, 1)))
    ok = ok and out["move_after_torque"] is not None and op_types(grp2.uuid) == ["TORQUE"]
    # A keyframed pin takes no operation.
    make_mesh("B3")
    grp3 = api.create_group("G3", "SHELL")
    grp3.add("B3")
    pin3 = grp3.create_pin("B3", "v")
    frames = [[[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]],
              [[0, 0, 1], [1, 0, 1], [0, 1, 0], [1, 1, 0]]]
    pin3.set_animation(frames)
    before = op_types(grp3.uuid)
    out["move_on_keyframed"] = attempt(lambda: pin3.move_by((0, 0, 1)))
    ok = ok and out["move_on_keyframed"] is not None and op_types(grp3.uuid) == before \
        and "EMBEDDED_MOVE" in before
    return ok, out


def c():
    api.clear()
    make_mesh("C")
    grp = api.create_group("G", "SHELL")
    grp.add("C")
    grp.create_pin("C", "v")
    exc = attempt(lambda: grp.create_pin("C", "v"))
    n = len(groups.get_group_by_uuid(scene, grp.uuid).pin_vertex_groups)
    return exc is not None and exc.startswith("ValueError") and n == 1, {"exc": exc, "pins": n}


def d():
    api.clear()
    grp = api.create_group("G", "SHELL")
    state.force_field_script = None
    refused = attempt(lambda: api.set_force_field_targets("SCRIPT", [grp]))
    text = bpy.data.texts.new("ff.py")
    text.from_string("def eval(x, y, z, t):\n    return (0.0, 0.0, 1.0)\n")
    state.force_field_script = text
    accepted = attempt(lambda: api.set_force_field_targets("SCRIPT", [grp]))
    narrowed = api.get_force_field_targets("SCRIPT")
    state.force_field_script = None
    all_again = attempt(lambda: api.set_force_field_targets("SCRIPT", None))
    ok = (refused is not None and refused.startswith("ValueError") and accepted is None
          and narrowed == [grp.uuid] and all_again is None
          and api.get_force_field_targets("SCRIPT") is None)
    return ok, {"refused": refused, "accepted": accepted, "narrowed": narrowed,
                "all_again": all_again}


def e():
    api.clear()
    scene.frame_set(1)
    state.step_size = 0.01
    state.keyframe_insert(data_path="step_size", frame=1)
    state.step_size = 0.02
    state.keyframe_insert(data_path="step_size", frame=5)
    scene.frame_set(1)
    held = state.step_size
    exc = attempt(lambda: setattr(api.param, "step_size", 0.003))
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    keys = [len(fc.keyframe_points) for fc in utils.get_id_fcurves(scene)
            if fc.data_path.endswith("step_size")]
    unkeyed = attempt(lambda: setattr(api.param, "min_newton_steps", 3))
    ok = (exc is not None and exc.startswith("ValueError") and "Keyframed" in exc
          and abs(state.step_size - held) < 1e-9 and keys == [2] and unkeyed is None
          and state.min_newton_steps == 3)
    api.clear()
    after_clear = attempt(lambda: setattr(api.param, "step_size", 0.003))
    ok = ok and after_clear is None and abs(state.step_size - 0.003) < 1e-9
    return ok, {"keyed": exc, "unkeyed": unkeyed, "after_clear": after_clear, "keys": keys,
                 "values": [state.step_size, state.min_newton_steps, held]}


def f():
    api.clear()
    schedule = __import__(pkg + ".core.scene_schedule", fromlist=["keyframes"])
    builder = api.param.dyn("gravity")

    def rows():
        return schedule.keyframes(scene, scene.zozo_contact_solver.state, "GRAVITY")

    out = {}
    out["two_numbers"] = attempt(lambda: builder.time(5).change((1, 2)))
    out["missing"] = attempt(lambda: builder.time(6).change(None))
    out["count_after_bad"] = len(rows())
    out["scalar_strength"] = attempt(lambda: api.param.dyn("air_density").time(5).change(1.0, strength=2.0))
    ok = (out["two_numbers"] is not None and out["missing"] is not None
          and out["count_after_bad"] == 0 and out["scalar_strength"] is not None)
    good = attempt(lambda: builder.time(7).change((0, 0, 3)))
    ok = ok and good is None and [k["frame"] for k in rows()] == [1, 7]
    ok = ok and abs(rows()[-1]["gravity"][2] - 3.0) < 1e-6
    out["hold"] = attempt(lambda: builder.time(9).hold())
    held = [k for k in rows() if k["frame"] == 9]
    ok = ok and out["hold"] is None and len(held) == 1 and held[0]["use_hold"] \
        and abs(held[0]["gravity"][2] - 3.0) < 1e-6
    return ok, out


def g():
    api.clear()
    wall = api.add_wall((0, 0, 0), (0, 0, 1))
    col = state.invisible_colliders[0]
    base = len(col.keyframes)
    bad = attempt(lambda: wall.time(5).move_to((1, 2)))
    n_bad = len(col.keyframes)
    ball = api.add_sphere((0, 0, 0), 1.0)
    sph = state.invisible_colliders[1]
    sbase = len(sph.keyframes)
    bad_r = attempt(lambda: ball.time(5).radius("wide"))
    n_bad_r = len(sph.keyframes)
    good = attempt(lambda: wall.time(8).move_to((1, 2, 3)))
    ok = (bad is not None and n_bad == base and bad_r is not None and n_bad_r == sbase
          and good is None and len(col.keyframes) == base + 1)
    return ok, {"bad_position": bad, "bad_radius": bad_r, "kf": [base, n_bad, n_bad_r]}


def h():
    api.clear()
    ff = __import__(pkg + ".core.force_field", fromlist=["check_state"])
    ops = __import__(pkg + ".ui.dynamics.force_field_ops", fromlist=["check_unavailable_reason"])
    real = ops.check_unavailable_reason
    ops.check_unavailable_reason = lambda context: ""
    ff._check_state["running"] = True
    try:
        exc = attempt(lambda: api.check_force_field_script(timeout=0.2))
    finally:
        ff._check_state["running"] = False
        ops.check_unavailable_reason = real
    return exc is not None and "already running" in exc, {"exc": exc}


def i():
    api.clear()
    make_mesh("PA")
    grp = api.create_group("G", "SHELL")
    refused = attempt(lambda: grp.add("Nope"))
    members = len(groups.get_group_by_uuid(scene, grp.uuid).assigned_objects)
    accepted = attempt(lambda: grp.add("PA"))
    members_after = len(groups.get_group_by_uuid(scene, grp.uuid).assigned_objects)
    ok = (refused is not None and refused.startswith("RuntimeError") and members == 0
          and accepted is None and members_after == 1)
    return ok, {"unknown_name": refused, "accepted": accepted, "members": [members, members_after]}


check("A_create_group_refuses_before_creating", a)
check("B_pin_ops_follow_add_pin_operation", b)
check("C_create_pin_refuses_a_held_pin", c)
check("D_force_field_targets_follow_the_box", d)
check("E_keyed_scene_setting_refused", e)
check("F_dyn_keyframe_refused_before_adding", f)
check("G_collider_keyframe_refused_before_adding", g)
check("H_second_check_refused_while_one_runs", h)
check("I_add_refuses_an_unknown_name", i)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
