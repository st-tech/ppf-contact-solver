# File: scenarios/bl_mcp_profile_entry_refusals.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The gate every profile load passes (core/profile_gate.py entry_refusal),
# branch by branch, each with its accepting twin: a refusal writes nothing,
# and the entry beside it that only differs in the refused part loads.
#
#   A. an_entry_with_no_key_of_the_kind_is_refused: a SCENE entry holding only
#      keys the kind does not use is refused naming the keys it has, and one
#      holding a key of the kind next to a stranger loads, the stranger left
#      out.
#   B. a_stray_value_is_no_entry: a value at the top of the file that is no
#      table is not an entry to load.
#   C. pin_operations_that_carry_a_pins_motion_are_refused: a PIN entry whose
#      operations include an Embedded Move is refused and the pin's own
#      operations stay; the same entry without it loads.
#   D. material_entry_pins_are_judged: a MATERIAL entry embedding a pin whose
#      Spin has no axis and an angular velocity is refused with the material
#      untouched; its twin with no velocity loads.
#   E. connection_entry_needs_a_known_type: a CONNECTION entry with an unknown
#      type, and one with none, are refused; a known type loads, and so does
#      a retired one (Local) that a current type took the place of.
#   G. a_padlocked_value_is_not_judged: a MATERIAL entry naming a value the
#      property would refuse is refused while that property is unlocked, and
#      loads, the locked property left as it was, once it is padlocked.
#   F. scene_entry_is_judged: a SCENE entry whose wind has no direction and a
#      strength is refused; a wind with a direction loads.
#
# Drives the add-on's MCP server; never asks the solver to step.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_an_entry_with_no_key_of_the_kind_is_refused",
    "B_a_stray_value_is_no_entry",
    "C_pin_operations_that_carry_a_pins_motion_are_refused",
    "D_material_entry_pins_are_judged",
    "E_connection_entry_needs_a_known_type",
    "F_scene_entry_is_judged",
    "G_a_padlocked_value_is_not_judged",
)

_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port
    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    root = groups.get_addon_data(bpy.context.scene)
    state = root.state
    ssh = root.ssh_state

    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_plane_add(size=1.0)
    plane = bpy.context.active_object
    plane.name = "Sheet"
    plane.vertex_groups.new(name="Edge").add([0], 1.0, "REPLACE")
    cloth = call("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": cloth, "object_names": ["Sheet"]})
    pin_args = {"group_uuid": cloth, "vertex_group_identifier": "Sheet::Edge"}
    call("add_pin_vertex_group", pin_args)
    group = root.object_group_0
    group.pin_vertex_groups_index = 0
    pin = group.pin_vertex_groups[0]
    call("add_pin_operation", dict(pin_args, op_type="MOVE_BY"))

    work = tempfile.mkdtemp(prefix="ppf_entry_gate_")

    def write(name, text):
        path = os.path.join(work, name)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        return path

    def message(reply):
        return str(reply.get("message", reply))

    def failed(reply):
        return reply.get("status") == "error"

    # A, B, F: SCENE entries.
    scene_file = write("scene.toml",
        'stray = 5\n\n'
        '[good]\nframe_count = 77\n\n'
        '[mixed]\nframe_count = 78\nnotakey = 1\n\n'
        '[nothing]\nnotakey = 1\nother = 2\n\n'
        '[badwind]\nwind_direction = [0.0, 0.0, 0.0]\nwind_strength = 4.0\n\n'
        '[goodwind]\nwind_direction = [0.0, 0.0, 1.0]\nwind_strength = 4.0\n')
    state.frame_count = 50
    nothing = call("load_profile", {"kind": "SCENE", "name": "nothing", "path": scene_file})
    kept = state.frame_count
    mixed = call("load_profile", {"kind": "SCENE", "name": "mixed", "path": scene_file})
    after_mixed = state.frame_count
    good = call("load_profile", {"kind": "SCENE", "name": "good", "path": scene_file})
    mcp_check(result, "A_an_entry_with_no_key_of_the_kind_is_refused",
              failed(nothing) and "carries none of the keys" in message(nothing)
              and "notakey" in message(nothing) and "other" in message(nothing)
              and kept == 50
              and not failed(mixed) and after_mixed == 78
              and "notakey" in str(mixed.get("ignored_keys", ""))
              and not failed(good) and state.frame_count == 77,
              {"nothing": nothing, "mixed": mixed, "frames": [kept, after_mixed, state.frame_count]})

    stray = call("load_profile", {"kind": "SCENE", "name": "stray", "path": scene_file})
    mcp_check(result, "B_a_stray_value_is_no_entry",
              failed(stray) and state.frame_count == 77,
              {"stray": stray, "frames": state.frame_count})

    before_wind = (tuple(state.wind_direction_3d)
                   if hasattr(state, "wind_direction_3d") else None,)
    badwind = call("load_profile", {"kind": "SCENE", "name": "badwind", "path": scene_file})
    goodwind = call("load_profile", {"kind": "SCENE", "name": "goodwind", "path": scene_file})
    mcp_check(result, "F_scene_entry_is_judged",
              failed(badwind) and "Nothing was written" in message(badwind)
              and not failed(goodwind),
              {"bad": badwind, "good": goodwind})

    # C: a PIN entry carrying a pin's motion.
    pin_file = write("pin.toml",
        '[[motion.operations]]\nop_type = "EMBEDDED_MOVE"\n\n'
        '[[plain.operations]]\nop_type = "MOVE_BY"\nframe_start = 2\n')
    ops_before = [(o.op_type, o.frame_start) for o in pin.operations]
    motion = call("load_profile", dict(pin_args, kind="PIN", name="motion", path=pin_file))
    ops_refused = [(o.op_type, o.frame_start) for o in pin.operations]
    plain = call("load_profile", dict(pin_args, kind="PIN", name="plain", path=pin_file))
    ops_plain = [(o.op_type, o.frame_start) for o in pin.operations]
    mcp_check(result, "C_pin_operations_that_carry_a_pins_motion_are_refused",
              failed(motion) and "Nothing was loaded" in message(motion)
              and ops_refused == ops_before
              and not failed(plain) and ops_plain == [("MOVE_BY", 2)],
              {"motion": motion, "plain": plain, "ops": [ops_before, ops_refused, ops_plain]})

    # D: a MATERIAL entry's embedded pin.
    material_file = write("material.toml",
        '[bad]\nfriction = 0.37\n[[bad.pins."Sheet::Edge".operations]]\n'
        'op_type = "SPIN"\nspin_axis = [0.0, 0.0, 0.0]\nspin_angular_velocity = 90.0\n\n'
        '[still]\nfriction = 0.38\n[[still.pins."Sheet::Edge".operations]]\n'
        'op_type = "SPIN"\nspin_axis = [0.0, 0.0, 0.0]\nspin_angular_velocity = 0.0\n')
    friction_before = round(group.friction, 4)
    bad = call("load_profile", {"kind": "MATERIAL", "name": "bad", "group_uuid": cloth,
                                "path": material_file})
    friction_refused = round(group.friction, 4)
    still = call("load_profile", {"kind": "MATERIAL", "name": "still", "group_uuid": cloth,
                                  "path": material_file})
    mcp_check(result, "D_material_entry_pins_are_judged",
              failed(bad) and "spin_axis" in message(bad)
              and friction_refused == friction_before
              and not failed(still) and round(group.friction, 4) == 0.38,
              {"bad": bad, "still": still, "friction": [friction_before, friction_refused,
                                                         round(group.friction, 4)]})

    # E: a CONNECTION entry's type.
    connection_file = write("connection.toml",
        '[telnet]\ntype = "Telnet"\nhost = "h-telnet"\n\n'
        '[untyped]\nhost = "h-untyped"\n\n'
        '[retired]\ntype = "Local"\nhost = "h-retired"\n\n'
        '[known]\ntype = "SSH"\nhost = "h-known"\n')
    telnet = call("load_profile", {"kind": "CONNECTION", "name": "telnet", "path": connection_file})
    host_after_telnet = ssh.host
    untyped = call("load_profile", {"kind": "CONNECTION", "name": "untyped", "path": connection_file})
    host_after_untyped = ssh.host
    retired = call("load_profile", {"kind": "CONNECTION", "name": "retired", "path": connection_file})
    known = call("load_profile", {"kind": "CONNECTION", "name": "known", "path": connection_file})
    mcp_check(result, "E_connection_entry_needs_a_known_type",
              failed(telnet) and "no server type" in message(telnet)
              and failed(untyped) and "no server type" in message(untyped)
              and host_after_telnet != "h-telnet" and host_after_untyped != "h-untyped"
              and not failed(retired) and "no server type" not in message(retired)
              and not failed(known) and ssh.host == "h-known",
              {"telnet": telnet, "untyped": untyped, "retired": retired, "known": known,
               "hosts": [host_after_telnet, host_after_untyped, ssh.host]})

    # G: a padlocked value is left alone, and so is not judged.
    locked_file = write("locked.toml", '[thick]\nfriction = 0.41\nbend = "thick"\n')
    group.lock_bend = False
    group.bend = 3.0
    unlocked_try = call("load_profile", {"kind": "MATERIAL", "name": "thick",
                                         "group_uuid": cloth, "path": locked_file})
    friction_unlocked = round(group.friction, 4)
    group.lock_bend = True
    locked_try = call("load_profile", {"kind": "MATERIAL", "name": "thick",
                                       "group_uuid": cloth, "path": locked_file})
    mcp_check(result, "G_a_padlocked_value_is_not_judged",
              failed(unlocked_try) and "bend" in message(unlocked_try)
              and friction_unlocked != 0.41
              and not failed(locked_try) and group.bend == 3.0
              and round(group.friction, 4) == 0.41,
              {"unlocked": unlocked_try, "locked": locked_try,
               "bend": group.bend, "friction": [friction_unlocked, group.friction]})
    group.lock_bend = False

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
