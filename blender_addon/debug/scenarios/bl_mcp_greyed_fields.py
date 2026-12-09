# File: scenarios/bl_mcp_greyed_fields.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A field the panel greys out, or replaces by the scene's own value, is
# refused over MCP; the switch that offers it may go in the same call.
#
# Background: set_pin_settings, set_object_locks, set_pdrd_hinge and
# set_scene_parameters wrote these fields and answered success while nothing
# read the value, and set_scene_parameters renamed a project while the panel's
# Project Name field was locked by work in flight.
#
#   A. pin_fields: pin_duration, pull_strength and fix_weight_threshold are
#      refused with their switch the other way, nothing is written, and each
#      is taken together with its switch.
#   B. lock_axes: an axis or prohibit_axis on an all-axes lock is refused,
#      and taken together with the all-axes switch turned off.
#   C. hinge_axle: pca_axis on a released body is refused.
#   D. scene_sources: frame_start, frame_rate, gravity and world_scaling are
#      refused while the scene supplies them.
#   E. auto_save_fields: the interval and retention are refused while Auto
#      Save is off, 0 included, at a value they do not hold; the value they
#      do hold is taken.
#   F. inactive_momentum: refused with no SHELL group, taken with one.
#   G. project_name: a new name is refused while a fetch is in flight; the
#      name the field already holds, and a new one once idle, are taken.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [2100]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


def ok(reply):
    return reply.get("status") == "success"


def refused(reply, word):
    return reply.get("status") == "error" and word in reply.get("message", "")


try:
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    groups = imp(".models.groups")
    facade = imp(".core.facade")
    stm = imp(".core.state")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=2)
    bpy.context.object.name = "Sheet"
    bpy.ops.mesh.primitive_cube_add(size=2, location=(4, 0, 0))
    bpy.context.object.name = "Block"
    bpy.ops.mesh.primitive_cube_add(size=2, location=(8, 0, 0))
    bpy.context.object.name = "Solid"

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    scene = bpy.context.scene
    state = groups.get_addon_data(scene).state

    def make(kind, obj):
        uuid = call("create_group")["group_uuid"]
        call("set_group_type", {"group_uuid": uuid, "type": kind})
        call("add_objects_to_group", {"group_uuid": uuid, "object_names": [obj]})
        return uuid

    def rna(uuid):
        return groups.get_active_group_by_uuid(scene, uuid)

    solid = make("SOLID", "Solid")
    pdrd = make("PDRD", "Block")

    # F runs before any SHELL group exists.
    held = state.inactive_momentum_frames
    f_none = call("set_scene_parameters",
                  {"inactive_momentum_frames": 5, "frame_count": 77})
    f_kept = (state.inactive_momentum_frames, state.frame_count)
    shell = make("SHELL", "Sheet")
    f_shell = call("set_scene_parameters", {"inactive_momentum_frames": 5})
    mcp_check(result, "F_inactive_momentum",
              refused(f_none, "inactive_momentum_frames")
              and f_kept[0] == held and f_kept[1] != 77
              and ok(f_shell) and state.inactive_momentum_frames == 5,
              {"none": f_none.get("message"), "kept": f_kept,
               "shell": f_shell.get("message")})

    # ----- A --------------------------------------------------------
    call("create_vertex_group",
         {"object_name": "Solid", "name": "Face", "indices": [0, 1, 2, 3]})
    call("add_pin_vertex_group",
         {"group_uuid": solid, "vertex_group_identifier": "Solid::Face"})
    item = rna(solid).pin_vertex_groups[0]

    def pin(**args):
        return call("set_pin_settings", dict(
            args, group_uuid=solid, vertex_group_identifier="Solid::Face"))

    before = (item.pin_duration, item.pull_strength, item.fix_weight_threshold)
    a_dur = pin(pin_duration=9, allow_intersection=True)
    a_pull = pin(pull_strength=3.0)
    a_off = (item.allow_intersection, item.pin_duration, item.pull_strength)
    a_fix = pin(use_pull=True, fix_weight_threshold=0.25)
    a_kept = (item.use_pull, item.fix_weight_threshold)
    a_take_pull = pin(use_pull=True, pull_strength=3.0,
                      use_pin_duration=True, pin_duration=9)
    a_pulled = pin(fix_weight_threshold=0.25)
    a_take_fix = pin(use_pull=False, fix_weight_threshold=0.25)
    a_after = pin(pull_strength=4.0)
    mcp_check(result, "A_pin_fields",
              refused(a_dur, "pin_duration") and refused(a_pull, "pull_strength")
              and a_off == (False, before[0], before[1])
              and refused(a_fix, "fix_weight_threshold")
              and a_kept[0] is False and abs(a_kept[1] - before[2]) < 1e-6
              and ok(a_take_pull) and item.pin_duration == 9
              and abs(item.pull_strength - 3.0) < 1e-6
              and refused(a_pulled, "fix_weight_threshold")
              and ok(a_take_fix) and abs(item.fix_weight_threshold - 0.25) < 1e-6
              and refused(a_after, "pull_strength"),
              {"duration": a_dur.get("message"), "pull": a_pull.get("message"),
               "off": a_off, "fix": a_fix.get("message"),
               "taken": a_take_pull.get("message"),
               "taken_fix": a_take_fix.get("message")})

    # ----- B --------------------------------------------------------
    assigned = rna(solid).assigned_objects[0]

    def lock(**args):
        return call("set_object_locks", dict(
            args, group_uuid=solid, object_name="Solid"))

    lock(lock_translation_enable=True, lock_translation_all=True,
         lock_rotation_enable=True, lock_rotation_all=True)
    axes = (list(assigned.lock_translation_axis),
            list(assigned.lock_rotation_axis))
    b_t = lock(lock_translation_axis=[0, 1, 0])
    b_r = lock(lock_rotation_axis=[0, 1, 0])
    b_p = lock(lock_rotation_prohibit_axis=True)
    b_kept = (list(assigned.lock_translation_axis),
              list(assigned.lock_rotation_axis),
              assigned.lock_rotation_prohibit_axis)
    b_take = lock(lock_translation_all=False, lock_translation_axis=[0, 1, 0],
                  lock_rotation_all=False, lock_rotation_axis=[0, 1, 0],
                  lock_rotation_prohibit_axis=True)
    mcp_check(result, "B_lock_axes",
              refused(b_t, "lock_translation_axis")
              and refused(b_r, "lock_rotation_axis")
              and refused(b_p, "lock_rotation_prohibit_axis")
              and b_kept == (axes[0], axes[1], False)
              and ok(b_take) and list(assigned.lock_translation_axis) == [0, 1, 0]
              and assigned.lock_rotation_prohibit_axis,
              {"translation": b_t.get("message"), "rotation": b_r.get("message"),
               "prohibit": b_p.get("message"), "taken": b_take.get("message")})

    # ----- C --------------------------------------------------------
    body = rna(pdrd).assigned_objects[0]

    def hinge(**args):
        return call("set_pdrd_hinge", dict(
            args, group_uuid=pdrd, object_name="Block"))

    c_off = hinge(enable=False, pca_axis=0)
    c_kept = (body.pdrd_hinge_enable, body.pdrd_hinge_axis)
    c_on = hinge(pca_axis=0)
    mcp_check(result, "C_hinge_axle",
              refused(c_off, "pca_axis") and c_kept == (False, "2")
              and ok(c_on) and body.pdrd_hinge_axis == "0",
              {"off": c_off.get("message"), "kept": c_kept,
               "on": c_on.get("message")})

    # ----- D --------------------------------------------------------
    rows = (
        ("use_scene_frame_start", "frame_start", "frame_start", 7),
        ("use_scene_fps", "frame_rate", "frame_rate", 48),
        ("use_scene_gravity", "gravity", "gravity_3d", [0.0, 0.0, -2.0]),
        ("use_scene_unit_scale", "world_scaling", "world_scaling", 0.5),
    )

    def value_of(prop):
        value = getattr(state, prop)
        return list(value) if hasattr(value, "__len__") else value

    details = {}
    good = True
    for switch, argument, prop, value in rows:
        held = value_of(prop)
        both = call("set_scene_parameters", {switch: True, argument: value})
        untouched = not getattr(state, switch) and value_of(prop) == held
        call("set_scene_parameters", {switch: True})
        alone = call("set_scene_parameters", {argument: value})
        kept = value_of(prop) == held
        taken = call("set_scene_parameters", {switch: False, argument: value})
        good = good and refused(both, argument) and untouched \
            and refused(alone, argument) and kept and ok(taken) \
            and value_of(prop) == value
        details[argument] = (both.get("message"), alone.get("message"),
                             taken.get("message"))
    mcp_check(result, "D_scene_sources", good, details)

    # ----- E --------------------------------------------------------
    # The retention holds a number, so that writing 0 is a change to it.
    state.keep_states = 4
    held = (state.auto_save_interval, state.keep_states)
    e_int = call("set_scene_parameters", {"auto_save_interval": 3})
    e_keep = call("set_scene_parameters", {"keep_states": 0})
    e_kept = (state.auto_save_interval, state.keep_states)
    # The value a greyed field holds is no change to it: the report of
    # get_scene_parameters lists the field, and a client writes it back.
    e_same = call("set_scene_parameters", {
        "auto_save_interval": held[0], "keep_states": held[1]})
    e_same_kept = (state.auto_save_interval, state.keep_states)
    e_take = call("set_scene_parameters", {
        "auto_save": True, "auto_save_interval": 3, "keep_states": 2})
    e_off = call("set_scene_parameters",
                 {"auto_save": False, "keep_states": 5})
    mcp_check(result, "E_auto_save_fields",
              refused(e_int, "auto_save_interval")
              and refused(e_keep, "keep_states") and e_kept == held
              and ok(e_same) and e_same_kept == held
              and ok(e_take)
              and (state.auto_save_interval, state.keep_states) == (3, 2)
              and refused(e_off, "keep_states") and state.auto_save,
              {"interval": e_int.get("message"), "keep": e_keep.get("message"),
               "same": e_same.get("message"), "held": list(held),
               "kept": list(e_kept),
               "now": [state.auto_save_interval, state.keep_states],
               "taken": e_take.get("message"), "off": e_off.get("message")})

    # ----- G --------------------------------------------------------
    engine = facade.engine

    def put(activity):
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE,
                server=stm.Server.RUNNING, solver=stm.Solver.READY,
                activity=activity)

    state.project_name = "rig-grey-a"
    saved = engine.state
    try:
        put(stm.Activity.FETCHING)
        g_busy = call("set_scene_parameters", {"project_name": "rig-grey-b"})
        g_kept = state.project_name
        put(stm.Activity.FETCHING)
        g_same = call("set_scene_parameters", {"project_name": "rig-grey-a"})
    finally:
        with engine._lock:
            engine._state = saved
    g_idle = call("set_scene_parameters", {"project_name": "rig-grey-b"})
    mcp_check(result, "G_project_name",
              refused(g_busy, "project_name") and g_kept == "rig-grey-a"
              and ok(g_same) and ok(g_idle)
              and state.project_name == "rig-grey-b",
              {"busy": g_busy.get("message"), "same": g_same.get("message"),
               "idle": g_idle.get("message")})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
