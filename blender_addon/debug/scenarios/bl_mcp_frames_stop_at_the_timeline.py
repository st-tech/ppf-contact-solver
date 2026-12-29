# File: scenarios/bl_mcp_frames_stop_at_the_timeline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every Blender frame a tool takes stops at the last frame a timeline holds
# (core.limits.MAX_TIMELINE_FRAME, Scene.frame_end's hard max), as Starting
# Frame, Frame Count and the Save Checkpoints list already did.
#
# No solve reaches a later frame, and the panel cannot produce one: its Add
# and Insert Keyframe buttons take the current frame, which stops there. Yet a
# material or scene key, a velocity, collider or dynamic-parameter keyframe,
# a pin or static operation's window, a collision window, a collider's Active
# Until and a material-map sample were all stored at frame 2**31 - 1 over MCP,
# and their fields in the panel took it too.
#
#   A. frame_properties_stop_at_the_timeline -- every frame property a key,
#      window or sample is stored in carries that hard max, so the panel's
#      fields, a profile load and the MCP binding all stop there.
#   B. schemas_state_the_bound -- every frame argument of tools/list but a
#      removal (which names a key that exists) states that maximum.
#   C. past_the_timeline_refused_unwritten -- each writing tool refuses the
#      frame one past it, naming the argument, and the fixture snapshot
#      (add-on state, animation, datablocks, files) is unchanged.
#   D. last_frame_taken -- the same call at the last frame is taken, and the
#      key, window or sample is read back from Blender at that frame.
#   E. reads_refuse_past_the_timeline -- get_object_statistics, the series
#      window and resume_simulation_from refuse a frame past it by that
#      reason, before any lookup, as their schemas now state.
#
# Pure UI scenario: no server, no solver, no transfer. The fixture is the
# contract fuzzer's (_fuzz_lib.py), whose trimmed sweep then runs on the same
# tools.

from __future__ import annotations

from . import _fuzz_lib as fl
from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the fuzzer runs synchronously when there is no event loop.

BACKENDS = ("real",)

PLATFORMS = ("linux", "win32")

_TOOLS = [
    "set_group_material_keyframe", "set_scene_keyframe",
    "add_dynamic_param_keyframe", "add_collider_keyframe",
    "set_collider_properties", "add_material_map_sample",
    "add_pin_operation", "set_pin_operation", "add_static_op",
    "set_static_op", "add_velocity_keyframe", "set_velocity_keyframe",
    "add_collision_window", "set_collision_window",
    "set_save_checkpoint_frames", "get_object_statistics",
    "get_object_statistics_series", "resume_simulation_from",
]

_NAMED = r"""
def NAMED():
    reset_file()
    yield
    build_fixture()
    yield
    reg = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()
    limits = __import__(pkg + ".core.limits", fromlist=["MAX_TIMELINE_FRAME"])
    st = __import__(pkg + ".ui.state_types", fromlist=["x"])
    LAST = limits.MAX_TIMELINE_FRAME
    PAST = LAST + 1
    checks = result.setdefault("checks", {})

    def call(tool, args):
        try:
            return reg[tool]["func"](dict(args))
        except Exception as exc:
            return {"status": "RAISED", "message": type(exc).__name__ + ": " + str(exc)}

    # ----- A --------------------------------------------------------
    props = [
        (st.SaveCheckpointFrameItem, "frame"), (st.DynParamKeyframe, "frame"),
        (st.InvisibleColliderKeyframe, "frame"),
        (st.InvisibleColliderItem, "active_duration"),
        (st.VelocityKeyframe, "frame"), (st.CollisionWindowEntry, "frame_start"),
        (st.CollisionWindowEntry, "frame_end"), (st.StaticOpItem, "frame_start"),
        (st.StaticOpItem, "frame_end"), (st.PinOperation, "frame_start"),
        (st.PinOperation, "frame_end"), (st.MaterialMapSample, "frame"),
    ]
    held = {"%s.%s" % (c.__name__, p): c.bl_rna.properties[p].hard_max for c, p in props}
    timeline = bpy.types.Scene.bl_rna.properties["frame_end"].hard_max
    checks["A_frame_properties_stop_at_the_timeline"] = {
        "ok": timeline == LAST and all(v == LAST for v in held.values()),
        "details": {"timeline": timeline, "held": held}}

    # ----- B --------------------------------------------------------
    unstated = []
    for t in sm.get_tools_list():
        if t["name"].startswith("remove_"):
            continue
        for k, v in t["inputSchema"].get("properties", {}).items():
            if not (k in ("frame", "frame_start", "frame_end", "frames", "active_duration")):
                continue
            b = v.get("items", {}) if v.get("type") == "array" else v
            if b.get("maximum") != LAST:
                unstated.append([t["name"], k, b.get("maximum")])
    checks["B_schemas_state_the_bound"] = {"ok": not unstated, "details": unstated}

    # ----- C and D --------------------------------------------------
    def AD():
        return grp.get_addon_data(bpy.context.scene)

    def group(key):
        return grp.get_active_group_by_uuid(bpy.context.scene, CTX[key])

    def assigned(key, name):
        return next(o for o in group(key).assigned_objects if o.name == name)

    def pin_a():
        return next(p for p in group("shell").pin_vertex_groups if p.name == "[Cloth][pinA]")

    def keys_at(path, frame):
        # Every action's curves, layered or not: the keys of the add-on's
        # settings live on the scene's action.
        for act in bpy.data.actions:
            curves = []
            for layer in act.layers:
                for strip in layer.strips:
                    for cb in strip.channelbags:
                        curves.extend(cb.fcurves)
            for fc in curves:
                if fc.data_path.endswith(path) and any(
                        round(k.co[0]) == frame for k in fc.keyframe_points):
                    return True
        return False

    def wind_frames():
        schedule = __import__(pkg + ".core.scene_schedule", fromlist=["key_frames"])
        return schedule.key_frames(bpy.context.scene, "WIND")

    pin_args = {"group_uuid": CTX["shell"], "vertex_group_identifier": "Cloth::pinA"}
    static_args = {"group_uuid": CTX["static"], "object_name": "Floor"}
    solid_args = {"group_uuid": CTX["solid"], "object_name": "Solid"}
    # (label, tool, args at frame f, read back at the last frame, argument).
    # Each case is refused at the frame past the last, then taken at the
    # last; a velocity keyframe the next case would collide with is removed.
    # A window must end after it starts, so its start is taken one frame
    # before the last, where the end can still follow it.
    cases = [
        ("material_key", "set_group_material_keyframe",
         lambda f: {"group_uuid": CTX["shell"], "property_name": "bend", "frame": f, "value": 1.0},
         lambda: keys_at("bend", LAST), "frame"),
        ("scene_key", "set_scene_keyframe",
         lambda f: {"setting": "air_density", "frame": f, "value": 0.005},
         lambda: keys_at("air_density", LAST), "frame"),
        ("dyn_param_key", "add_dynamic_param_keyframe",
         lambda f: {"param_type": "WIND", "frame": f, "wind_strength": 1.0,
                    "wind_direction": [0, 1, 0]},
         lambda: LAST in wind_frames(), "frame"),
        ("collider_key", "add_collider_keyframe",
         lambda f: {"index": 0, "frame": f, "position": [0, 0, -1]},
         lambda: any(k.frame == LAST for k in AD().state.invisible_colliders[0].keyframes), "frame"),
        ("active_until", "set_collider_properties",
         lambda f: {"index": 0, "enable_active_duration": True, "active_duration": f},
         lambda: AD().state.invisible_colliders[0].active_duration == LAST, "active_duration"),
        ("map_sample", "add_material_map_sample",
         lambda f: {"group_uuid": CTX["shell"], "index": 0, "frame": f, "source_name": "pinA"},
         lambda: any(s.frame == LAST for m in group("shell").material_maps for s in m.samples), "frame"),
        ("pin_op_add_end", "add_pin_operation",
         lambda f: dict(pin_args, op_type="MOVE_BY", frame_start=LAST - 1, frame_end=f, delta=[0, 0, 0.5]),
         lambda: any(o.frame_end == LAST for o in pin_a().operations), "frame_end"),
        ("pin_op_set_start", "set_pin_operation",
         lambda f: dict(pin_args, index=0, frame_start=min(f, LAST - 1), frame_end=LAST)
         if f <= LAST else dict(pin_args, index=0, frame_start=f, frame_end=LAST),
         lambda: pin_a().operations[0].frame_start == LAST - 1, "frame_start"),
        ("static_op_add_end", "add_static_op",
         lambda f: dict(static_args, op_type="MOVE_BY", frame_start=LAST - 1, frame_end=f, delta=[0, 0, 0.1]),
         lambda: any(o.frame_end == LAST for o in assigned("static", "Floor").static_ops), "frame_end"),
        ("static_op_set_start", "set_static_op",
         lambda f: dict(static_args, index=0, frame_start=min(f, LAST - 1), frame_end=LAST)
         if f <= LAST else dict(static_args, index=0, frame_start=f, frame_end=LAST),
         lambda: assigned("static", "Floor").static_ops[0].frame_start == LAST - 1, "frame_start"),
        ("velocity_add", "add_velocity_keyframe",
         lambda f: dict(solid_args, frame=f, direction=[1, 0, 0], speed=1.0),
         lambda: any(k.frame == LAST for k in assigned("solid", "Solid").velocity_keyframes), "frame"),
        ("velocity_set", "set_velocity_keyframe",
         lambda f: dict(solid_args, index=0, frame=f),
         lambda: any(k.frame == LAST for k in assigned("solid", "Solid").velocity_keyframes), "frame"),
        ("window_add_end", "add_collision_window",
         lambda f: dict(solid_args, frame_start=LAST - 1, frame_end=f),
         lambda: any(w.frame_end == LAST for w in assigned("solid", "Solid").collision_windows), "frame_end"),
        ("window_set_end", "set_collision_window",
         lambda f: dict(solid_args, index=0, frame_start=f - 1, frame_end=f),
         lambda: assigned("solid", "Solid").collision_windows[0].frame_end == LAST, "frame_end"),
        ("checkpoint", "set_save_checkpoint_frames",
         lambda f: {"frames": [3, f]},
         lambda: [i.frame for i in AD().state.save_checkpoint_frames] == [3, LAST], "frame"),
    ]
    refused, taken = {}, {}
    for label, tool, args, read, arg in cases:
        if label == "velocity_set":
            call("remove_velocity_keyframe", dict(solid_args, frame=LAST))
        before = snapshot()
        reply = call(tool, args(PAST))
        after = snapshot()
        wrote = changes(before, after)
        message = str(reply.get("message", ""))
        refused[label] = {
            "ok": reply.get("status") == "error" and arg.split("_")[0] in message.lower()
                  and not wrote,
            "message": message[:220], "wrote": wrote[:4]}
        reply = call(tool, args(LAST))
        try:
            got = bool(read())
        except Exception as exc:
            got = "read failed: %s" % exc
        taken[label] = {"ok": reply.get("status") == "success" and got is True,
                        "reply": str(reply.get("message", ""))[:200], "read": got}
    checks["C_past_the_timeline_refused_unwritten"] = {
        "ok": all(v["ok"] for v in refused.values()), "details": refused}
    checks["D_last_frame_taken"] = {
        "ok": all(v["ok"] for v in taken.values()), "details": taken}

    # ----- E --------------------------------------------------------
    reads = {}
    for label, tool, args in (
        ("statistics", "get_object_statistics", {"object_name": "Cloth", "frame": PAST}),
        ("series_start", "get_object_statistics_series",
         {"object_name": "Cloth", "channel": "SPEED", "frame_start": PAST}),
        ("series_end", "get_object_statistics_series",
         {"object_name": "Cloth", "channel": "SPEED", "frame_end": PAST}),
        ("resume", "resume_simulation_from", {"frame": PAST}),
    ):
        reply = call(tool, args)
        reads[label] = {"status": reply.get("status"),
                        "message": str(reply.get("message", ""))[:220]}
    checks["E_reads_refuse_past_the_timeline"] = {
        "ok": all(v["status"] == "error" and ("past frame %d" % LAST) in v["message"]
                  for v in reads.values()),
        "details": reads}
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    cfg = (
        "import tempfile\n"
        'FUZZ_CFG = {"tools": %r, "out": None, "trim": True,\n'
        '            "dir": tempfile.mkdtemp(prefix="ppf_frames_")}\n'
    ) % (_TOOLS,)
    # NAMED is defined before the library so its main() runs it first.
    return cfg + _NAMED + fl.FUZZ_LIB


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_frame_properties_stop_at_the_timeline", "B_schemas_state_the_bound",
                 "C_past_the_timeline_refused_unwritten", "D_last_frame_taken",
                 "E_reads_refuse_past_the_timeline"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
