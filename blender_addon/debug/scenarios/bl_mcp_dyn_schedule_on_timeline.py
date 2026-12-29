# File: scenarios/bl_mcp_dyn_schedule_on_timeline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The dynamic parameter tools, the scripting API's solver.param.dyn and their
# operators write the keyframes of the Scene Configuration sliders, which the
# panel shows and the encoder reads, and no list of their own.
#
#   A. add_keys_the_slider: add_dynamic_param WIND keys direction and strength
#      at the starting frame, as list_scene_keyframes reads them.
#   B. keyframe_is_sent: a keyframe the tool adds is in the parameters Transfer
#      encodes, ramping linearly from the one before.
#   C. a_slider_key_is_listed: a key inserted on the slider, as the panel's I
#      does, is one list_dynamic_params reads.
#   D. hold_keeps_the_value: a use_hold keyframe keeps the value up to its
#      frame, keys added before it and removed again included.
#   E. remove_leaves_no_curve: removing the parameter deletes its curves and
#      keeps the starting frame's value.
#   F. python_builder_keys_the_slider: solver.param.dyn writes the curves, and
#      a refused keyframe leaves the setting unkeyed.
#   G. operator_keys_the_slider: bpy.ops.scene.add_dyn_param does the same.
#   H. profile_round_trip: a scene profile carries the curves and puts the
#      same schedule back.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)
PLATFORMS = ("linux", "win32")


_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(m):
    return __import__(pkg + m, fromlist=["x"])


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.configure_state(project_name="dyn_timeline", frame_count=30)
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")
    scene = bpy.context.scene
    state = dh.groups.get_addon_data(scene).state
    scene.frame_set(1)
    utils = imp(".core.utils")
    profile = imp(".core.profile")
    api = imp(".ops.api").solver
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    rid = [0]

    def call(name, **args):
        rid[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, args, request_id=rid[0])
        return payload

    def keys(prop):
        found = {}
        for c in utils.get_id_fcurves(scene):
            if c.data_path.endswith("state." + prop):
                for p in c.keyframe_points:
                    found[int(round(p.co[0]))] = None
        return sorted(found)

    def sent(key):
        blob = dh.decode_addon_blob(dh.encoder_param.encode_param(bpy.context))
        return (blob.get("dyn_param") or {}).get(key)

    def at(entries, frame):
        # The solver's linear reading of the schedule at a Blender frame.
        t = (frame - 1) / float(state.frame_rate if not state.use_scene_fps
                                else scene.render.fps)
        rows = [(row[0], row[1]) for row in entries]
        if t <= rows[0][0]:
            return rows[0][1]
        for (t0, v0), (t1, v1) in zip(rows, rows[1:]):
            if t0 <= t <= t1:
                w = (t - t0) / (t1 - t0)
                return [a + (b - a) * w for a, b in zip(v0, v1)]
        return rows[-1][1]

    def length(v):
        return sum(x * x for x in v) ** 0.5

    def near(a, b):
        return abs(a - b) < 2e-4

    def check(name, fn):
        try:
            ok, details = fn()
        except Exception:
            ok, details = False, traceback.format_exc()[-1500:]
        dh.record(name, ok, details)

    state.wind_direction = (0.0, 1.0, 0.0)
    state.wind_strength = 1.0

    def a():
        reply = call("add_dynamic_param", param_type="WIND")
        listed = call("list_scene_keyframes").get("keyframes") or {}
        got = {k: [row["frame"] for row in listed.get(k, [])]
               for k in ("wind_direction", "wind_strength")}
        return (reply.get("status") == "success"
                and got == {"wind_direction": [1.0], "wind_strength": [1.0]},
                {"reply": reply, "listed": got, "list": len(state.dyn_params)})

    def b():
        reply = call("add_dynamic_param_keyframe", param_type="WIND", frame=11,
                     wind_strength=5.0)
        wind = sent("wind")
        mid = wind and length(at(wind, 6))
        end = wind and length(at(wind, 11))
        return (reply.get("status") == "success" and keys("wind_strength") == [1, 11]
                and near(mid, 3.0) and near(end, 5.0),
                {"reply": reply, "mid": mid, "end": end})

    def c():
        state.air_density = 0.002
        state.keyframe_insert("air_density", frame=4)
        rows = call("list_dynamic_params").get("dynamic_params") or []
        got = [row for row in rows if row["param_type"] == "AIR_DENSITY"]
        frames = got and [k["frame"] for k in got[0]["keyframes"]]
        state.keyframe_delete("air_density", frame=4)
        return frames == [4], {"rows": rows}

    def d():
        state.air_friction = 0.2
        replies = [call("add_dynamic_param", param_type="AIR_FRICTION"),
                   call("add_dynamic_param_keyframe", param_type="AIR_FRICTION",
                        frame=11, use_hold=True),
                   call("add_dynamic_param_keyframe", param_type="AIR_FRICTION",
                        frame=21, value=0.8)]

        def values():
            entries = sent("air-friction")
            return [round(at(entries, f)[0], 4) for f in (6, 11, 16, 21)]

        first = values()
        # A key ramped to inside the held span takes the hold with it.
        replies.append(call("add_dynamic_param_keyframe",
                            param_type="AIR_FRICTION", frame=6, value=0.4))
        inserted = values()
        replies.append(call("remove_dynamic_param_keyframe",
                            param_type="AIR_FRICTION", frame=6))
        removed = values()
        rows = [k for row in call("list_dynamic_params")["dynamic_params"]
                if row["param_type"] == "AIR_FRICTION" for k in row["keyframes"]]
        return (all(x.get("status") == "success" for x in replies)
                and first == [0.2, 0.2, 0.5, 0.8]
                and inserted == [0.4, 0.4, 0.6, 0.8]
                and removed == first
                and [(k["frame"], k["use_hold"]) for k in rows]
                == [(1, False), (11, True), (21, False)],
                {"replies": replies, "first": first, "inserted": inserted,
                 "removed": removed, "rows": rows})

    def e():
        scene.frame_set(21)
        reply = call("remove_dynamic_param", param_type="AIR_FRICTION")
        scene.frame_set(1)
        return (reply.get("status") == "success" and keys("air_friction") == []
                and near(state.air_friction, 0.2) and sent("air-friction") is None,
                {"reply": reply, "value": state.air_friction})

    def f():
        state.gravity_3d = (0.0, 0.0, -9.8)
        api.param.dyn("gravity").time(10).hold().time(11).change((0.0, 0.0, 9.8))
        gravity = sent("gravity")
        # Solver axes: Blender's Z is its Y.
        seen = [round(at(gravity, frame)[1], 3) for frame in (5, 10, 11)]
        refused = ""
        try:
            api.param.dyn("vertex_air_damp").time(10).change(-1.0)
        except ValueError as exc:
            refused = str(exc)
        left = keys("vertex_air_damp")
        api.param.dyn("gravity").clear()
        return (seen == [-9.8, -9.8, 9.8] and bool(refused) and left == []
                and keys("gravity_3d") == [],
                {"seen": seen, "refused": refused, "left": left})

    def g():
        status = sorted(bpy.ops.scene.add_dyn_param(param_type="VERTEX_AIR_DAMP"))
        got = keys("vertex_air_damp")
        bpy.ops.scene.remove_dyn_param(param_type="VERTEX_AIR_DAMP")
        return (status == ["FINISHED"] and got == [1]
                and keys("vertex_air_damp") == [], {"status": status, "keys": got})

    def h():
        # The wind of A and B, whose strength ramps from 1 to 5.
        before = sent("wind")
        scene.frame_set(11)
        saved = profile.read_scene_profile(state)
        scene.frame_set(1)
        call("remove_dynamic_param", param_type="WIND")
        state.wind_strength = 2.0
        state.keyframe_insert("wind_strength", frame=3)
        profile.apply_scene_profile(saved, state)
        after = sent("wind")
        samples = lambda entries: [round(length(at(entries, f)), 3)
                                   for f in (1, 4, 6, 11, 20)]
        return (before is not None and after is not None
                and samples(before) == samples(after) == [1.0, 2.2, 3.0, 5.0, 5.0]
                and keys("wind_strength") == [1, 11] and len(state.dyn_params) == 0,
                {"saved": saved.get("dyn_params"), "keys": keys("wind_strength"),
                 "after": after and samples(after)})

    check("A_add_keys_the_slider", a)
    check("B_keyframe_is_sent", b)
    check("C_a_slider_key_is_listed", c)
    check("D_hold_keeps_the_value", d)
    check("E_remove_leaves_no_curve", e)
    check("F_python_builder_keys_the_slider", f)
    check("G_operator_keys_the_slider", g)
    check("H_profile_round_trip", h)
    mcp_mod.stop_mcp_server()
except Exception:
    result["errors"].append(traceback.format_exc())
"""

_CHECKS = (
    "A_add_keys_the_slider",
    "B_keyframe_is_sent",
    "C_a_slider_key_is_listed",
    "D_hold_keeps_the_value",
    "E_remove_leaves_no_curve",
    "F_python_builder_keys_the_slider",
    "G_operator_keys_the_slider",
    "H_profile_round_trip",
)


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + _BODY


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
