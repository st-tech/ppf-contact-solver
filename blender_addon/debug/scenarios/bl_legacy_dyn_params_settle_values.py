# File: scenarios/bl_legacy_dyn_params_settle_values.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Converting the old scene-parameter keyframe list to F-curves leaves
# every converted slider at the value its curve holds at the current frame.
#
# Found by the sequence fuzzer (bl_mcp_sequence_fuzz): the conversion wrote
# each slider with the last key's value while building the keys, and Blender
# evaluates an animated property only when the frame changes. A wind keyed
# 0 (frame 1) to 1 (frame 6) read strength 1 and direction Y 1 on frame 1,
# beside curves that said 0, until a Transfer's encode stepped the timeline and
# moved them.
#
#   A. converted_wind_reads_its_curve: after the conversion, wind_strength
#      and wind_direction equal their curves at the current frame.
#   B. stale_curve_does_not_stop_it: an F-curve under the state's path for a
#      setting the add-on no longer has (a file from an older version) does
#      not stop the conversion halfway, and the entry is still converted.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    work = tempfile.mkdtemp()

    bpy.ops.wm.read_homefile(use_empty=True)
    state = groups.get_addon_data(bpy.context.scene).state
    state.use_scene_frame_start = False
    state.frame_start = 1
    entry = state.dyn_params.add()
    entry.param_type = "WIND"
    entry.keyframes.add().frame = 1
    later = entry.keyframes.add()
    later.frame = 6
    later.wind_direction_value = (0.0, 1.0, 0.0)
    later.wind_strength_value = 1.0
    # What an undo or a pasted scene arrives with: no file load, so nothing
    # re-evaluates the animation after the conversion.
    mig = __import__(pkg + ".core.compat.scene_dyn_params", fromlist=["x"])
    scene = bpy.context.scene
    stale_error = ""
    try:
        state.keyframe_insert(data_path="gravity_3d", frame=1)  # makes the scene's action
        stale = [c for c in utils.get_id_fcurves(scene)
                 if c.data_path == "zozo_contact_solver.state.gravity_3d"]
        for c in stale:
            c.data_path = "zozo_contact_solver.state.setting_from_an_older_version"
        stale_error = "" if stale else "no curve to make stale"
        mig.convert_legacy_dyn_params(scene)
    except Exception as exc:
        stale_error = type(exc).__name__ + ": " + str(exc)
    result["checks"]["B_stale_curve_does_not_stop_it"] = {
        "ok": not stale_error and len(groups.get_addon_data(scene).state.dyn_params) == 0,
        "details": {"error": stale_error},
    }
    state = groups.get_addon_data(scene).state
    frame = scene.frame_current
    seen = []
    off = []
    for c in utils.get_id_fcurves(scene):
        prop = c.data_path.rsplit(".", 1)[-1]
        if prop not in ("wind_strength", "wind_direction"):
            continue
        value = getattr(state, prop)
        value = value[c.array_index] if prop == "wind_direction" else value
        seen.append((prop, c.array_index, round(value, 4), round(c.evaluate(frame), 4)))
        if abs(value - c.evaluate(frame)) > 1e-4:
            off.append(seen[-1])
    result["checks"]["A_converted_wind_reads_its_curve"] = {
        "ok": bool(seen) and not off,
        "details": {"curves": seen, "off": off, "frame": frame},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
