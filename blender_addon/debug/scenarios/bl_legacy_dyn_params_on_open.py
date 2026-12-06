# File: scenarios/bl_legacy_dyn_params_on_open.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A .blend saved with the old scene-parameter keyframe list has the list
# converted to F-curves when it is opened.
#
# Background: the load_post handler that converts the list named a module it
# had not imported, and the failure was swallowed, so the conversion never
# ran on open: the list stayed and no F-curve appeared on the slider.
#
#   A. legacy_list_converted_on_open: a GRAVITY entry with keys at the
#      starting frame and frame 6 is saved, the file is opened, and the
#      list is empty with gravity's Z keyed at frame 6.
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
    entry.param_type = "GRAVITY"
    entry.keyframes.add().frame = 1
    later = entry.keyframes.add()
    later.frame = 6
    later.gravity_value = (0.0, 0.0, -2.0)
    path = os.path.join(work, "legacy.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path)

    bpy.ops.wm.open_mainfile(filepath=path)
    scene = bpy.context.scene
    state = groups.get_addon_data(scene).state
    left = [item.param_type for item in state.dyn_params]
    keys = sorted(
        (float(p.co[0]), round(float(p.co[1]), 4))
        for c in utils.get_id_fcurves(scene)
        if c.data_path.endswith("gravity_3d") and c.array_index == 2
        for p in c.keyframe_points
    )
    result["checks"]["A_legacy_list_converted_on_open"] = {
        "ok": left == [] and (6.0, -2.0) in keys,
        "details": {"left": left, "gravity_z_keys": keys},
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
