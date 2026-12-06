# File: scenarios/bl_profile_row_follows_disk.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The profile row in the Dynamics panels shows the profile dropdown exactly
# when the profile file is on disk, after every Save and every deletion.
#
# Background: the row's presence test was remembered per path and never
# cleared, so a row first drawn for a path with no file kept showing "Open
# Profile" after Save created the file, and a deleted file kept its dropdown.
#
#   A. row_follows_save_and_delete: draw-time test before Save, after Save
#      creates the file, after deleting it, after saving again, after deleting
#      again, against ``os.path.isfile`` at each step.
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
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    panels_mod = __import__(pkg + ".ui.dynamics.panels",
                            fromlist=["_profile_path_exists"])
    state = groups_mod.get_addon_data(bpy.context.scene).state
    path = os.path.join(tempfile.mkdtemp(), "scene_profile.toml")
    state.scene_profile_path = path

    steps = []

    def step(name):
        steps.append((name, os.path.isfile(path),
                      bool(panels_mod._profile_path_exists(state.scene_profile_path))))

    step("before_save")
    for i in range(2):
        bpy.ops.scene.save_scene_profile(filepath=path, entry_name="Mine")
        step("saved_" + str(i))
        os.unlink(path)
        step("deleted_" + str(i))
    result["checks"]["A_row_follows_save_and_delete"] = {
        "ok": all(on_disk == shown for _, on_disk, shown in steps)
        and [on_disk for _, on_disk, _ in steps] == [False, True, False, True, False],
        "details": {"steps": steps},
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
