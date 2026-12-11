# File: scenarios/bl_mcp_profiles_across_files.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Profiles and the statistics CSV across a scene switch, a file load, Save As
# and Revert. Each answer is read back from the property the panel reads.
#
#   A. profile_follows_the_active_scene: a SCENE profile bound in one scene is
#      not offered by another scene, and is again once that scene is active.
#   B. save_as_moves_a_relative_profile_path: a '//' profile path means the
#      file beside the .blend that is open, so after Save As into another
#      folder list_profiles refuses with that folder's path, as the panel's
#      dropdown shows no entry.
#   C. revert_restores_the_saved_selection: after the selection is changed and
#      the file reverted, list_profiles reports the entry the file saved.
#   D. csv_after_a_file_load: export_statistics_csv after a load that left no
#      statistics for the object refuses, and writes no file.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_profile_follows_the_active_scene",
    "B_save_as_moves_a_relative_profile_path",
    "C_revert_restores_the_saved_selection",
    "D_csv_after_a_file_load",
)

_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    work = tempfile.mkdtemp(prefix="ppf_profiles_")
    first = os.path.join(work, "one")
    second = os.path.join(work, "two")
    os.makedirs(first)
    os.makedirs(second)
    blend = os.path.join(first, "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend)

    scene_a = bpy.context.scene
    tool("save_profile", {"kind": "SCENE", "name": "alpha",
                          "path": os.path.join(first, "p.toml")})
    tool("save_profile", {"kind": "SCENE", "name": "beta"})
    scene_b = bpy.data.scenes.new("Other")
    window = bpy.context.window_manager.windows[0]
    window.scene = scene_b
    other = tool("list_profiles", {"kind": "SCENE"})
    window.scene = scene_a
    back = tool("list_profiles", {"kind": "SCENE"})
    check("A_profile_follows_the_active_scene",
          other.get("status") == "error" and back.get("status") == "success"
          and sorted(e["name"] for e in back["profiles"]) == ["alpha", "beta"],
          {"other": other, "back": back})

    # B: a '//' path, then Save As into the other folder.
    tool("save_profile", {"kind": "SCENE", "name": "gamma", "path": "//rel.toml"})
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    state = groups.get_addon_data(scene_a).state
    selected_before = state.scene_profile_selection
    moved = os.path.join(second, "scene.blend")
    bpy.ops.wm.save_as_mainfile(filepath=moved)
    listed = tool("list_profiles", {"kind": "SCENE"})
    expected = os.path.join(second, "rel.toml")
    check("B_save_as_moves_a_relative_profile_path",
          listed.get("status") == "error" and expected in listed.get("message", ""),
          {"listed": listed, "selected_before": selected_before})

    # C: revert.
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    tool("save_profile", {"kind": "SCENE", "name": "delta", "path": "//rel.toml"})
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    tool("load_profile", {"kind": "SCENE", "name": "gamma"})
    bpy.ops.wm.revert_mainfile()
    state = groups.get_addon_data(bpy.context.scene).state
    listing = tool("list_profiles", {"kind": "SCENE"})
    check("C_revert_restores_the_saved_selection",
          listing.get("status") == "success"
          and listing.get("selected_entry") == "delta" == state.scene_profile_selection,
          {"listing": listing, "selection": state.scene_profile_selection})

    # D: the csv after a load.
    target = os.path.join(work, "out.csv")
    bpy.ops.wm.read_homefile(use_empty=True)
    refused = tool("export_statistics_csv", {
        "object_name": "Nothing", "value": "SPEED", "filepath": target})
    check("D_csv_after_a_file_load",
          refused.get("status") == "error" and not os.path.exists(target),
          {"refused": refused})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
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
