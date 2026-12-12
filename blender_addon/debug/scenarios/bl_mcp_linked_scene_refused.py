# File: scenarios/bl_mcp_linked_scene_refused.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool that edits the file refuses while the scene shown is linked from
# another .blend, and works again on a scene of the file.
#
# Background: a window can show a scene linked from a library. Blender takes
# a write into its add-on state and drops it on save, so create_group,
# set_scene_parameters and the rest answered success and changed nothing that
# survives the next open.
#
#   A. edits_refused: create_group, set_scene_parameters,
#      add_invisible_wall, transfer_data, fetch_animation and
#      bake_all_animation answer an error naming the linked scene, and the
#      scene holds no group, collider or changed frame count afterwards.
#   B. reads_and_scripts_allowed: get_active_groups answers, and
#      run_python_script runs, so a client can still move to another scene.
#   C. editable_scene_accepted: with a scene of the file shown the same three
#      edits succeed, and what they wrote reads back from Blender.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

_rid = [700]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    from importlib import import_module
    groups_mod = import_module(pkg + ".models.groups")
    work = tempfile.mkdtemp()
    lib = os.path.join(work, "lib.blend")
    window = bpy.context.window
    home = bpy.context.scene
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    made = bpy.data.scenes.new("LS")
    bpy.ops.wm.save_as_mainfile(filepath=lib, copy=True)
    bpy.data.scenes.remove(made)
    with bpy.data.libraries.load(lib, link=True) as (src, dst):
        dst.scenes = ["LS"]
    linked = bpy.data.scenes["LS"]
    window.scene = linked
    bpy.context.view_layer.update()

    def held(scene):
        data = groups_mod.get_addon_data(scene)
        return (len(list(groups_mod.iterate_active_object_groups(scene))),
                len(data.state.invisible_colliders), data.state.frame_count)

    before = held(linked)
    replies = {
        "create_group": call("create_group", {"name": "X"}),
        "set_scene_parameters": call("set_scene_parameters",
                                     {"frame_count": before[2] + 7}),
        "add_invisible_wall": call("add_invisible_wall", {
            "position": [0, 0, 0], "normal": [0, 0, 1]}),
        "transfer_data": call("transfer_data"),
        "fetch_animation": call("fetch_animation"),
        "bake_all_animation": call("bake_all_animation"),
    }
    refused = all(
        v.get("status") == "error" and "linked from" in v.get("message", "")
        and "LS" in v.get("message", "") for v in replies.values())
    mcp_check(result, "A_edits_refused",
              linked.library is not None and refused and held(linked) == before,
              {"replies": replies, "before": before, "after": held(linked)})

    read = call("get_active_groups")
    ran = call("run_python_script", {"code": "ppf_marker = 1"})
    mcp_check(result, "B_reads_and_scripts_allowed",
              read.get("status") == "success" and ran.get("status") == "success",
              {"read": read, "script": ran})

    window.scene = home
    bpy.context.view_layer.update()
    base = held(home)
    made_group = call("create_group", {"name": "X"})
    changed = call("set_scene_parameters", {"frame_count": base[2] + 7})
    wall = call("add_invisible_wall",
                {"position": [0, 0, 0], "normal": [0, 0, 1]})
    after = held(home)
    mcp_check(result, "C_editable_scene_accepted",
              all(v.get("status") == "success"
                  for v in (made_group, changed, wall))
              and after == (base[0] + 1, base[1] + 1, base[2] + 7),
              {"base": base, "after": after})

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
