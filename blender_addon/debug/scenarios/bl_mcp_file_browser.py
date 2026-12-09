# File: scenarios/bl_mcp_file_browser.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An open File Browser is no unfinished interaction.
#
# Blender lists an operator that waits for a path (File > Import) among the
# window's modal operators until the path is given or the browser closed. It
# has changed nothing and the panel stays usable beside it.
#
#   A. an_open_file_browser_refuses_nothing: with the import dialog open, a
#      tool that edits and a no-step tool that waits both run.
#   B. a_drag_beside_it_still_does: a transform dragged while the dialog is
#      open refuses the edit and writes nothing.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server, so the
# rig does not select this scenario there.
PLATFORMS = ("linux", "win32")

# Its driver hands the main thread back to Blender's event loop (DEFERRED), so
# it is left out where Blender runs without one (PPF_BLENDER_HEADLESS=1, the
# Windows CI leg).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    groups = __import__(pkg + ".models.groups", fromlist=["_"])

    def in_viewport():
        return bpy.context.temp_override(window=window, area=area, region=region)

    def call(tool):
        envelope, raw = mcp_call(pkg, url, "tools/call",
                                 {"name": tool, "arguments": {}})
        return ((envelope or {}).get("result") or {}).get("structuredContent") or {}

    def active_groups():
        return sum(group.active for group in
                   groups.iterate_object_groups(bpy.context.scene))

    def running():
        return [op.bl_idname for w in bpy.context.window_manager.windows
                for op in w.modal_operators]

    # The File Browser opens on a later turn of Blender's loop.
    def session():
        with in_viewport():
            bpy.ops.wm.obj_import("INVOKE_DEFAULT")
        yield 1.0
        opened = running()
        browsers = sum(a.type == "FILE_BROWSER"
                       for w in bpy.context.window_manager.windows
                       for a in w.screen.areas)
        before = active_groups()
        edit = call("create_group")
        added = active_groups() - before
        no_step = call("clear_local_animation").get("message", "")
        mcp_check(result, "A_an_open_file_browser_refuses_nothing",
                  "WM_OT_obj_import" in opened and browsers == 1
                  and edit.get("status") == "success" and added == 1
                  and no_step and "in the middle of" not in no_step,
                  {"running": opened, "browsers": browsers, "edit": edit,
                   "added": added, "no_step": no_step})

        for obj in bpy.context.scene.objects:
            obj.select_set(obj.type == "MESH")
        with in_viewport():
            bpy.ops.transform.translate("INVOKE_DEFAULT")
        before = active_groups()
        dragged = call("create_group").get("message", "")
        mcp_check(result, "B_a_drag_beside_it_still_does",
                  "TRANSFORM_OT_translate" in running()
                  and "transform.translate" in dragged
                  and active_groups() == before,
                  {"running": running(), "reply": dragged})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        mcp_mod.stop_mcp_server()
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_an_open_file_browser_refuses_nothing",
                 "B_a_drag_beside_it_still_does"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
