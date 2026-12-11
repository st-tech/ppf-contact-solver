# File: scenarios/bl_deleted_scene_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Frames queued for a scene that is then deleted do not wait for it for good.
#
# Background: the queued frames of a run or a fetch belong to the scene the
# request was made in and wait while another scene is active. A scene deleted
# meanwhile was never active again, so the frames stayed queued, the fetch
# never ended, and Clear Local Animation stayed refused because frames were
# pending.
#
#   A. deleted_scene_drops_the_frames: after the scene they are bound to is
#      deleted, the next apply empties the queue.
#   B. live_scene_keeps_the_frames: with that scene still there, the frames
#      stay queued while another scene is active.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    client = __import__(pkg + ".core.client", fromlist=["x"])
    facade = __import__(pkg + ".core.facade", fromlist=["x"])
    com = facade.communicator
    runner = com._runner
    window = bpy.context.window_manager.windows[0]
    home = bpy.context.scene

    def queue_one_frame():
        with runner._anim_lock:
            runner._anim_frames.append(("frame",))
            runner._anim_total = 1

    def pending():
        return com.has_pending_animation_frames()

    # B first: the bound scene is alive, another one is active.
    bound = bpy.data.scenes.new("rig-bound")
    window.scene = bound
    client.bind_apply_scene(bound)
    queue_one_frame()
    window.scene = home
    kept = client._other_scene_is_active()
    still = pending()
    check("B_live_scene_keeps_the_frames", kept and still,
          {"waiting": kept, "pending": still})

    # A: the same, then the bound scene is deleted.
    bpy.data.scenes.remove(bound)
    waiting = client._other_scene_is_active()
    client.apply_animation()
    check("A_deleted_scene_drops_the_frames",
          not waiting and not pending() and window.scene == home,
          {"waiting": waiting, "pending": pending()})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
