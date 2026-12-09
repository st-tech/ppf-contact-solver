# File: scenarios/bl_debug_render_load_and_save.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Debug Render (debug panel, and MCP render_animation) ends when a file
# load cuts it short, and a save between two of its frames records the
# scene's own output path.
#
# Background: the render steps on a timer that is not persistent, so a file
# load removed it and the render stayed running for the rest of the session:
# Render was refused and get_render_animation_status reported it running.
# Between frames the scene's output path was left set to the last frame's
# file, so a save or auto-save then wrote that file name as the output path.
#
#   A. load_ends_render: after Render and a file load, no render is running
#      and Render is accepted again.
#   B. save_between_frames_keeps_path: after one frame, the output path a
#      save writes is the one the scene had before the render.
#   C. video_output_is_refused: with a video output format, which no single
#      frame can be written to, Render and render_animation refuse and no
#      render starts.
#   D. how_a_render_ended_is_reported: get_render_animation_status says a
#      render finished, was stopped, or failed and why.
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
    dbg = __import__(pkg + ".ui.debug_ops", fromlist=["_render_anim_tick"])
    work = tempfile.mkdtemp()

    def tick():
        # The timer runs with a window in context; a driver after a file
        # load has none of its own.
        wins = bpy.context.window_manager.windows
        if not wins:
            return dbg._render_anim_tick()
        with bpy.context.temp_override(window=wins[0], screen=wins[0].screen):
            return dbg._render_anim_tick()

    def setup():
        scene = bpy.context.scene
        if scene.camera is None:
            # The render needs a camera; the factory scene may have none.
            viewer = bpy.data.objects.new(
                "RigRenderCamera", bpy.data.cameras.new("RigRenderCamera"))
            scene.collection.objects.link(viewer)
            scene.camera = viewer
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 1
        scene.cycles.device = "CPU"
        scene.render.resolution_x = scene.render.resolution_y = 8
        scene.frame_start, scene.frame_end = 1, 3
        scene.render.filepath = os.path.join(work, "frame_")
        return scene

    scene = setup()
    path = scene.render.filepath
    bpy.ops.debug.render_animation("EXEC_DEFAULT")
    tick()
    frames = sorted(os.listdir(work))
    mid_render = dbg.is_render_anim_running()
    between = scene.render.filepath
    blend = os.path.join(work, "mid.blend")
    bpy.ops.wm.save_as_mainfile(filepath=blend, copy=True)
    if mid_render:
        bpy.ops.debug.stop_render_animation()
        tick()
    bpy.ops.wm.open_mainfile(filepath=blend)
    saved = bpy.context.scene.render.filepath
    result["checks"]["B_save_between_frames_keeps_path"] = {
        "ok": mid_render and frames == ["frame_0001.png"]
        and between == path and saved == path,
        "details": {"mid_render": mid_render, "frames": frames,
                    "between_frames": between,
                    "saved": saved, "expected": path},
    }

    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def drive():
        for _ in range(10):
            if tick() is None:
                break

    scene = setup()
    image = scene.render.image_settings
    if hasattr(image, "media_type"):
        image.media_type = "VIDEO"
    image.file_format = "FFMPEG"
    answer = tool("render_animation", {"overwrite": True})
    try:
        pressed = sorted(bpy.ops.debug.render_animation("EXEC_DEFAULT"))
    except RuntimeError as exc:
        pressed = str(exc)
    ran = dbg.is_render_anim_running()
    drive()
    result["checks"]["C_video_output_is_refused"] = {
        "ok": answer.get("status") == "error" and "video" in answer.get("message", "")
        and "video" in str(pressed) and not ran,
        "details": {"mcp": answer, "operator": pressed, "running": ran},
    }
    if hasattr(image, "media_type"):
        image.media_type = "IMAGE"
    image.file_format = "PNG"

    def ended(name):
        return tool("get_render_animation_status").get("last_run") or {"missing": name}

    scene.render.filepath = os.path.join(work, "ended_")
    tool("render_animation", {"overwrite": True})
    drive()
    finished = ended("finished")
    tool("render_animation", {"overwrite": True})
    tick()
    tool("stop_render_animation")
    drive()
    stopped = ended("stopped")
    camera, scene.camera = scene.camera, None
    tool("render_animation", {"overwrite": True})
    drive()
    failed = ended("failed")
    scene.camera = camera
    result["checks"]["D_how_a_render_ended_is_reported"] = {
        "ok": finished == {"outcome": "finished", "frames_done": 3,
                           "frames_total": 3, "error": ""}
        and stopped == {"outcome": "stopped", "frames_done": 1,
                        "frames_total": 3, "error": ""}
        and failed.get("outcome") == "failed" and failed.get("frames_done") == 0
        and "camera" in failed.get("error", ""),
        "details": {"finished": finished, "stopped": stopped, "failed": failed},
    }

    setup()
    bpy.ops.debug.render_animation("EXEC_DEFAULT")
    started = dbg.is_render_anim_running()
    bpy.ops.wm.read_homefile(use_empty=True)
    running = dbg.is_render_anim_running()
    accepts = bpy.ops.debug.render_animation.poll()
    result["checks"]["A_load_ends_render"] = {
        "ok": started and not running and accepts,
        "details": {"started": started, "running_after_load": running,
                    "render_accepted": accepts},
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
