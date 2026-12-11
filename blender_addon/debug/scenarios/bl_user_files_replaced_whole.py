# File: scenarios/bl_user_files_replaced_whole.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A file the user named is replaced only by a whole new one. Blender writes
# an image into the file it is given, so capture_viewport_image and Debug
# Render, which handed it the destination itself, left a truncated image
# where the previous one was when the write failed part way. Both now render
# beside the destination (core/replace_file.replacing) and put the result in
# its place once whole.
#
# The failure is made real: a file size limit (RLIMIT_FSIZE, with SIGXFSZ
# ignored so the write fails instead of killing Blender) stops Blender's
# image writer past the limit, which is what a full disk does.
#
# Assertions:
#   A. capture_keeps_old_file_on_failed_write -- capture_viewport_image
#      under the limit is refused, and the image that was at the path is
#      there byte for byte, with no staging folder left beside it. It left
#      the first bytes of the new image.
#   B. capture_writes_whole -- without the limit the capture writes a PNG
#      that replaces the old file.
#   C. render_frame_keeps_old_file_on_failed_write -- a Debug Render frame
#      under the limit ends the render as failed, and the frame file that
#      was there is byte for byte as it was. It was truncated.
#
# Linux only: the limit is POSIX. Windows takes the same writer through
# replacing(), which the host test _replacing_user_paths_ runs there.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# Drives the add-on's MCP server and the Debug Render operator; never asks
# the solver to step.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# RLIMIT_FSIZE is POSIX, and macOS GitHub-hosted runners block loopback HTTP
# to Blender's MCP server.
PLATFORMS = ("linux",)

# A viewport capture and a render need Blender's window.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import resource
import signal
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    actual_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % actual_port
    request_ids = [0]

    def call(name, arguments=None):
        request_ids[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, arguments or {},
                                 request_id=request_ids[0])
        return payload

    # Far below an uncompressed image, far above every request and reply.
    LIMIT = 256 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    old_handler = signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

    def limited(fn):
        resource.setrlimit(resource.RLIMIT_FSIZE, (LIMIT, hard))
        try:
            return fn()
        finally:
            resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))

    work = tempfile.mkdtemp(prefix="ppf_replaced_whole_")
    OLD = b"the previous image, kept whole"

    def plant(path):
        with open(path, "wb") as f:
            f.write(OLD)

    def held(path):
        with open(path, "rb") as f:
            return f.read() == OLD

    scene = bpy.context.scene
    image = scene.render.image_settings
    image.media_type = "IMAGE"
    image.file_format = "PNG"
    # Uncompressed, so the image is far past the limit.
    image.compression = 0
    scene.render.engine = "BLENDER_WORKBENCH"

    # A
    shot = os.path.join(work, "shot.png")
    plant(shot)
    reply = limited(lambda: call("capture_viewport_image",
                                 {"filepath": shot, "max_size": 800}))
    mcp_check(result, "A_capture_keeps_old_file_on_failed_write",
              reply.get("status") == "error" and held(shot)
              and sorted(os.listdir(work)) == ["shot.png"],
              {"reply": reply, "size": os.path.getsize(shot),
               "folder": sorted(os.listdir(work))})

    # B
    reply = call("capture_viewport_image", {"filepath": shot, "max_size": 64})
    with open(shot, "rb") as f:
        head = f.read(8)
    mcp_check(result, "B_capture_writes_whole",
              reply.get("status") == "success" and head == b"\x89PNG\r\n\x1a\n"
              and sorted(os.listdir(work)) == ["shot.png"],
              {"reply": reply, "head": repr(head), "folder": sorted(os.listdir(work))})
    call("clear_solver")
    mcp_mod.stop_mcp_server()

    # C
    debug_ops = __import__(pkg + ".ui.debug_ops", fromlist=["_render_anim_tick"])
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.mesh.primitive_cube_add()
    bpy.ops.object.camera_add(location=(0.0, -6.0, 0.0), rotation=(1.5708, 0.0, 0.0))
    scene.camera = bpy.context.active_object
    scene.render.resolution_x = 512
    scene.render.resolution_y = 512
    scene.render.resolution_percentage = 100
    scene.frame_start = 1
    scene.frame_end = 1
    frames = os.path.join(work, "frames")
    os.makedirs(frames)
    scene.render.filepath = os.path.join(frames, "f_")
    frame_file = bpy.path.abspath(scene.render.frame_path(frame=1))
    plant(frame_file)
    bpy.ops.debug.render_animation("EXEC_DEFAULT")
    # Each frame runs on a timer; it is driven here, one call per frame, so
    # the limit covers the frame and nothing else.
    bpy.app.timers.unregister(debug_ops._render_anim_tick)

    def drive():
        for _ in range(10):
            if debug_ops._render_anim_tick() is None:
                return

    limited(drive)
    run = debug_ops.last_render_run() or {}
    mcp_check(result, "C_render_frame_keeps_old_file_on_failed_write",
              run.get("outcome") == "failed" and held(frame_file)
              and sorted(os.listdir(frames)) == [os.path.basename(frame_file)],
              {"run": run, "size": os.path.getsize(frame_file),
               "folder": sorted(os.listdir(frames))})
    signal.signal(signal.SIGXFSZ, old_handler)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    if result.get("errors"):
        return {"status": "fail", "violations": result["errors"][:4]}
    return r.report_named_checks(result.get("checks", {}))
