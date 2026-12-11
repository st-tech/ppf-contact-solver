# File: scenarios/bl_run_end_frames_in_flight.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The last frames of a run while they are still on their way.
#
# When a run ends, the add-on moves its engine on from RUNNING and, in the
# same step, sends a last live fetch for the frames the run wrote since the
# previous one. That fetch downloads on the I/O worker before its frames are
# queued for the frame pump. While it downloads, nothing in the engine state
# or the queue said so: get_remote_status read Ready to Run or Resumable, and
# the refusals of the jobs that frames arriving stand in the way of (a bake,
# a capture, Render Animation, Fetch All, a Resolve run) read only the queue,
# so Render Animation and Fetch All were admitted with the run's last frames
# about to be written under them, which the job matrix refuses (Pump). Over
# SSH that download takes as long as the link makes it.
#
# The download is held here for a few seconds, as a slow link holds it.
#
#   A. status_says_frames_are_on_their_way -- while the run's last fetch
#      downloads and its engine has moved on, get_remote_status and
#      get_fetch_status say frames are arriving.
#   B. jobs_refused_while_they_arrive -- render_animation and fetch_animation
#      are refused then, naming the frames, and neither starts.
#   C. all_frames_land_once_done -- once nothing is arriving, the fetched
#      record holds the run's last frame, and the status says nothing is
#      arriving.
#

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The frame pump and the engine's poll run on Blender's timers.
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_status_says_frames_are_on_their_way",
    "B_jobs_refused_while_they_arrive",
    "C_all_frames_land_once_done",
)

_DRIVER_BODY = r"""
import importlib
import os
import tempfile
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "frames_in_flight"
FRAMES = 36
HOLD = 3.0


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    def imp(name):
        return importlib.import_module(pkg + name)

    client = imp(".core.client")
    com = client.communicator
    facade = imp(".core.facade")
    derived = imp(".core.derived")
    groups = imp(".models.groups")
    solver_ui = imp(".ui.solver")
    debug_ops = imp(".ui.debug_ops")
    reg = imp(".mcp.decorators").get_handler_registry()

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8,
                                    size=0.5, location=(0.0, 0.0, 0.5))
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    viewer = bpy.data.objects.new("Viewer", bpy.data.cameras.new("Viewer"))
    viewer.location = (0.0, -4.0, 0.5)
    viewer.rotation_euler = (1.5, 0.0, 0.0)
    bpy.context.collection.objects.link(viewer)
    scene = bpy.context.scene
    scene.camera = viewer
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.render.filepath = os.path.join(tempfile.mkdtemp(prefix="in_flight_"), "f_")
    dh.save_blend(PROBE_DIR, "frames_in_flight.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                       frame_rate=25, gravity=(0.0, 0.0, -9.8))

    def sync_tool(name, arguments=None):
        payload, raw = mcp_tool(pkg, url, name, arguments or {}, timeout=30.0)
        if raw.get("isError"):
            raise RuntimeError("setup %s refused: %r" % (name, payload or raw))
        return payload

    shell = sync_tool("create_group", {"name": "Cloth", "type": "SHELL"})["group_uuid"]
    sync_tool("add_objects_to_group", {"group_uuid": shell, "object_names": ["Sheet"]})
    sync_tool("create_vertex_group", {"object_name": "Sheet", "name": "Edge",
                                      "indices": [0, 1]})
    sync_tool("add_pin_vertex_group", {"group_uuid": shell,
                                       "vertex_group_identifier": "Sheet::Edge"})
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def local_tool(name, args=None):
        try:
            reply = reg[name]["func"](dict(args or {}))
        except Exception as exc:
            return {"ok": False, "text": "EXCEPTION %s: %s" % (type(exc).__name__, exc),
                    "payload": {}}
        return {"ok": reply.get("status") != "error",
                "text": str(reply.get("message", reply))[:400], "payload": reply}

    def until(predicate, timeout):
        waited = 0.0
        while waited < timeout:
            if predicate():
                return True
            waited += 0.02
            yield 0.02
        return False

    def fetched():
        state = groups.get_addon_data(bpy.context.scene).state
        return sorted(state.convert_fetched_frames_to_list())

    runner = facade.runner
    hold = {"active": False, "held": 0}
    original = runner._do_fetch_frames

    def held_fetch(root, frame_count, fetched_list, only_latest, *rest):
        # The run's last live fetch, as a slow link holds it: its answer
        # says the run is over.
        last = (only_latest and not derived.is_sim_running_from_response(
            runner._response_cache.last_response))
        if last and hold["active"]:
            hold["held"] += 1
            time.sleep(HOLD)
        return original(root, frame_count, fetched_list, only_latest, *rest)

    def session():
        sent = local_tool("transfer_data")
        ok = yield from until(lambda: com.info.status.value == "Ready to Run"
                              and not com.busy(), 240.0)
        if not ok:
            raise RuntimeError("build: %r %r" % (sent, com.info.status.value))
        runner._do_fetch_frames = held_fetch
        hold["active"] = True
        started = local_tool("run_simulation")
        if not started["ok"]:
            raise RuntimeError("run: %r" % (started,))
        # The step after the engine has moved on from the run, with the last
        # fetch held on the worker.
        moved = yield from until(
            lambda: hold["held"] > 0
            and facade.engine.state.solver.name not in ("RUNNING", "STARTING"), 240.0)
        window = {}
        if moved:
            window = {
                "status": local_tool("get_remote_status")["payload"],
                "fetch": local_tool("get_fetch_status")["payload"],
                "refusal": solver_ui.frames_arriving_refusal(),
                "queued": bool(com.animation.frame), "applying": bool(com.applying),
                "fetched": fetched(),
            }
            render = local_tool("render_animation", {"overwrite": True})
            fetch_all = local_tool("fetch_animation")
            started = {"render": bool(debug_ops.is_render_anim_running()),
                       "fetch": facade.engine.state.activity.name}
        else:
            render = fetch_all = {"ok": None, "text": "the run never ended"}
            started = {}
        status = window.get("status") or {}
        fetch = window.get("fetch") or {}
        mcp_check(result, "A_status_says_frames_are_on_their_way",
                  moved and status.get("frames_arriving") is True
                  and fetch.get("frames_arriving") is True,
                  {"moved": moved, "status": {k: status.get(k) for k in (
                      "current_status", "frames_arriving")},
                   "fetch": {k: fetch.get(k) for k in (
                       "fetched_count", "frames_arriving")},
                   "refusal": window.get("refusal"), "queued": window.get("queued"),
                   "applying": window.get("applying"),
                   "fetched": window.get("fetched")})
        mcp_check(result, "B_jobs_refused_while_they_arrive",
                  moved and render["ok"] is False and fetch_all["ok"] is False
                  and "fetching or applying" in render["text"]
                  and "fetching or applying" in fetch_all["text"]
                  and started == {"render": False, "fetch": "IDLE"},
                  {"render": render["text"], "fetch": fetch_all["text"],
                   "started": started})
        hold["active"] = False
        yield from until(lambda: not debug_ops.is_render_anim_running(), 60.0)
        done = yield from until(
            lambda: not local_tool("get_remote_status")["payload"].get("frames_arriving")
            and not com.animation.frame and not com.applying, 60.0)
        last = local_tool("get_remote_status")["payload"]
        mcp_check(result, "C_all_frames_land_once_done",
                  done and bool(fetched())
                  and max(fetched()) == (com.info.response or {}).get("frame")
                  and last.get("frames_arriving") is False,
                  {"done": done, "fetched": fetched(),
                   "server_frame": (com.info.response or {}).get("frame"),
                   "frames_arriving": last.get("frames_arriving"),
                   "status": last.get("current_status")})
        runner._do_fetch_frames = original

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            runner._do_fetch_frames = original
        except Exception:
            pass
        try:
            __import__(pkg + ".mcp.mcp_server", fromlist=["stop_mcp_server"]).stop_mcp_server()
        except Exception:
            pass
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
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
