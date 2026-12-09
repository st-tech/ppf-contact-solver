# File: scenarios/bl_mcp_call_after_file_load.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP calls around a file load made by a script.
#
# A file loaded from a script or a timer leaves Blender's context with no
# window and no screen until the event loop has run again.
#
#   A. calls_behind_a_load_run_with_a_window: three calls queued behind a
#      run_python_script that opens a .blend (capture_viewport_image,
#      refresh_ui, capture_static_deformation) all succeed, and the capture
#      they start runs to its end.
#   B. a_job_started_after_a_load_in_the_same_script_runs: one script opens
#      the .blend and then calls recapture_all_deformations; the job runs to
#      its end and nothing is left running.
#   C. a_job_a_load_cancels_is_reported: a capture queued ahead of the load is
#      canceled by it, and get_modal_job_status says so.
#   D. a_load_right_after_a_reload_keeps_the_servers: a file opened before the
#      timers register() set have fired leaves the MCP server restarted and the
#      frame pump not stopped.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# It drives the add-on's in-process MCP server and never steps the solver.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server.
PLATFORMS = ("linux", "win32")

# Its driver hands the main thread back to Blender's event loop (DEFERRED), so
# it is left out where Blender runs without one (PPF_BLENDER_HEADLESS=1, the
# Windows CI leg).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    ts = __import__(pkg + ".mcp.task_system", fromlist=["_"])
    work = tempfile.mkdtemp()
    blend = os.path.join(work, "animated.blend")

    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, 6
    cube = bpy.data.objects["Cube"]
    cube.shape_key_add(name="Basis")
    key = cube.shape_key_add(name="Lift")
    for point in key.data:
        point.co.z += 1.0
    for frame, value in ((1, 0.0), (6, 1.0)):
        key.value = value
        key.keyframe_insert("value", frame=frame)

    def tool(name, arguments, request_id):
        return mcp_tool(pkg, url, name, arguments, request_id=request_id)[0]

    group = tool("create_group", {"type": "STATIC"}, 1)["group_uuid"]
    tool("add_objects_to_group",
         {"group_uuid": group, "object_names": ["Cube"]}, 2)
    bpy.ops.wm.save_as_mainfile(filepath=blend)
    load = "bpy.ops.wm.open_mainfile(filepath=%r)\n" % blend

    def send(name, arguments, request_id):
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments}, request_id)
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(resp=mcp_post(url, body, headers, timeout=60.0)),
            daemon=True)
        thread.start()
        return thread, box

    def payload(box):
        response = box.get("resp") or {}
        text = response.get("body") or ""
        lines = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
        envelope = json.loads(lines[-1] if lines else text)
        return mcp_tool_payload(envelope)

    def session():
        # Queued in order while this driver holds the main thread, so one tick
        # of the add-on's pump finds all four.
        sent = []
        calls = (
            ("run_python_script", {"code": load}),
            ("capture_viewport_image", {"filepath": os.path.join(work, "shot.png")}),
            ("refresh_ui", {}),
            ("capture_static_deformation",
             {"group_uuid": group, "object_name": "Cube"}),
        )
        for number, (name, arguments) in enumerate(calls, 10):
            sent.append(send(name, arguments, number))
            deadline = time.time() + 10.0
            while len(ts._mcp_task_queue) < len(sent) and time.time() < deadline:
                time.sleep(0.01)
        queued = len(ts._mcp_task_queue)
        waited = 0.0
        while any(thread.is_alive() for thread, _ in sent) and waited < 30.0:
            waited += 0.2
            yield 0.2
        replies = [payload(box) for _, box in sent]
        status = yield from settled()
        mcp_check(result, "A_calls_behind_a_load_run_with_a_window",
                  queued == 4
                  and all(reply.get("status") == "success" for reply in replies)
                  and status["running_jobs"] == []
                  and status["last_outcomes"].get(
                      "static_deformation_capture", {}).get("level") == "INFO",
                  {"queued": queued, "replies": replies, "status": status})

        code = (load + "from %s.ops.api import solver\n"
                "solver.recapture_all_deformations()\n" % pkg)
        thread, box = send("run_python_script", {"code": code}, 20)
        waited = 0.0
        while thread.is_alive() and waited < 30.0:
            waited += 0.2
            yield 0.2
        reply = payload(box)
        status = yield from settled()
        mcp_check(result, "B_a_job_started_after_a_load_in_the_same_script_runs",
                  reply.get("status") == "success"
                  and status["running_jobs"] == []
                  and status["last_outcomes"].get(
                      "recapture_all_deformations", {}).get("level") == "INFO",
                  {"reply": reply, "status": status})

        sent = []
        for number, (name, arguments) in enumerate((calls[3], calls[0]), 30):
            sent.append(send(name, arguments, number))
            deadline = time.time() + 10.0
            while len(ts._mcp_task_queue) < len(sent) and time.time() < deadline:
                time.sleep(0.01)
        waited = 0.0
        while any(thread.is_alive() for thread, _ in sent) and waited < 30.0:
            waited += 0.2
            yield 0.2
        replies = [payload(box) for _, box in sent]
        status = yield from settled()
        outcome = status["last_outcomes"].get("static_deformation_capture", {})
        mcp_check(result, "C_a_job_a_load_cancels_is_reported",
                  all(reply.get("status") == "success" for reply in replies)
                  and status["running_jobs"] == []
                  and outcome.get("level") == "ERROR"
                  and "Canceled by Blender" in outcome.get("message", ""),
                  {"replies": replies, "status": status})

        thread, box = send("run_python_script", {"code": load}, 40)
        waited = 0.0
        while thread.is_alive() and waited < 30.0:
            waited += 0.2
            yield 0.2
        reply = payload(box)
        status = yield from settled()
        mcp_check(result, "E_a_load_drops_the_outcomes_of_the_file_left",
                  reply.get("status") == "success" and status["last_outcomes"] == {},
                  {"reply": reply, "status": status})

        # Last: it takes the add-on down and up, as the reload button does.
        import importlib
        reload_mod = importlib.import_module(pkg + ".core.reload_server")
        reload_mod._save_server_state_before_reload()
        bpy.ops.preferences.addon_disable(module=pkg)
        bpy.ops.preferences.addon_enable(module=pkg)
        bpy.ops.wm.open_mainfile(filepath=blend)
        server = pump = None
        waited = 0.0
        while waited < 10.0:
            waited += 0.2
            yield 0.2
            server = importlib.import_module(pkg + ".mcp.mcp_server")
            pump = importlib.import_module(pkg + ".core.frame_pump")
            if server.is_mcp_running() and not pump._pump_stop_requested:
                break
        state = {"running": bool(server.is_mcp_running()),
                 "port": server.get_mcp_server().port,
                 "pump_stopped": pump._pump_stop_requested}
        server.stop_mcp_server()
        mcp_check(result, "D_a_load_right_after_a_reload_keeps_the_servers",
                  state == {"running": True, "port": port,
                            "pump_stopped": False},
                  state)

    def settled():
        # The job's own timer runs between these turns.
        outcomes = __import__(pkg + ".mcp.handlers.simulation", fromlist=["_"])
        waited = 0.0
        while True:
            status = outcomes.get_modal_job_status({})
            if not status["running_jobs"] or waited >= 15.0:
                return status
            waited += 0.2
            yield 0.2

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
    for name in ("A_calls_behind_a_load_run_with_a_window",
                 "B_a_job_started_after_a_load_in_the_same_script_runs",
                 "C_a_job_a_load_cancels_is_reported",
                 "D_a_load_right_after_a_reload_keeps_the_servers"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
