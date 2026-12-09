# File: scenarios/bl_mcp_runtime_connected.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP runtime tools over a live connection: an action refused after the click
# is refused to the caller, and what the panel shows can be read.
#
# One pinned plane and a ten-frame run keep it small. The tools are called
# through the handler registry. The driver holds the main thread, so an
# operator's modal is stood in for by pumping the engine, and the Data
# Receive operator's execute / is_complete / on_complete are driven by hand.
#
# Assertions:
#   A. ``connection_info_names_the_native_connection`` -- get_connection_info
#      reports the native backend type, no SSH or Docker block, and the
#      project the connection is on.
#   B. ``encode_refusal_reaches_the_caller`` -- a Transfer that fails while
#      encoding answers an error naming why, and starts nothing.
#   C. ``transfer_then_run_refuses_drift`` -- transfer_data uploads and
#      builds; run_simulation then refuses changed parameters and changed
#      geometry, and the solver does not start.
#   D. ``refused_update_params_is_an_error`` -- update_params whose upload the
#      add-on turns down answers an error.
#   E. ``run_fetch_and_read_back`` -- run_simulation runs the unchanged scene;
#      get_remote_status carries the panel's statistics and Scene Info, and
#      get_fetch_status the unfetched count before and after the fetch and the
#      modifiers a bake would delete.
#   F. ``statistics_csv_exported`` -- export_statistics_csv writes one row per
#      recorded frame, and refuses a value the object lacks, a path with no
#      .csv suffix and a missing folder without writing; export_usd and
#      export_alembic refuse a suffix their format does not use.
#   G. ``data_round_trip_is_verified`` -- Data Receive finishes and
#      get_debug_operation_results reports that the data matches.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_runtime_connected"


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_Transfer"])
    debug_ui = __import__(pkg + ".ui.debug_ops", fromlist=["DEBUG_OT_DataReceive"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def refused(answer, needle):
        return answer.get("status") == "error" and needle in answer.get("message", "")

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    def solver():
        return dh.facade.engine.state.solver.name

    plane = dh.reset_scene_to_pinned_plane(name="RuntimeSheet")
    # Two of its corners held, so the sheet has vertices to simulate.
    pin = plane.vertex_groups["AllPin"]
    pin.remove([2, 3])
    root = dh.configure_state(project_name=PROJECT, frame_count=10,
                              gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.log("connected")

    # ----- A -----------------------------------------------------------------
    info = tool("get_connection_info")
    kind = info.get("connection_status", {}).get("type")
    dh.record("A_connection_info_names_the_native_connection",
              kind == dh.platform_native()[2] and info.get("ssh_config") == {}
              and info.get("docker_config") == {}
              and info["project_info"].get("connected_project_name") == PROJECT,
              {"info": info})

    # ----- B -----------------------------------------------------------------
    real_encode = solver_ui.encode_param_with_hash

    def failing_encode(context):
        raise ValueError("rig encode refusal")

    solver_ui.encode_param_with_hash = failing_encode
    try:
        broken = tool("transfer_data")
    finally:
        solver_ui.encode_param_with_hash = real_encode
    encode_progress = __import__(pkg + ".core.encode_progress", fromlist=["is_active"])
    dh.record("B_encode_refusal_reaches_the_caller",
              refused(broken, "rig encode refusal") and not dh.com.busy()
              and not encode_progress.is_active(),
              {"answer": broken})
    dh.com.set_error("")

    # ----- C -----------------------------------------------------------------
    sent = tool("transfer_data")
    built = wait(lambda: not dh.com.busy() and solver() == "READY", 120.0)
    step = root.state.step_size
    root.state.step_size = step * 0.5
    drift_params = tool("run_simulation")
    root.state.step_size = step
    co = plane.data.vertices[0].co.copy()
    plane.data.vertices[0].co.z += 0.25
    drift_mesh = tool("run_simulation")
    plane.data.vertices[0].co = co
    dh.record("C_transfer_then_run_refuses_drift",
              sent.get("status") == "success" and built
              and refused(drift_params, "Parameters have changed")
              and refused(drift_mesh, "Geometry has changed")
              and solver() == "READY",
              {"sent": sent, "params": drift_params, "mesh": drift_mesh,
               "solver": solver()})

    # ----- D -----------------------------------------------------------------
    com_class = type(dh.com)
    real_pipeline = com_class.build_pipeline
    com_class.build_pipeline = lambda self, *args, **kwargs: False
    try:
        turned_down = tool("update_params")
    finally:
        com_class.build_pipeline = real_pipeline
    dh.record("D_refused_update_params_is_an_error",
              turned_down.get("status") == "error" and not dh.com.busy(),
              {"answer": turned_down})

    # ----- E -----------------------------------------------------------------
    encode_progress.begin(3, "Encoding parameters...")
    encoding = tool("get_remote_status").get("encode_progress")
    encode_progress.end()
    started = tool("run_simulation")
    ran = dh._await_running_then_ready(timeout=120.0)
    dh.force_frame_query(expected_frames=9)
    status = tool("get_remote_status")
    before = tool("get_fetch_status")
    # What Fetch All prepares before it downloads: the cache modifiers.
    dh.wait_not_busy(timeout=30.0)
    solver_ui.prepare_animation_targets(bpy.context, clear_existing=False)
    applied = dh.fetch_and_drain()
    # Added after the run, above the cache, which is where a bake deletes it.
    plane.modifiers.new("Wave", "WAVE")
    plane.modifiers.move(len(plane.modifiers) - 1, 0)
    after = tool("get_fetch_status")
    statistics = status.get("statistics") or {}
    scene_info = status.get("scene_info") or {}
    raw_info = status.get("server_response", {}).get("scene_info") or {}
    dh.record("E_run_fetch_and_read_back",
              started.get("status") == "success" and ran
              and encoding == {"done": 0, "total": 3,
                               "label": "Encoding parameters..."}
              and statistics.get("title") == "Average Statistics"
              and bool(statistics.get("rows"))
              and bool(scene_info) and set(scene_info) == set(raw_info)
              and before.get("unfetched_count", 0) > 0
              and after.get("unfetched_count") == 0
              and after.get("modifiers_bake_removes") == {plane.name: ["Wave"]},
              {"started": started, "statistics": statistics,
               "scene_info": scene_info, "before": before, "after": after,
               "applied": applied})

    # ----- F -----------------------------------------------------------------
    tmp = tempfile.mkdtemp()
    good = os.path.join(tmp, "speed.csv")
    exported = tool("export_statistics_csv",
                    {"object_name": plane.name, "value": "speed", "filepath": good})
    rows = open(good).read().splitlines() if os.path.exists(good) else []
    series = tool("get_object_statistics_series",
                  {"object_name": plane.name, "channel": "SPEED"})
    bad = [
        tool("export_statistics_csv", {"object_name": plane.name, "value": "volume",
                                       "filepath": os.path.join(tmp, "v.csv")}),
        tool("export_statistics_csv", {"object_name": plane.name, "value": "speed",
                                       "filepath": os.path.join(tmp, "v.txt")}),
        tool("export_statistics_csv", {"object_name": plane.name, "value": "speed",
                                       "filepath": os.path.join(tmp, "no", "v.csv")}),
        tool("export_usd", {"filepath": os.path.join(tmp, "a.txt")}),
        tool("export_alembic", {"filepath": os.path.join(tmp, "a.usd")}),
    ]
    dh.record("F_statistics_csv_exported",
              exported.get("status") == "success" and rows[:1] == ["frame,time_s,value"]
              and len(rows) - 1 == series.get("sample_count") and len(rows) > 1
              and all(a.get("status") == "error" for a in bad)
              and sorted(os.listdir(tmp)) == ["speed.csv"],
              {"exported": exported, "rows": rows, "files": os.listdir(tmp),
               "bad": [a.get("message") for a in bad]})

    # ----- G -----------------------------------------------------------------
    dh.settle_idle()
    sent = tool("debug_data_send", {"data_size_mb": 1})
    dh.wait_not_busy(timeout=60.0)

    class Receive:
        def setup_modal(self, context):
            pass

        def report(self, kind, message):
            pass

    receive = Receive()
    cls = debug_ui.DEBUG_OT_DataReceive
    cls.execute(receive, bpy.context)
    finished = wait(lambda: cls.is_complete(receive), 30.0)
    if finished:
        cls.on_complete(receive, bpy.context)
    outcome = tool("get_debug_operation_results")
    dh.record("G_data_round_trip_is_verified",
              sent.get("status") == "success" and finished
              and (outcome.get("data_receive") or {}).get("matches") is True,
              {"sent": sent, "finished": finished, "outcome": outcome})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
