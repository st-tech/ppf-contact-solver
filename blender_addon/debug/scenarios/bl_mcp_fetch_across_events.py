# File: scenarios/bl_mcp_fetch_across_events.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a fetch and a command in flight do when the file or the connection
# changes under them.
#
#   A. save_as_during_a_fetch_lands_in_the_new_folder: Save As while a Fetch
#      All has frames queued and none applied; every frame lands in the new
#      file's data folder, the modifier points there, the fetch ends INFO.
#   B. fetch_lost_with_its_connection_is_reported: the connection is lost
#      under a running fetch; get_fetch_status says it, with the cause, and
#      get_connection_info carries the same cause.
#   C. a_command_of_the_earlier_connection_reports_nothing: a shell command
#      in flight when the connection is dropped and made again is not
#      reported as the new connection's result.
#   D. unfetched_count_is_of_the_scenes_own_project: a run's frames not
#      fetched are not counted against another scene's project (which blocked
#      its export with a Fetch All that is greyed there), and still are
#      against the scene that fetched some of them.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# headless-ok: animation_cancel is guarded and needs no window (run with PPF_BLENDER_HEADLESS=1 and passes).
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
PROJECT = "mcp_fetch_across_events"
probe = {}
try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_Transfer"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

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

    plane = dh.reset_scene_to_pinned_plane(name="SwapSheet")
    pin = plane.vertex_groups["AllPin"]
    pin.remove([2, 3])
    root = dh.configure_state(project_name=PROJECT, frame_count=10, gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    sent = tool("transfer_data")
    built = wait(lambda: not dh.com.busy() and solver() == "READY", 120.0)
    started = tool("run_simulation")
    ran = dh._await_running_then_ready(timeout=120.0)
    dh.force_frame_query(expected_frames=9)
    dh.wait_not_busy(timeout=30.0)
    solver_ui.prepare_animation_targets(bpy.context)
    dh.fetch_and_drain()
    probe["setup"] = [sent, built, started, ran]

    class Fetch:
        def setup_modal(self, context):
            pass
        def report(self, kind, message):
            pass
    fetch_class = solver_ui.SOLVER_OT_FetchData

    def press_fetch():
        dh.wait_not_busy(timeout=30.0)
        root.state.clear_fetched_frames()
        dh.facade.runner.clear_fetched_frames()
        op = Fetch()
        return op, fetch_class.execute(op, bpy.context)

    def finish_fetch(op):
        def done():
            dh.client.apply_animation()
            return fetch_class.is_complete(op)
        ended = wait(done, 60.0)
        if ended:
            fetch_class.on_complete(op, bpy.context)
        if bpy.context.screen and bpy.context.screen.is_animation_playing:
            bpy.ops.screen.animation_cancel(restore_frame=False)
        return ended

    finish_fetch(press_fetch()[0])
    probe["fetched_first"] = tool("get_fetch_status")["fetched_count"]

    # ---- S1: Save As while a fetch is applying
    d = tempfile.mkdtemp(prefix="swap_")
    op, pressed = press_fetch()
    seen = []
    rt = dh.facade.runner
    for _ in range(400):
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        with rt._anim_lock:
            a, t, q = rt._anim_applied, rt._anim_total, len(rt._anim_frames)
        seen.append((a, t, q))
        if a > 0 or q > 0:
            break
        time.sleep(0.02)
    probe["before_save"] = seen[-1]
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(d, "a.blend"))
    ended = finish_fetch(op)
    st = tool("get_fetch_status")
    mods = [(m.type, m.filepath) for m in plane.modifiers]
    pc2 = dh.find_pc2_for(plane)

    st = tool("get_fetch_status")
    pc2 = dh.find_pc2_for(plane)
    new_dir = os.path.join(d, "data", "a")
    in_new = bool(pc2) and os.path.dirname(os.path.realpath(pc2)) == os.path.realpath(new_dir)
    frames = dh.client.read_pc2_frame_count(pc2) if pc2 and os.path.exists(pc2) else None
    dh.record("A_save_as_during_a_fetch_lands_in_the_new_folder",
              pressed == {"RUNNING_MODAL"} and probe["before_save"][2] > 0 and ended
              and (st["last_fetch"] or {}).get("level") == "INFO"
              and in_new and frames == 10
              and st["unfetched_count"] == 0 and st["export_ready"] is True,
              {"pressed": list(pressed), "before_save": probe["before_save"], "ended": ended,
               "last": st["last_fetch"], "pc2": pc2, "frames": frames, "fetched": st["fetched_count"]})

    # ----- B: a connection lost while fetching
    dh.settle_idle()
    solver_ui.prepare_animation_targets(bpy.context)
    op, pressed = press_fetch()
    dh.facade.engine.dispatch(dh.events.ConnectionLost(cause="rig drop"))
    dh.facade.tick()
    ended = finish_fetch(op)
    last = tool("get_fetch_status").get("last_fetch") or {}
    info = tool("get_connection_info")["connection_status"]
    dh.record("B_fetch_lost_with_its_connection_is_reported",
              pressed == {"RUNNING_MODAL"} and ended and last.get("level") == "ERROR"
              and "rig drop" in last.get("message", "")
              and info["connected"] is False and "rig drop" in info["error"],
              {"last": last, "info": info})

    # ----- C: a shell command in flight across a reconnect
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.settle_idle()
    sent = tool("execute_shell_command", {"shell_command": "sleep 3; echo FIRST"})
    tool("disconnect")
    wait(lambda: not dh.com.is_connected(), 15.0)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    wait(lambda: False, 5.0)
    shell = tool("get_shell_command_result")
    dh.record("C_a_command_of_the_earlier_connection_reports_nothing",
              sent.get("status") == "success" and shell.get("exit_code") is None
              and shell.get("stdout") is None and shell.get("busy") is False,
              {"sent": sent, "result": shell})

    # ----- D: the run's frame count is of the connection's project only
    dh.settle_idle()
    dh.force_frame_query(expected_frames=9)
    dh.wait_not_busy(timeout=30.0)
    root.state.clear_fetched_frames()
    own = tool("get_fetch_status")
    first = bpy.context.scene
    second = bpy.data.scenes.new("Second")
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    groups_mod.get_addon_data(second).state.project_name = "another_project"
    bpy.context.window.scene = second
    other = tool("get_fetch_status")
    bpy.context.window.scene = first
    # A scene holding some of the project's frames counts the rest of them
    # even while its name field names no project the connection can follow.
    root.state.add_fetched_frame(1)
    root.state.project_name = ""
    unnamed = tool("get_fetch_status")
    root.state.project_name = PROJECT
    dh.record("D_unfetched_count_is_of_the_scenes_own_project",
              own["unfetched_count"] == 9
              and own["export_ready"] is False
              and other["unfetched_count"] == 0
              and "Unfetched" not in (other["export_blocked_reason"] or "")
              and unnamed["unfetched_count"] == 8,
              {"own": own, "other": other, "unnamed": unnamed})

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
