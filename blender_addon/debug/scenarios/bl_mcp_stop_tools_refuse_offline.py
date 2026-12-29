# File: scenarios/bl_mcp_stop_tools_refuse_offline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP Terminate and Save and Quit tools refuse what the add-on refuses.
#
# Background: with no connection the add-on takes up no Terminate (there is
# no transport to send it on) and sends no Save and Quit, and the panel's
# Save and Quit button is greyed out. terminate_simulation and
# save_and_quit_simulation did not check, so each answered that it had
# initiated a request nothing sent.
#
#   A. terminate_refused_offline: terminate_simulation answers an error and
#      the add-on is still idle.
#   B. save_and_quit_refused_offline: save_and_quit_simulation answers an
#      error, as the Save and Quit button's poll is False.
#
#   C. offline_refusals_name_the_cause: every tool whose button's poll is
#      false says so in one sentence that names the cause and the tool that
#      fixes it ("not connected ... connect_ssh ..."), never the generic
#      "operator conditions not met".
#   D. no_checkpoint_refusals_name_it: connected, Ready to Run, no saved
#      checkpoint: resume_simulation and resume_simulation_from say "no
#      checkpoint is saved" and name list_checkpoint_frames (they said only
#      "operator conditions not met (status=Ready to Run)").
#   E. state_refusals_name_the_cause: no data uploaded (names transfer_data),
#      a run simulating (names save_and_quit_simulation, and Save and Quit
#      itself is open), nothing simulating, no other solver, no solved
#      animation, no simulated frame to fetch: each says which.
#   F. stale_port_error_is_not_reported_as_failure: get_connection_info and
#      get_remote_status show an empty `error` and the message as
#      `superseded_error` once our own server answers on the port the error
#      names, as the panel hides it; a standing error stays in `error`.
#
# Pure UI scenario: no server, no solver, no transfer. C-F set the add-on's
# state directly, as the drift scenario does.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    sim_tools = imp(".mcp.handlers.simulation")
    control = imp(".ui.solver_control_ops")
    com = facade.communicator
    engine = facade.engine

    offline = not com.is_connected()
    term = sim_tools.terminate_simulation({})
    busy_after = com.busy()
    result["checks"]["A_terminate_refused_offline"] = {
        "ok": offline and term.get("status") == "error" and not busy_after,
        "details": {"offline": offline, "reply": term,
                    "busy_after": busy_after},
    }

    poll = bool(control.SOLVER_OT_SaveAndQuit.poll(bpy.context))
    save = sim_tools.save_and_quit_simulation({})
    result["checks"]["B_save_and_quit_refused_offline"] = {
        "ok": offline and not poll and save.get("status") == "error",
        "details": {"offline": offline, "poll": poll, "reply": save},
    }

    from dataclasses import replace
    stm = imp(".core.state")
    reg = imp(".mcp.decorators").get_handler_registry()
    main_panel = imp(".ui.main_panel")
    runner = facade.runner

    def tool(name, args=None):
        reply = reg[name]["func"](args or {})
        return reply.get("status"), str(reply.get("message", reply))

    def put(**fields):
        with engine._lock:
            engine._state = replace(stm.AppState(), **fields)

    def online(solver, **more):
        runner._response_cache.clear()
        if "saved" in more:
            runner._response_cache.record({"saved_states": more.pop("saved")})
        more.setdefault("activity", stm.Activity.IDLE)
        put(phase=stm.Phase.ONLINE, server=stm.Server.RUNNING, solver=solver,
            remote_root="/tmp/_rig_refusals", **more)

    def says(reply, *needles):
        kind, text = reply
        return (kind == "error" and "operator conditions not met" not in text
                and all(n in text for n in needles))

    # C. offline
    engine.reset()
    offline_calls = [
        ("run_simulation", {}), ("resume_simulation", {}),
        ("resume_simulation_from", {"frame": 1}), ("update_params", {}),
        ("fetch_animation", {}), ("delete_remote_data", {}),
        ("kill_other_solvers", {}), ("save_and_quit_simulation", {}),
        ("build_remote_scene", {}), ("debug_transfer_without_build", {}),
        ("debug_data_send", {}), ("debug_data_receive", {}),
        ("execute_server_command", {"server_script": "--a b"}),
    ]
    replies = {n: tool(n, a) for n, a in offline_calls}
    result["checks"]["C_offline_refusals_name_the_cause"] = {
        "ok": all(says(v, "not connected", "connect_ssh") or
                  (n == "debug_data_receive" and says(v, "none was sent"))
                  for n, v in replies.items()),
        "details": {n: v[1][:160] for n, v in replies.items()
                    if not says(v, "not connected", "connect_ssh")},
    }

    # D. Ready to Run: the Resume buttons are greyed by the status, so the
    # refusal names the status; Resumable with nothing saved names the missing
    # checkpoint.
    online(stm.Solver.READY)
    d1, d2 = tool("resume_simulation"), tool("resume_simulation_from", {"frame": 1})
    result["checks"]["D_ready_status_refusals_name_it"] = {
        "ok": says(d1, "Ready to Run", "does not allow it")
        and says(d2, "Ready to Run", "does not allow it"),
        "details": {"resume": d1[1][:200], "from": d2[1][:200]},
    }
    online(stm.Solver.RESUMABLE)
    d3, d4 = tool("resume_simulation"), tool("resume_simulation_from", {"frame": 1})
    result["checks"]["D2_no_checkpoint_refusals_name_it"] = {
        "ok": says(d3, "no checkpoint is saved", "list_checkpoint_frames")
        and says(d4, "no checkpoint is saved", "list_checkpoint_frames"),
        "details": {"resume": d3[1][:200], "from": d4[1][:200]},
    }

    # E. other states
    saved_project = runner.project_name
    runner.project_name = imp(".models.groups").get_addon_data(
        bpy.context.scene).state.project_name
    cases = {}
    online(stm.Solver.NO_DATA)
    cases["run_no_data"] = (tool("run_simulation"), ("transfer_data",))
    cases["update_no_data"] = (tool("update_params"), ("transfer_data",))
    online(stm.Solver.READY)
    cases["fetch_no_frame"] = (tool("fetch_animation"), ("no simulated frame",))
    cases["save_quit_idle"] = (tool("save_and_quit_simulation"),
                               ("no run of this project is simulating",))
    cases["kill_none"] = (tool("kill_other_solvers"), ("no solver of another project",))
    cases["clear_none"] = (tool("clear_local_animation"), ("no solved animation",))
    cases["delete_no_data"] = (tool("delete_remote_data"), ("no data of this project",))
    online(stm.Solver.RUNNING)
    cases["run_while_running"] = (tool("run_simulation"), ("save_and_quit_simulation",))
    cases["resume_while_running"] = (tool("resume_simulation"), ("get_remote_status",))
    online(stm.Solver.READY, activity=stm.Activity.SENDING)
    cases["run_in_flight"] = (tool("run_simulation"), ("in flight", "get_remote_status"))
    put(phase=stm.Phase.ONLINE, server=stm.Server.UNKNOWN)
    cases["run_server_down"] = (tool("run_simulation"), ("start_remote_server",))
    result["checks"]["E_state_refusals_name_the_cause"] = {
        "ok": all(says(r_, *n) for r_, n in cases.values()),
        "details": {k: r_[1][:200] for k, (r_, n) in cases.items()
                    if not says(r_, *n)},
    }

    # F. stale port error
    original = main_panel._our_server_responding_in_error
    try:
        text = "Port 9090 is in use by another program"
        online(stm.Solver.READY, error=text)
        main_panel._our_server_responding_in_error = lambda _e: True
        info = reg["get_connection_info"]["func"]({})["connection_status"]
        rem = reg["get_remote_status"]["func"]({})
        stale_ok = (info["error"] == "" and rem["error"] == ""
                    and info["superseded_error"] == text
                    and rem["superseded_error"] == text)
        main_panel._our_server_responding_in_error = lambda _e: False
        info2 = reg["get_connection_info"]["func"]({})["connection_status"]
        rem2 = reg["get_remote_status"]["func"]({})
        standing_ok = (info2["error"] == text and rem2["error"] == text
                       and info2["superseded_error"] is None
                       and rem2["superseded_error"] is None)
    finally:
        main_panel._our_server_responding_in_error = original
    result["checks"]["F_stale_port_error_is_not_reported_as_failure"] = {
        "ok": stale_ok and standing_ok,
        "details": {"stale": [info, rem.get("error"), rem.get("superseded_error")],
                    "standing": [info2["error"], info2["superseded_error"]]},
    }
    engine.reset()
    runner._response_cache.clear()
    runner.project_name = saved_project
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
