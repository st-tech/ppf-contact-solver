# File: scenarios/bl_stale_solver_kill.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A SOLVER LEFT RUNNING BY A SESSION THAT WENT AWAY CAN BE STOPPED FROM
# ANOTHER PROJECT, and the way to stop it shows up there.
#
# An artist starts a run, quits Blender without stopping it, and later opens
# another project. The server is still running the first project's solver,
# so it stays on that project: it refuses requests for the new one, and it
# will not start a second solver beside the first. Without a way out the
# artist is stuck behind a run they may not know exists. The way out is the
# Stop Other Solvers button: the server counts the solvers that are not the
# connected project's (``other_solvers`` in every status response, and in
# the refusal), the panel draws the count and the button while it is not
# zero, and the request ends them, the run the server still tracks included.
#
# It must never reach the connected project's own run, which is why the
# count is per project: while a project's own solver runs, that solver is
# not among the others.
#
# The run here is the first project's real solve, long enough to still be
# going when the second project connects. Assertions:
# While the server is on the first project, the second one's panel says so:
# its status is Server Busy with Another Project, naming the project and what
# the server does for it, instead of a solver state the server does not hold
# for this project, and no command is offered. The count, the busy status
# and their leaving the panel all follow the server without anyone pressing
# Update Stat, since the add-on keeps asking while either is up.
#
# The same run also shows a launch in its stages. Pressing Run does not put
# the solver in its stepping loop: the program loads, sets the scene up in
# its initialize(), and only then steps. The status says which (Loading
# Solver, Initializing, Simulation Running), in that order, and neither the
# status nor the server's progress text says frames are running before the
# solver reports it is past initialize().
#
#   A. no_option_without_another_solver -- connected and idle with nothing
#      running, the count is 0 and the button is not offered.
#   B. own_run_is_not_counted -- while this project's run is going, the
#      count stays 0, so the button cannot stop it.
#   B2. launch_stages_in_order -- from Run to the first frame the status
#      only moves forward through Loading Solver, Initializing, Simulation
#      Running, and nothing says frames are running before the solver is
#      initialized.
#   C. option_shows_for_another_projects_run -- connected as the second
#      project while the first one's run goes on, the status is Server Busy
#      with Another Project naming the first project and its run, Run is
#      not offered, the count is 1 or more with the first project named,
#      the button is offered, and get_remote_status reports the same over
#      MCP. Nothing asks for a status by hand.
#   D. stopping_other_solvers_frees_the_server -- pressing the button clears
#      the busy status and the count, again with no status asked by hand,
#      and the server now answers for the second project.
#   E. the_stale_run_has_ended -- reconnected as the first project, its run
#      is no longer running and no other solver is counted.

from __future__ import annotations

from . import _chain_lib as cl
from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND: the stale solver is a real solve of the first
# project, launched by the real server.
BACKENDS = ("real",)

PROJECT = "stale_solver_kill"
OTHER_PROJECT = "stale_solver_kill_other"
MESH = "StaleSolverMesh"
# Frames of the first project's run. It only has to outlast the switch to
# the second project (a few seconds); it is stopped long before it ends.
FRAMES = 100000

_DRIVER_TEMPLATE = r"""
import json

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "<<PROJECT>>"
OTHER_PROJECT = "<<OTHER_PROJECT>>"


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="<<MESH>>")
    dh.save_blend(PROBE_DIR, PROJECT + ".blend")
    root = dh.configure_state(project_name=PROJECT, frame_count=<<FRAMES>>)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    pin = cloth.create_pin(plane.name, "AllPin")
    pin.move_by(delta=(0.1, 0.0, 0.0), frame_start=1, frame_end=8,
                transition="LINEAR")
    h = ChainHarness(dh, plane, root, LOCAL_PATH, SERVER_PORT)
    ops = __import__(pkg + ".ui.solver_control_ops",
                     fromlist=["SOLVER_OT_KillOtherSolvers"])
    Kill = ops.SOLVER_OT_KillOtherSolvers
    mcp_conn = __import__(pkg + ".mcp.handlers.connection",
                          fromlist=["get_remote_status"])
    engine = dh.facade.engine

    def snapshot():
        s = engine.state
        return {
            "count": Kill.count(), "offered": bool(Kill.poll(bpy.context)),
            "solver": s.solver.name, "activity": s.activity.name,
            "frame": s.frame, "server_error": s.server_error,
            "status": dh.com.info.status.value,
            "busy_project": s.busy_project, "busy_with": s.busy_with,
            "other_projects": list(s.other_solver_projects),
            "can_operate": s.can_operate,
            "root": str(dh.com.response.get("root", "")),
        }

    def pump(predicate, timeout, refresh=False):
        # Tick the engine until predicate(state) holds. `refresh` also asks
        # for a status the way Update Stat does, for the steps that do not
        # rely on the add-on asking by itself.
        deadline = time.time() + timeout
        while time.time() < deadline:
            if refresh and not dh.com.busy():
                dh.com.query(message="rig: status")
            engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate(engine.state):
                return True
            time.sleep(0.1)
        return False

    def switch_to(project):
        dh.com.disconnect()
        pump(lambda s: s.phase.name == "OFFLINE", 10.0)
        root.state.project_name = project
        dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                   project_name=project)

    step_connect(h)
    step_transfer(h)

    # A. Nothing runs: no count, no button.
    pump(lambda s: False, 1.0, refresh=True)
    a = snapshot()
    record("A_no_option_without_another_solver",
           a["count"] == 0 and not a["offered"], a)

    # B. This project's own run is not one of the others. A Run is refused
    # while a request is in flight, and the status query the pump above sent
    # last can still be: under load it is still unanswered when the pump ends,
    # and the refusal returns False and says nothing else. Wait for it, and
    # fail the scenario at once on a Run that is not taken up, instead of
    # waiting out the minutes a run that never started would be waited for.
    pump(lambda s: not dh.com.busy(), 30.0)
    dh.taken_up(dh.com.run(), "Run")
    # Sample the launch closely: what the status says against what the
    # server reports of the solver.
    ORDER = ["Loading Solver...", "Initializing...", "Simulation Running..."]
    stages, early, backwards = [], [], []
    reached = False
    t0 = time.time()
    while time.time() - t0 < 240.0:
        engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = engine.state
        status = dh.com.info.status.value
        resp = dh.com.response
        if status in ORDER:
            if not stages or stages[-1] != status:
                if stages and ORDER.index(status) < ORDER.index(stages[-1]):
                    backwards.append([stages[-1], status])
                stages.append(status)
        said_running = ("Simulation Running" in status
                        or "Simulation Running" in (dh.com.message or ""))
        if said_running and s.solver.name == "STARTING":
            early.append([status, dh.com.message])
        if (resp.get("status") == "BUSY" and not resp.get("initialized")
                and "Simulation Running" in str(resp.get("info", ""))):
            early.append(["response", resp.get("info")])
        if s.solver.name == "RUNNING" and s.frame >= 1:
            reached = True
            break
        time.sleep(0.01)
    record("B2_launch_stages_in_order",
           bool(stages) and stages[0] != "Simulation Running..."
           and stages[-1] == "Simulation Running..."
           and not early and not backwards,
           {"stages": stages, "early": early[:5], "backwards": backwards})
    if not reached:
        raise RuntimeError("the run never reached RUNNING with a frame: "
                           + json.dumps(snapshot()))
    running = True
    pump(lambda s: False, 2.0)
    b = snapshot()
    b["running"] = running
    record("B_own_run_is_not_counted",
           running and b["solver"] == "RUNNING" and b["count"] == 0
           and not b["offered"], b)

    # C. The session goes away with its run going; another project connects.
    switch_to(OTHER_PROJECT)
    shown = pump(lambda s: Kill.count() >= 1 and s.busy_project == PROJECT, 30.0)
    pump(lambda s: not dh.com.busy(), 10.0)
    c = snapshot()
    mcp_status = mcp_conn.get_remote_status({})
    c["mcp"] = {k: mcp_status.get(k) for k in (
        "other_solvers", "other_solver_projects", "busy_project", "busy_with",
        "current_status")}
    record("C_option_shows_for_another_projects_run",
           shown and c["offered"]
           and c["status"] == "Server Busy with Another Project"
           and c["busy_project"] == PROJECT and c["busy_with"] == "run"
           and not c["can_operate"] and c["solver"] == "NO_DATA"
           and PROJECT in c["other_projects"]
           and c["mcp"]["other_solvers"] == c["count"]
           and c["mcp"]["busy_project"] == PROJECT
           and c["mcp"]["current_status"] == c["status"], c)

    # D. The button ends it, and the server answers for this project. It is
    # offered once the status query above has been answered.
    pump(lambda s: Kill.poll(bpy.context), 10.0)
    pressed = bpy.ops.solver.kill_other_solvers("EXEC_DEFAULT")
    freed = pump(
        lambda s: s.activity.name == "IDLE" and not s.server_error
        and not s.busy_project and Kill.count() == 0
        and str(dh.com.response.get("root", "")).rstrip("/\\").endswith(OTHER_PROJECT),
        30.0)
    # The count stays down on a fresh status, once the stopped solver is gone.
    settled = pump(lambda s: s.activity.name == "IDLE" and Kill.count() == 0,
                   30.0, refresh=True)
    d = snapshot()
    d.update(pressed=sorted(pressed), freed=freed, settled=settled)
    record("D_stopping_other_solvers_frees_the_server",
           freed and settled and not d["offered"]
           and d["status"] != "Server Busy with Another Project", d)

    # E. The first project's run is over.
    switch_to(PROJECT)
    ended = pump(lambda s: s.activity.name == "IDLE"
                 and s.solver.name in ("READY", "RESUMABLE"), 60.0, refresh=True)
    e = snapshot()
    record("E_the_stale_run_has_ended",
           ended and e["count"] == 0 and not e["server_error"], e)
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    from . import REPO_ROOT_POSIX

    body = _DRIVER_TEMPLATE
    for key, value in (
        ("LOCAL_PATH", REPO_ROOT_POSIX),
        ("SERVER_PORT", str(ctx.server_port)),
        ("OTHER_PROJECT", OTHER_PROJECT),
        ("PROJECT", PROJECT),
        ("MESH", MESH),
        ("FRAMES", str(FRAMES)),
    ):
        body = body.replace(f"<<{key}>>", value)
    return dl.DRIVER_LIB + cl.CHAIN_LIB + body


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
