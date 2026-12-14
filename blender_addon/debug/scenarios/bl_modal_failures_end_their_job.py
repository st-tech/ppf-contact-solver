# File: scenarios/bl_modal_failures_end_their_job.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A modal that raised ends its job, and a refusal names the cause that holds.
#
# Background: Blender drops a modal operator that raised without calling its
# cancel(). Bake Animation ran its finalize (and the abort of a stop) outside
# the try that ends the job, so a raise there left the job flag set and
# greyed every action out. Local Git Pull kept "running" in the outcome
# get_debug_operation_results reports. clear_local_animation, whose button
# never looks at the server, named a disconnected add-on as why it was
# greyed when the scene held no solved animation.
#
#   A. clear_cause_is_the_buttons_own: with nothing connected and no solved
#      animation, clear_local_animation names the missing animation, and
#      run_simulation still names the missing connection.
#   B. bake_finalize_raise_ends_the_job: a finalize that raised leaves no
#      bake running and an ERROR outcome naming it.
#   C. bake_abort_raise_ends_the_job: the same for the abort of a stop.
#   D. bake_clean_finish_is_unchanged: a finalize that returns ends the job
#      with the INFO outcome and FINISHED.
#   E. git_pull_failure_ends_running: Local Git Pull's failure hook ends the
#      "running" outcome with the failure as its error.
#   F. force_field_check_failure_ends_the_check: the check's failure hook
#      ends a check still marked running, and still reports it.
#   G. git_pull_failure_kills_a_live_git / force_field_check_timeout_ends_the_check
#      / fetch_failure_is_the_outcome: Local Git Pull's failure hook kills a
#      git that is still running and leaves one that exited; the check's
#      timeout hook ends a check still marked running; Fetch All's failure
#      hook records the ERROR outcome get_fetch_status reads and the
#      connection's error.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import tempfile
import traceback
import types

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    rid = [900]

    def call(name, args=None):
        rid[0] += 1
        payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=rid[0])
        return payload

    # A. the cause named is the button's own.
    cleared = call("clear_local_animation")
    started = call("run_simulation")
    mcp_check(result, "A_clear_cause_is_the_buttons_own",
              cleared.get("status") == "error"
              and "no solved animation" in cleared.get("message", "")
              and "not connected" not in cleared.get("message", "")
              and started.get("status") == "error"
              and "not connected" in started.get("message", ""),
              {"clear": cleared, "run": started})
    mcp_mod.stop_mcp_server()

    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["_"])
    jobs = __import__(pkg + ".ui.dynamics.job_outcomes", fromlist=["_"])

    class FakeBake(bake._ModalBakeBase):
        def __init__(self):
            self.sent = []
            self._timer = None

        def report(self, level, text):
            self.sent.append((tuple(level), text))

    event = types.SimpleNamespace(type="TIMER")
    real = (bake._tick_job, bake._finalize_steps, bake._abort_job)

    def run_modal(tick, finalize, abort, aborted):
        bake._reset_job()
        jobs.clear_outcome(jobs.BAKE)
        bake._bake_job["active"] = True
        bake._bake_job["aborted"] = aborted
        bake._tick_job, bake._finalize_steps, bake._abort_job = tick, finalize, abort
        op = FakeBake()
        try:
            out = op.modal(bpy.context, event)
            raised = None
        except Exception as exc:
            out, raised = None, "%s: %s" % (type(exc).__name__, exc)
        finally:
            bake._tick_job, bake._finalize_steps, bake._abort_job = real
        outcome = jobs.outcomes_on("").get(jobs.BAKE)
        running = bake.is_bake_running()
        bake._reset_job()
        return out, raised, running, outcome

    def boom(*_a):
        raise RuntimeError("injected failure")

    # B. the finalize raises, between two objects.
    def finalize_boom(*_args):
        yield
        boom()

    def finalize_nothing(*_args):
        yield
        return (0, 0)

    out, raised, running, outcome = run_modal(
        lambda: False, finalize_boom, real[2], False)
    mcp_check(result, "B_bake_finalize_raise_ends_the_job",
              raised is None and out == {"CANCELLED"} and not running
              and (outcome or {}).get("level") == "ERROR"
              and "injected failure" in (outcome or {}).get("message", ""),
              {"out": str(out), "raised": raised, "running": running,
               "outcome": outcome})

    # C. the abort of a stop raises.
    out, raised, running, outcome = run_modal(
        lambda: False, real[1], boom, True)
    mcp_check(result, "C_bake_abort_raise_ends_the_job",
              raised is None and out == {"CANCELLED"} and not running
              and (outcome or {}).get("level") == "ERROR"
              and "injected failure" in (outcome or {}).get("message", ""),
              {"out": str(out), "raised": raised, "running": running,
               "outcome": outcome})

    # D. a clean finish is as it was.
    out, raised, running, outcome = run_modal(
        lambda: False, finalize_nothing, real[2], False)
    mcp_check(result, "D_bake_clean_finish_is_unchanged",
              raised is None and out == {"FINISHED"} and not running
              and (outcome or {}).get("level") == "INFO",
              {"out": str(out), "raised": raised, "running": running,
               "outcome": outcome})

    # E. Local Git Pull's failure hook.
    debug_ops = __import__(pkg + ".ui.debug_ops", fromlist=["_"])

    class FakeProc:
        def poll(self):
            return 0

    class Pull:
        _process = FakeProc()
        _stderr = tempfile.TemporaryFile()
        sent = []

        def report(self, level, text):
            type(self).sent.append(text)

    debug_ops.debug_results["local_git_pull"] = {
        "running": True, "exit_code": None, "error": ""}
    debug_ops.DEBUG_OT_GitPullLocal.on_failure(Pull(), bpy.context, "injected pull")
    ended = debug_ops.debug_results["local_git_pull"]
    mcp_check(result, "E_git_pull_failure_ends_running",
              ended.get("running") is False and ended.get("error") == "injected pull"
              and Pull._process is None and "injected pull" in Pull.sent,
              {"results": ended, "sent": Pull.sent})
    debug_ops.debug_results["local_git_pull"] = None

    # F. the force field check's failure hook.
    ff = __import__(pkg + ".core.force_field", fromlist=["_"])
    ff_ops = __import__(pkg + ".ui.dynamics.force_field_ops", fromlist=["_"])
    with ff._check_lock:
        ff._check_state["running"] = True

    class Check:
        def report(self, level, text):
            pass

    ff_ops.SOLVER_OT_ForceFieldCheck.on_failure(Check(), bpy.context, "injected check")
    after = ff.check_state()
    mcp_check(result, "F_force_field_check_failure_ends_the_check",
              after["running"] is False
              and "injected check" in (after["result"] or {}).get("error", ""),
              {"state": {k: after[k] for k in ("running", "result")}})

    # F2. the base hook still runs: the failure is reported and kept.
    sent_check = []

    class Check2:
        def report(self, level, text):
            sent_check.append(text)

    with ff._check_lock:
        ff._check_state["running"] = True
    ff_ops.SOLVER_OT_ForceFieldCheck.on_failure(Check2(), bpy.context, "injected again")
    mcp_check(result, "F2_force_field_check_failure_is_reported",
              "injected again" in sent_check and not ff.check_state()["running"],
              {"sent": sent_check})

    # G1. a git still running is killed; one that exited is left alone.
    def pull_with(poll_value):
        class Proc:
            killed = []
            waited = []

            def poll(self):
                return poll_value

            def kill(self):
                Proc.killed.append(1)

            def wait(self):
                Proc.waited.append(1)

        class P:
            _process = Proc()
            _stderr = tempfile.TemporaryFile()

            def report(self, level, text):
                pass

        debug_ops.debug_results["local_git_pull"] = {
            "running": True, "exit_code": None, "error": ""}
        debug_ops.DEBUG_OT_GitPullLocal.on_failure(P(), bpy.context, "boom")
        return Proc.killed, Proc.waited, P._process, P._stderr.closed

    live = pull_with(None)
    gone = pull_with(0)
    mcp_check(result, "G1_git_pull_failure_kills_a_live_git",
              live == ([1], [1], None, True) and gone == ([], [], None, True),
              {"live": str(live), "gone": str(gone)})
    debug_ops.debug_results["local_git_pull"] = None

    # G2. the check's timeout ends a check still marked running.
    reports2 = []

    # The class is an operator Python cannot instantiate, so its hook is
    # rebuilt over a plain class whose base answers as AsyncOperator does.
    class TimedBase:
        def on_timeout(self, context):
            reports2.append("base")

    class Timed(TimedBase):
        pass

    hook = ff_ops.SOLVER_OT_ForceFieldCheck.on_timeout
    rebuilt = types.FunctionType(
        hook.__code__, hook.__globals__, hook.__name__, hook.__defaults__,
        (types.CellType(Timed),))
    with ff._check_lock:
        ff._check_state["running"] = True
    rebuilt(Timed(), bpy.context)
    state2 = ff.check_state()
    mcp_check(result, "G2_force_field_check_timeout_ends_the_check",
              state2["running"] is False
              and "did not answer" in (state2["result"] or {}).get("error", "")
              and reports2 == ["base"],
              {"result": state2["result"], "reports": reports2})

    # G3. Fetch All's failure hook records the outcome and the error.
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["_"])
    facade = __import__(pkg + ".core.facade", fromlist=["_"])
    sent_fetch = []

    class Fetch:
        def report(self, level, text):
            sent_fetch.append((tuple(level), text))

    jobs.clear_outcome(jobs.FETCH)
    solver_ui.SOLVER_OT_FetchData.on_failure(Fetch(), bpy.context, "injected fetch")
    # The error is an event, read by get_latest_error once the engine drains it.
    queued = [e for e in facade.engine.recent_events
              if e[1] == "LocalError" and "injected fetch" in e[2]]
    outcome3 = jobs.outcomes_on("").get(jobs.FETCH)
    mcp_check(result, "G3_fetch_failure_is_the_outcome",
              (outcome3 or {}).get("level") == "ERROR"
              and (outcome3 or {}).get("message") == "injected fetch"
              and len(queued) == 1
              and sent_fetch == [(("ERROR",), "injected fetch")],
              {"outcome": outcome3, "queued": str(queued),
               "sent": sent_fetch})
    jobs.clear_outcome(jobs.FETCH)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_clear_cause_is_the_buttons_own",
                 "B_bake_finalize_raise_ends_the_job",
                 "C_bake_abort_raise_ends_the_job",
                 "D_bake_clean_finish_is_unchanged",
                 "E_git_pull_failure_ends_running",
                 "F_force_field_check_failure_ends_the_check",
                 "F2_force_field_check_failure_is_reported",
                 "G1_git_pull_failure_kills_a_live_git",
                 "G2_force_field_check_timeout_ends_the_check",
                 "G3_fetch_failure_is_the_outcome"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
