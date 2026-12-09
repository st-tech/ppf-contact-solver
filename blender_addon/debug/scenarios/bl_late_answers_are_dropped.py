# File: scenarios/bl_late_answers_are_dropped.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An answer is credited only to what it answered.
#
# Background: the build listing of a cancelled connection came back late and
# replaced the next connection's. Stop Server said "stopped" when the kill
# could not inspect the host. Compile and Check asked while another check was
# running returned that other script's verdict.
#
#   A. late_probe_writes_nothing.
#   B. failed_kill_is_not_a_stop: and a clean one still is.
#   C. second_check_is_refused.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    builds = imp(".core.remote_builds")
    kill = imp(".core.server_kill")
    ff = imp(".core.force_field")
    runner = facade.runner

    class _Next:
        pass

    class _Old:
        backend_type = "ssh"
        current_directory = "/tmp/rig-old"

        def exec_command(self, command, shell=False, timeout=None):
            # The connection moves on while this one's listing is out.
            runner._backend = _Next()
            runner._conn_gen += 1
            builds.load_builds([], "/tmp/rig-next")
            return {"exit_code": 1, "stdout": [], "stderr": ["rig: closed"]}

    saved = runner._backend, runner.last_kill_report, runner._report
    try:
        runner._backend = old = _Old()
        runner._probe_solver_host_builds(old)
        check("A_late_probe_writes_nothing",
              not builds.probe_error() and builds.probed_root() == "/tmp/rig-next",
              {"error": builds.probe_error(), "root": builds.probed_root()})

        reported = []
        runner._report = lambda event, *a, **k: reported.append(event)
        runner.last_kill_report = kill.KillReport(
            where="the solver host", port=9090, error="rig: link down", checked=False)
        failed = runner._report_failed_kill()
        runner.last_kill_report = kill.KillReport(
            where="the solver host", port=9090, killed=(1,))
        clean = runner._report_failed_kill()
        check("B_failed_kill_is_not_a_stop",
              failed and not clean and len(reported) == 1
              and "link down" in reported[0].error,
              {"failed": failed, "clean": clean, "reported": [str(e) for e in reported]})
    finally:
        runner._backend, runner.last_kill_report, runner._report = saved
        builds.forget_builds()

    with ff._check_lock:
        before = dict(ff._check_state)
        ff._check_state.update(running=True, text="first")
    try:
        try:
            ff.request_check(None, "x = 1", "second")
            refused = ""
        except RuntimeError as e:
            refused = str(e)
    finally:
        with ff._check_lock:
            ff._check_state.clear()
            ff._check_state.update(before)
    check("C_second_check_is_refused", "first" in refused, {"refused": refused})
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
