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
#   D. refresh_keeps_the_answer: while a Refresh asks again, the earlier GPU
#      list and build listing stay, so a GPU index the host lacks is still
#      refused; the new answer replaces them.
#   E. unlisted_host_refuses_by_cause: with no listing yet, Start Server's
#      resolver says so rather than "no solver"; after a failed listing it
#      gives the failure, and list_solver_builds gives the same.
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

    saved = runner._backend, runner._report
    try:
        runner._backend = old = _Old()
        runner._probe_solver_host_builds(old)
        check("A_late_probe_writes_nothing",
              not builds.probe_error() and builds.probed_root() == "/tmp/rig-next",
              {"error": builds.probe_error(), "root": builds.probed_root()})

        reported = []
        runner._report = lambda event, *a, **k: reported.append(event)
        failed = runner._report_failed_kill(kill.KillReport(
            where="the solver host", port=9090, error="rig: link down", checked=False))
        clean = runner._report_failed_kill(kill.KillReport(
            where="the solver host", port=9090, killed=(1,)))
        check("B_failed_kill_is_not_a_stop",
              failed and not clean and len(reported) == 1
              and "link down" in reported[0].error,
              {"failed": failed, "clean": clean, "reported": [str(e) for e in reported]})
    finally:
        runner._backend, runner._report = saved
        builds.forget_builds()

    gpu = imp(".core.gpu_devices")
    ONE = "0, GPU-aaaa, Rig Card A"
    TWO = "0, GPU-aaaa, Rig Card A\n1, GPU-bbbb, Rig Card B"
    seen = {}

    class _Refreshing:
        backend_type = "ssh"
        current_directory = "/tmp/rig-root"

        def exec_command(self, command, shell=False, timeout=None):
            if "nvidia-smi" in str(command):
                seen["gpus"] = [d.index for d in gpu.cached_gpu_devices()]
                try:
                    gpu.validate_selection(5)
                    seen["gpu5"] = "accepted"
                except ValueError as e:
                    seen["gpu5"] = str(e)
                return {"exit_code": 0, "stdout": TWO.split("\n"), "stderr": []}
            seen["builds"] = dict(builds.cached_builds())
            return {"exit_code": 1, "stdout": [], "stderr": ["rig: refused"]}

    saved = runner._backend
    try:
        gpu.load_devices(ONE)
        builds.load_builds([], "/tmp/rig-root")
        runner._backend = host = _Refreshing()
        runner._probe_solver_host_gpus(host)
        gpus_after = [d.index for d in gpu.cached_gpu_devices()]
        builds.load_builds([], "/tmp/rig-root")
        listed_before = builds.has_probed()
        runner._probe_solver_host_builds(host)
        check("D_refresh_keeps_the_answer",
              seen.get("gpus") == [0] and "not present" in seen.get("gpu5", "")
              and gpus_after == [0, 1] and listed_before
              and "rig: refused" in builds.probe_error(),
              {"seen": seen, "after": gpus_after, "error": builds.probe_error()})

        builds.forget_builds()
        try:
            runner._remote_server_binary("/tmp/rig-root", "GPU")
            unlisted = "accepted"
        except FileNotFoundError as e:
            unlisted = str(e)
        builds.record_probe_failure("rig: listing failed")
        try:
            runner._remote_server_binary("/tmp/rig-root", "GPU")
            failed = "accepted"
        except FileNotFoundError as e:
            failed = str(e)
        check("E_unlisted_host_refuses_by_cause",
              "not been listed" in unlisted and failed == "rig: listing failed",
              {"unlisted": unlisted, "failed": failed})
    finally:
        runner._backend = saved
        builds.forget_builds()
        gpu.forget_devices()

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
