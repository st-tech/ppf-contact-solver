# File: scenarios/bl_reload_closes_the_connection.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A developer reload drops the add-on's modules, its runner with them, and
# the next runner starts offline. The connection the dropped runner held was
# left open for the life of Blender.
#
#   A. reload_closes_the_backend: close_for_reload closes the backend,
#      leaves the runner with none, and forgets the host's lists.
#   B. nothing_to_close_is_no_error: a runner with no backend closes nothing.
#   C. reload_closes_before_the_purge: the reload's disable phase closes the
#      connection before it removes the modules.
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import inspect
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
    reload_server = imp(".core.reload_server")
    runner = facade.runner
    closed = []

    class _Held:
        backend_type = "ssh"

        def disconnect(self):
            closed.append(True)

    saved = runner._backend
    try:
        runner._backend = _Held()
        builds.load_builds([], "/tmp/rig-held")
        gen = runner._conn_gen
        runner.close_for_reload()
        check("A_reload_closes_the_backend",
              closed == [True] and runner._backend is None
              and runner._conn_gen == gen + 1 and not builds.has_probed(),
              {"closed": closed, "backend": repr(runner._backend),
               "listed": builds.has_probed()})
        runner.close_for_reload()
        check("B_nothing_to_close_is_no_error", closed == [True], {"closed": closed})
    finally:
        runner._backend = saved
        runner.restart()

    src = inspect.getsource(reload_server.ReloadServer._reload_phase1_disable)
    at_close = src.find("close_for_reload()")
    at_purge = src.find("del sys.modules")
    check("C_reload_closes_before_the_purge",
          0 <= at_close < at_purge, {"close": at_close, "purge": at_purge})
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
