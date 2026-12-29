# File: scenarios/bl_reload_failure_leaves_no_restart_record.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A reload that stops before the add-on is disabled leaves no record of which
# servers to start again.
#
# The reload's disable phase wrote that record first and closed the runner's
# connection after. A connection that would not close stopped the reload with
# the add-on still enabled, and the record stayed in the process. The next
# time the add-on was enabled (File > Preferences, or a reload that failed in
# its own way) it read the record and started the MCP and debug servers the
# artist had stopped since.
#
#   A. failed_close_leaves_no_record: the runner's close raises; the phase
#      raises it, and no restart record is left.
#   B. a_stale_record_is_not_taken_by_the_next_enable: with MCP stopped after
#      that failed reload, the record that an enable would read is absent, so
#      no server is started (the old code held mcp=True).
#   C. a_reload_that_proceeds_still_saves_the_record: the record written for a
#      running server is still written (the save moved after the close).
#
# No server, no solver.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import traceback
import bpy
result.setdefault("errors", [])
result.setdefault("checks", {})


def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    reload_mod = imp(".core.reload_server")
    mcp = imp(".mcp.mcp_server")
    key = reload_mod._RESTART_STATE_KEY
    ns = bpy.app.driver_namespace
    ns.pop(key, None)

    port = mcp_alloc_free_port()
    mcp.start_mcp_server(port)
    server = reload_mod.ReloadServer(port + 1)
    original = facade.runner.close_for_reload

    def refuse_to_close():
        raise RuntimeError("backend would not close")

    facade.runner.close_for_reload = refuse_to_close
    raised = ""
    try:
        server._reload_phase1_disable()
    except RuntimeError as exc:
        raised = str(exc)
    finally:
        facade.runner.close_for_reload = original
    check("A_failed_close_leaves_no_record",
          raised == "backend would not close" and key not in ns,
          {"raised": raised, "record": ns.get(key)})

    mcp.stop_mcp_server()
    check("B_a_stale_record_is_not_taken_by_the_next_enable",
          reload_mod.get_restart_server_state() is None
          and not mcp.is_mcp_running(),
          {"running": mcp.is_mcp_running()})

    mcp.start_mcp_server(port)
    reload_mod._save_server_state_before_reload()
    saved = ns.pop(key, None)
    check("C_a_reload_that_proceeds_still_saves_the_record",
          bool(saved) and saved.get("mcp") is True
          and saved.get("mcp_port") == port,
          {"record": saved})
    mcp.stop_mcp_server()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    from . import _mcp_lib

    return _mcp_lib.MCP_LIB + _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
