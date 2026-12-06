# File: scenarios/bl_start_refusal_shown.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel and MCP show why the server took up no run for the latest Run or
# Resume, for as long as the add-on keeps the reason.
#
# Background: a start the server does not take up is answered with the reason
# as the answer's error, which the next answer replaces. The add-on keeps the
# reason apart (``AppState.start_refusal``); the panel and get_remote_status
# read it from there.
#
#   A. panel_shows_kept_refusal: with the reason kept and the server's error
#      moved on, the panel draws "Start refused: <reason>".
#   B. panel_draws_refusal_once: while the server's error is the same text,
#      the panel draws it once, as the server's error.
#   C. mcp_status_reports_refusal: get_remote_status gives the reason as
#      ``start_refusal``, null when there is none, and the MCP failure detail
#      names it.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
from dataclasses import replace
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    facade = __import__(pkg + ".core.facade", fromlist=["engine"])
    stm = __import__(pkg + ".core.state", fromlist=["AppState"])
    main_panel = __import__(pkg + ".ui.main_panel",
                            fromlist=["MAIN_PT_RemotePanel"])
    conn_tools = __import__(pkg + ".mcp.handlers.connection",
                            fromlist=["get_remote_status"])
    sim_tools = __import__(pkg + ".mcp.handlers.simulation",
                           fromlist=["_status_detail"])
    engine = facade.engine
    REASON = "no saved state to resume from"

    class _AnyLayout:
        def __init__(self, labels):
            self.__dict__["labels"] = labels

        def label(self, text="", **_):
            self.labels.append(text)
            return self

        def __getattr__(self, name):
            return lambda *a, **k: self

        def __setattr__(self, name, value):
            pass

    class _PanelSelf:
        def __init__(self, layout):
            self.layout = layout

    def labels_for(**fields):
        with engine._lock:
            engine._state = replace(stm.AppState(), **fields)
        labels = []
        main_panel.MAIN_PT_RemotePanel.draw(
            _PanelSelf(_AnyLayout(labels)), bpy.context)
        return labels

    saved_state = engine._state
    try:
        kept = labels_for(start_refusal=REASON)
        same = labels_for(start_refusal=REASON, server_error=REASON)
        refused_line = "Start refused: " + REASON
        remote_line = "Remote: " + REASON
        result["checks"]["A_panel_shows_kept_refusal"] = {
            "ok": refused_line in kept and remote_line not in kept,
            "details": {"labels": [t for t in kept if REASON in t]},
        }
        result["checks"]["B_panel_draws_refusal_once"] = {
            "ok": [t for t in same if REASON in t] == [remote_line],
            "details": {"labels": [t for t in same if REASON in t]},
        }

        with engine._lock:
            engine._state = replace(stm.AppState(), start_refusal=REASON)
        # The tool answers only while connected; its body is what reads the
        # state.
        status = conn_tools.get_remote_status._original_func()
        detail = sim_tools._status_detail()
        with engine._lock:
            engine._state = stm.AppState()
        cleared = conn_tools.get_remote_status._original_func()
        result["checks"]["C_mcp_status_reports_refusal"] = {
            "ok": status.get("start_refusal") == REASON
            and "start_refused=" + REASON in detail
            and "start_refusal" in cleared
            and cleared.get("start_refusal") is None,
            "details": {"status": status.get("start_refusal"),
                        "detail": detail,
                        "cleared": cleared.get("start_refusal", "absent")},
        }
    finally:
        with engine._lock:
            engine._state = saved_state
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
