# File: addon_host_tests/_idle_stop_in_force_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The ping-versus-idle-stop warning judges the idle stop the connected server
# reports, not only the add-on's setting: a server started elsewhere stops
# after its own time. A malformed report is refused, not read as the setting.

from __future__ import annotations

import os

import pytest

from conftest import load_addon_module

_ADDON = os.path.join(os.path.dirname(__file__), "..", "blender_addon")


def _f():
    return load_addon_module("core.connection").idle_stop_in_force


@pytest.mark.parametrize("setting, response, want", [
    (600, {}, 600),                      # not connected: the setting
    (0, {}, 0),                          # setting 0 (never) is kept
    (0, {"idle_timeout_s": 60}, 60),     # the server's own stop wins
    (600, {"idle_timeout_s": 0}, 0),     # a server that never stops
    (600, {"status": "READY"}, 600),     # an answer without the field
])
def test_accepts(setting, response, want):
    assert _f()(setting, response, server_running=True) == want


# The last answer outlives its server (it crashed or stopped itself): with no
# server running, the next is started with the setting, which is what counts.
@pytest.mark.parametrize("response", [{"idle_timeout_s": 600}, {"idle_timeout_s": 0},
                                      {"idle_timeout_s": "garbled"}, {}])
def test_a_gone_servers_stop_is_not_judged(response):
    assert _f()(30, response, server_running=False) == 30


@pytest.mark.parametrize("reported", [None, "60", 60.5, True, []])
def test_refuses_a_malformed_report(reported):
    with pytest.raises(ValueError, match="idle_timeout_s"):
        _f()(600, {"idle_timeout_s": reported}, server_running=True)


def test_every_warning_judges_the_stop_in_force():
    """Panel and MCP warnings go through idle_stop_in_force; only Start
    Server, which launches with the setting, judges the setting itself."""
    for rel in ("ui/main_panel.py", "mcp/handlers/connection.py"):
        src = open(os.path.join(_ADDON, rel), encoding="utf-8").read()
        assert "idle_stop_in_force(" in src, rel
        assert "server_running=" in src, rel
        assert "ping_outlasts_idle_stop(props.server_idle_timeout" not in src, rel
