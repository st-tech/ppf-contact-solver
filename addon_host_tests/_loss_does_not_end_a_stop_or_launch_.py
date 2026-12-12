# File: _loss_does_not_end_a_stop_or_launch_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A stop or a launch is settled by its own report, never by a poll: a loss read
# while the Stop was running ended STOPPING, the stop's report was then ignored
# by its guard (its error and the crash kind stayed), and Start Server was
# offered while the kill still ran.

from dataclasses import replace

import pytest

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")


def online(server):
    state = S.AppState(phase=S.Phase.ONLINE, server=server, remote_root="/r")
    return state


@pytest.mark.parametrize("server", [S.Server.STOPPING, S.Server.LAUNCHING])
def test_a_loss_leaves_a_stop_or_launch_to_its_own_report(server):
    state, _ = T.transition(online(server), E.ServerLost())
    assert state.server == server


def test_the_stop_report_after_a_loss_still_clears_the_errors():
    state = replace(online(S.Server.STOPPING), server_error="old", crash_kind="x")
    state, _ = T.transition(state, E.ServerLost())
    state, _ = T.transition(state, E.ServerStopped())
    assert state.server == S.Server.UNKNOWN
    assert state.server_error == "" and state.crash_kind == ""


def test_a_loss_with_the_server_running_still_ends_it():
    state, _ = T.transition(online(S.Server.RUNNING), E.ServerLost())
    assert state.server == S.Server.UNKNOWN
