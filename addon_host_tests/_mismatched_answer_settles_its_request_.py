# File: _mismatched_answer_settles_its_request_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The answer of a server of another protocol version stops it, and was
# also the answer to a Run, Resume or Build. Left unsettled, the start's
# guard stayed up through the restart and discarded every later poll: the
# add-on sat at STARTING, Run and Build refused, nothing to Abort, and only a
# Disconnect cleared it.

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")
P = load_addon_module("core.protocol")


def _online():
    return S.AppState(
        phase=S.Phase.ONLINE, server=S.Server.RUNNING, solver=S.Solver.READY,
        remote_root="/r", known_run_id="A", known_upload_id="u",
        server_upload_id="u",
    )


def test_a_mismatched_answer_to_a_start_settles_the_start():
    state, _ = T.transition(_online(), E.RunRequested(fetched=None))
    assert state.solver == S.Solver.STARTING and state.starting_poll_guard > 0
    state, effects = T.transition(state, E.ServerPolled(
        response={"protocol_version": "999", "upload_id": "u"}, answers_start=True))
    assert state.server == S.Server.STOPPING
    assert any(type(e).__name__ == "DoStopServer" for e in effects)
    assert state.starting_poll_guard == 0
    assert state.solver != S.Solver.STARTING


def test_a_mismatched_answer_that_answers_nothing_only_stops_the_server():
    state, effects = T.transition(_online(), E.ServerPolled(
        response={"protocol_version": "999", "upload_id": "u"}))
    assert state.server == S.Server.STOPPING and state.version_ok is False
    assert [type(e).__name__ for e in effects].count("DoStopServer") == 1
