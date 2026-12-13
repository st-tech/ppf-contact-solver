# File: _crashed_run_fetches_its_last_frames_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run that ended (READY or RESUMABLE after a run) fetched the frames it had
# written after the last live fetch. One that ended in a crash did not: the
# panel said the run was over and the animation stopped short of its frames.

from dataclasses import replace

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")
P = load_addon_module("core.protocol")


def _state(solver):
    return S.AppState(
        phase=S.Phase.ONLINE, server=S.Server.RUNNING, solver=solver,
        remote_root="/r", known_run_id="A", known_upload_id="u",
        server_upload_id="u",
    )


def _answer(**kw):
    d = dict(protocol_version=P.PROTOCOL_VERSION, upload_id="u", status="BUSY",
             frame=5, initialized=True, run_id="A")
    d.update(kw)
    return d


def _fetches(state, response):
    _, effects = T.transition(state, E.ServerPolled(response=response))
    return [e for e in effects if type(e).__name__ == "DoFetchFrames"]


def test_a_run_that_crashes_fetches_the_frames_written_since_the_last_fetch():
    got = _fetches(
        _state(S.Solver.RUNNING),
        _answer(status="FAILED", error="boom", frame=7, crash_kind="x"),
    )
    assert [(f.frame_count, f.only_latest) for f in got] == [(7, True)]


def test_a_run_that_ends_well_still_fetches_its_last_frames():
    got = _fetches(_state(S.Solver.RUNNING), _answer(status="READY", frame=7))
    assert [f.frame_count for f in got] == [7]


def test_a_start_that_fails_fetches_nothing_of_an_earlier_run():
    got = _fetches(
        _state(S.Solver.STARTING),
        _answer(status="FAILED", error="no start", frame=7, run_id="OLD"),
    )
    assert got == []
