# File: _stale_failure_fields_after_answers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an answer said of a failure (violations, the exiting-run refusal, the
# crash kind, the server error) does not outlive what it was about: a refusal
# that names another busy project, a lost server, and another upload's
# refusal each end it.

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")


def quiet(**over):
    r = dict(protocol_version=T.PROTOCOL_VERSION, upload_id="u1", status="READY",
             error="", root="/r", data_hash="d", param_hash="p", frame=0,
             violations=[], exemptions=[], other_solvers=0, run_id="",
             initialized=False, loaded=False)
    r.update(over)
    return r


def online():
    state = S.AppState()
    for ev in (E.ConnectRequested(backend_type="local"),
               E.Connected(remote_root="/r", session_id="s"),
               E.ServerPolled(response=quiet())):
        state, _ = T.transition(state, ev)
    return state


def failed(state, upload_id="u1", violations=None):
    r = quiet(status="FAILED", upload_id=upload_id, error="boom",
              violations=violations if violations is not None else [{"v": 1}])
    state, _ = T.transition(state, E.ServerPolled(response=r))
    return state


def test_a_busy_elsewhere_refusal_clears_the_last_failures_details():
    state = failed(online())
    assert state.violations
    refusal = dict(protocol_version=T.PROTOCOL_VERSION, status="", upload_id="",
                   error="busy with q", busy_project="q", busy_with="BUILDING")
    state, _ = T.transition(state, E.ServerPolled(response=refusal))
    assert state.violations == [] and state.exemptions == []
    assert not state.exiting_refusal


def test_a_lost_server_clears_the_failure_it_last_reported():
    state = failed(online())
    assert state.server_error
    state, _ = T.transition(state, E.ServerLost())
    assert (state.server_error, state.crash_kind) == ("", "")
    assert not state.exiting_refusal


def test_another_uploads_error_does_not_keep_the_last_uploads_violations():
    state = failed(online(), upload_id="u1")
    other = quiet(status="NO_BUILD", upload_id="u2", error="other failure", violations=[])
    state, _ = T.transition(state, E.ServerPolled(response=other))
    assert state.violations == []
    # The same upload's own error keeps what it carried before.
    state = failed(online(), upload_id="u1")
    same = quiet(status="FAILED", upload_id="u1", error="still", violations=[])
    state, _ = T.transition(state, E.ServerPolled(response=same))
    assert state.violations == [{"v": 1}]
