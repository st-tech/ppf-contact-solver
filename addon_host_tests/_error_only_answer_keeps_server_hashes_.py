# File: _error_only_answer_keeps_server_hashes_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A status answer that is only an error (the server could not select the
# project, say) carries no hashes and an empty upload id. It must not blank
# the mirror of what the server holds: an empty server hash reads as
# "unknown" to Run and Resume, which then let a drifted scene through.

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


def test_an_error_only_answer_keeps_the_server_hashes():
    state = online()
    assert (state.server_data_hash, state.server_param_hash) == ("d", "p")
    answer = dict(protocol_version=T.PROTOCOL_VERSION, status="", upload_id="",
                  error="cannot select the project")
    state, _ = T.transition(state, E.ServerPolled(response=answer))
    assert state.server_error
    assert (state.server_upload_id, state.server_data_hash,
            state.server_param_hash) == ("u1", "d", "p")
