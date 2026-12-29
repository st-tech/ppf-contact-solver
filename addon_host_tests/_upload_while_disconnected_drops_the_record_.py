# File: _upload_while_disconnected_drops_the_record_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An upload keeps the last run's name, so a record of fetched frames saved
# before another client's upload read as current at the next connect, and Fetch
# All skipped the frames it listed.

from conftest import load_addon_module

S = load_addon_module("core.state")
E = load_addon_module("core.events")
T = load_addon_module("core.transitions")


def _first_answer(saved_upload, upload):
    state = S.AppState(phase=S.Phase.CONNECTING)
    state, _ = T.transition(state, E.Connected(
        remote_root="/r", session_id="s", saved_run_id="0123456789ab",
        saved_upload_id=saved_upload))
    _, effects = T.transition(state, E.ServerPolled(response={
        "protocol_version": T.PROTOCOL_VERSION, "status": "NO_BUILD",
        "upload_id": upload, "run_id": "0123456789ab", "data": "data",
        "root": "/r",
    }))
    return [type(e).__name__ for e in effects]


def test_another_upload_drops_the_record():
    assert "DoClearFetchedRecord" in _first_answer("u1", "u2")


def test_the_same_upload_keeps_it():
    assert "DoClearFetchedRecord" not in _first_answer("u1", "u1")
