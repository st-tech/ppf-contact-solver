# File: addon_host_tests/_finished_run_status_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run that solved its last frame left the panel at "Ready to Run" (or
# "Resumable" after a resume). The panel says "Finished" for it, but not once
# Update Params has put parameters on the server that nothing has run with:
# the server keeps the old run's frames, so the poll handler remembers which
# parameters the run was made with.

from __future__ import annotations

from dataclasses import replace

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def mods():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"), load_addon_module("core.protocol"))


def _online(mods):
    state_mod, events, transitions, _protocol = mods
    state = state_mod.AppState(phase=state_mod.Phase.CONNECTING)
    state, _ = transitions.transition(state, events.Connected(remote_root="/r", session_id="s1"))
    return replace(state, server=state_mod.Server.RUNNING)


def _poll(mods, state, status, run, params, frame):
    _state, events, transitions, protocol = mods
    answer = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1", "root": "/r",
              "status": status, "data": "BUILT", "run_id": run, "param_hash": params,
              "data_hash": "d", "frame": frame, "error": ""}
    state, _ = transitions.transition(state, events.ServerPolled(response=answer))
    return state


def test_the_run_keeps_the_parameters_it_was_made_with(mods):
    protocol = mods[3]
    state = _poll(mods, _online(mods), protocol.STATUS_BUSY, "r1", "A", 3)
    state = _poll(mods, state, protocol.STATUS_READY, "r1", "A", 23)
    assert state.run_param_hash == state.server_param_hash == "A"

    # Update Params: the frames of r1 stay, the parameters do not.
    state = _poll(mods, state, protocol.STATUS_READY, "r1", "B", 23)
    assert (state.run_param_hash, state.server_param_hash) == ("A", "B")

    # The next run is made with them.
    state = _poll(mods, state, protocol.STATUS_BUSY, "r2", "B", 1)
    assert state.run_param_hash == "B"


def test_a_run_that_ended_between_two_polls_is_noted_too(mods):
    protocol = mods[3]
    state = _poll(mods, _online(mods), protocol.STATUS_READY, "r1", "A", 23)
    state = _poll(mods, state, protocol.STATUS_READY, "r2", "B", 23)
    assert state.run_param_hash == "B"
