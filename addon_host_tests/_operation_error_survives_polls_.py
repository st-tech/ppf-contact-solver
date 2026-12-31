# File: addon_host_tests/_operation_error_survives_polls_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The failure of something asked for stays on the error line until the next
# request. A good status answer used to clear it, so a failed Transfer's error
# could be gone within a fraction of a second. Only an error a poll itself
# left is cleared by the next good answer.

from __future__ import annotations

from dataclasses import replace

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    return tuple(load_addon_module(name) for name in (
        "core.state", "core.transitions", "core.events", "core.protocol"))


def connected(state_mod):
    return state_mod.AppState(
        phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
        solver=state_mod.Solver.READY, server_upload_id="u")


def good_answer(machine, state, **extra):
    _state, transitions, events, protocol = machine
    answer = {"status": protocol.STATUS_READY, "upload_id": "u",
              "protocol_version": protocol.PROTOCOL_VERSION, **extra}
    return transitions.transition(state, events.ServerPolled(response=answer))[0]


def after(machine, state, event):
    return machine[1].transition(state, event)[0]


@pytest.mark.parametrize("failure", [
    dict(error="upload failed", source="_do_upload_atomic", upload_id=1),
    dict(error="no such command", source="_do_exec", command_id=2),
    dict(error="no answer", source="query", query_failed=True, answers_start=True),
    dict(error="no answer", source="query", query_failed=True, answers_build=True),
    dict(error="no answer", source="query", query_failed=True, command_id=3),
])
def test_an_operations_error_survives_good_answers(machine, failure):
    state = after(machine, connected(machine[0]), machine[2].ErrorOccurred(**failure))
    shown = state.error
    assert shown
    for _ in range(3):
        state = good_answer(machine, state)
    assert state.error == shown


def test_a_local_refusal_survives_a_good_answer(machine):
    state = after(machine, connected(machine[0]), machine[2].LocalError(error="refused"))
    assert good_answer(machine, state).error == "refused"


def test_a_failed_background_poll_is_cleared_by_the_next_good_answer(machine):
    state = after(machine, connected(machine[0]), machine[2].ErrorOccurred(
        error="no answer", source="query", query_failed=True))
    assert state.error
    assert good_answer(machine, state).error == ""


def test_an_unread_scene_description_is_cleared_once_it_reads(machine):
    state = good_answer(machine, connected(machine[0]), scene_info_error="bad")
    assert state.error
    assert good_answer(machine, state).error == ""


def test_the_next_request_clears_the_error_and_a_refused_one_does_not(machine):
    state_mod, _transitions, events, _protocol = machine
    failed = replace(connected(state_mod), error="upload failed")
    assert after(machine, failed, events.BuildRequested()).error == ""
    assert after(machine, failed, events.RunRequested()).error == ""
    # Refused: a build is not taken offline, so the error stays.
    offline = replace(failed, phase=state_mod.Phase.OFFLINE)
    assert after(machine, offline, events.BuildRequested()).error == "upload failed"
    # And the accept goal with nothing to clear.
    assert after(machine, connected(state_mod), events.BuildRequested()).error == ""
