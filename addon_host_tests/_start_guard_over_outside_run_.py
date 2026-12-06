# File: addon_host_tests/_start_guard_over_outside_run_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run the add-on starts is not read as over before the server has its start
# request, even when a run started outside the add-on was at work then.
#
# Until the start request is answered, the add-on discards the verdicts the
# server gives (they are about the run before), but it took an answer showing
# the server at work as the start taken up, and lowered its guard. A run
# started outside (a notebook) is at work too: Run clicked while the panel
# still showed the earlier verdict met answers given before the start request,
# BUSY and then, that run over, READY. The BUSY lowered the guard and the
# READY was read as this run's verdict, with its start request still queued:
# a caller waiting for the run took it as done. Any answer that is not the
# start's own is from before the server had it, so it holds the start.
#
# Covers, on the pure state machine:
#   * BUSY then READY before the start's answer leaves the run starting;
#   * the start's own answer (BUSY) still advances it, and the verdict after
#     it ends it.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.protocol"))


def answer(protocol, status, frame):
    return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
            "status": status, "frame": frame, "initialized": status == "BUSY",
            "root": "/r"}


def run_clicked(machine):
    state_mod, events, transitions, _protocol = machine
    s = state_mod.AppState(
        phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
        solver=state_mod.Solver.READY, remote_root="/r", server_upload_id="u1",
        known_upload_id="u1", frame=3)
    s, effects = transitions.transition(s, events.RunRequested(fetched=()))
    assert s.solver == state_mod.Solver.STARTING and effects
    return s


def polled(machine, s, status, frame, answers_start=False):
    _state, events, transitions, protocol = machine
    s, _ = transitions.transition(s, events.ServerPolled(
        response=answer(protocol, status, frame), answers_start=answers_start))
    return s


def test_outside_run_before_the_start_is_no_verdict(machine):
    state_mod, _, _, protocol = machine
    s = run_clicked(machine)
    s = polled(machine, s, protocol.STATUS_BUSY, 2)
    s = polled(machine, s, protocol.STATUS_READY, 3)
    assert s.solver == state_mod.Solver.STARTING
    assert s.starting_poll_guard > 0
    assert s.frame == 0


def test_the_start_answer_still_advances_the_run(machine):
    state_mod, _, _, protocol = machine
    s = run_clicked(machine)
    s = polled(machine, s, protocol.STATUS_BUSY, 1, answers_start=True)
    assert s.solver == state_mod.Solver.RUNNING
    assert s.starting_poll_guard == 0
    s = polled(machine, s, protocol.STATUS_READY, 3)
    assert s.solver == state_mod.Solver.READY
