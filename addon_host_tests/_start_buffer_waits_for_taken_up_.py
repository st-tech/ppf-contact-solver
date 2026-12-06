# File: addon_host_tests/_start_buffer_waits_for_taken_up_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Run or a Resume drops the runner's frame buffer, hands it its list of
# fetched frames and takes its interrupt flag down once the server has taken
# the start up, not when the add-on accepts the request.
#
# Background: the request itself cleared the buffer. The frames in it were
# fetched and not yet applied (the scene's record never lists them), so a
# start the server then refused, or answered busy with another project,
# threw them away for a run that never began.
#
# Covers, on the pure state machine:
#   * the request carries no buffer, list or interrupt effect, only the start
#     query, and the state holds that the start owes them;
#   * the answer that says the server took no run up (refused, or busy with
#     another project) leaves them be, and the state no longer owes them;
#   * the answer that shows the run, and a start request the server never answered (its server lost), drop
#     the buffer, hand over the request's list and take the interrupt down,
#     for a Run and for a Resume.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.protocol"))


def kinds(effects):
    return [type(e).__name__ for e in effects]


BUFFER = {"DoClearAnimation", "DoClearInterrupt", "DoSetFetchedFrames"}


def requested(machine, request):
    state_mod, events, transitions, _protocol = machine
    s = state_mod.AppState(
        phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
        solver=(state_mod.Solver.READY if request == "run"
                else state_mod.Solver.RESUMABLE),
        remote_root="/r", server_upload_id="u1", known_upload_id="u1")
    event = (events.RunRequested(fetched=()) if request == "run"
             else events.ResumeRequested(fetched=(1, 2), point=2))
    return transitions.transition(s, event)


def answer(protocol, **extra):
    resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
            "status": protocol.STATUS_BUSY, "frame": 1, "initialized": True,
            "root": "/r"}
    resp.update(extra)
    return resp


def polled(machine, s, resp):
    _state, events, transitions, _protocol = machine
    return transitions.transition(s, events.ServerPolled(response=resp, answers_start=True))


@pytest.mark.parametrize("request_kind", ["run", "resume"])
def test_the_request_leaves_the_buffer_alone(machine, request_kind):
    s, effects = requested(machine, request_kind)
    assert kinds(effects) == ["DoQuery"]
    assert s.start_drops_buffer


@pytest.mark.parametrize("request_kind", ["run", "resume"])
def test_a_start_the_server_refused_keeps_the_buffer(machine, request_kind):
    protocol = machine[3]
    s, _ = requested(machine, request_kind)
    reason = "the server is not set up to start"
    resp = answer(protocol, status=protocol.STATUS_READY, initialized=False, frame=0,
                  start_refused=reason, error=reason)
    s, effects = polled(machine, s, resp)
    assert not BUFFER & set(kinds(effects))
    assert not s.start_drops_buffer


@pytest.mark.parametrize("request_kind", ["run", "resume"])
def test_a_start_the_server_took_up_drops_the_buffer(machine, request_kind):
    protocol = machine[3]
    s, _ = requested(machine, request_kind)
    s, effects = polled(machine, s, answer(protocol))
    names = kinds(effects)
    assert {"DoClearAnimation", "DoClearInterrupt", "DoSetFetchedFrames"} <= set(names)
    assert not s.start_drops_buffer
    handed = [e for e in effects if type(e).__name__ == "DoSetFetchedFrames"][0]
    assert handed.frames == (() if request_kind == "run" else (1, 2))


@pytest.mark.parametrize("request_kind", ["run", "resume"])
def test_a_server_lost_under_the_start_drops_the_buffer(machine, request_kind):
    _state, events, transitions, _protocol = machine
    s, _ = requested(machine, request_kind)
    s, effects = transitions.transition(s, events.ServerLost(answers_start=True))
    assert BUFFER <= set(kinds(effects))
    assert not s.start_drops_buffer
