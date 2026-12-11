# File: addon_host_tests/_pipeline_flags_cleared_on_abort_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Transfer owes a build to its upload only while that upload is in flight.
#
# The Transfer pipeline sets ``pending_build`` (and, for a resume-rebuild,
# ``pending_build_preserve_output``) when the upload starts, and the upload's
# completion turns it into the build request. Every path that gives up on the
# upload has to drop both flags: Abort, Terminate, and a transport error.
# Terminate used to keep them, so the add-on went back to IDLE still owing a
# build to an upload it had abandoned, with the preserve flag ready to ride
# on whatever completed next.
#
# Covers, on the pure state machine:
#   * each of Abort, Terminate and ErrorOccurred, issued while a Transfer's
#     upload is in flight, clears both flags;
#   * the upload's completion arriving after that is ignored and owes nothing;
#   * the flags are still set while the upload is in flight (the test's
#     premise).

from __future__ import annotations

from dataclasses import replace

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    state = load_addon_module("core.state")
    transitions = load_addon_module("core.transitions")
    events = load_addon_module("core.events")
    return state, transitions, events


def sending(machine):
    state, transitions, events = machine
    s = state.AppState(
        phase=state.Phase.ONLINE, server=state.Server.RUNNING, remote_root="/r",
        solver=state.Solver.RESUMABLE,
    )
    s, _ = transitions.transition(s, events.BuildPipelineRequested(
        data=b"d", param=b"p", data_hash="dh", param_hash="ph",
        preserve_output=True, upload_id=7,
    ))
    assert s.activity == state.Activity.SENDING
    assert s.pending_build and s.pending_build_preserve_output
    return s


@pytest.mark.parametrize("give_up", ["AbortRequested", "TerminateRequested", "ErrorOccurred"])
def test_giving_up_on_the_upload_drops_the_owed_build(machine, give_up):
    state, transitions, events = machine
    s = sending(machine)
    # The upload's error names it, as the worker reports it.
    event = (events.ErrorOccurred(error="transport failure", source="upload", upload_id=7)
             if give_up == "ErrorOccurred" else getattr(events, give_up)())
    s, _ = transitions.transition(s, event)
    assert not s.pending_build
    assert not s.pending_build_preserve_output

    # The upload completes anyway: nothing is built on its behalf. The data
    # the server took is this add-on's, which is all the report changes.
    s2, effects = transitions.transition(s, events.UploadPipelineComplete())
    assert s2 == replace(s, own_upload=True)
    assert not [e for e in effects if type(e).__name__ == "DoQuery"]
