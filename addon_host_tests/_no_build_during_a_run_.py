# File: addon_host_tests/_no_build_during_a_run_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# No Build or Transfer while a run is starting, running or saving.
#
# A build or an upload issued during a run would replace the app or the data
# under the solver, and the server does not refuse a build then. The panel
# greys Transfer out for the whole run, but only the panel did: the engine
# accepted the requests, so a script, the MCP server, or a click that landed
# before the panel redrew could start one. The engine now refuses them.
#
# Covers, on the pure state machine:
#   * BuildRequested, BuildPipelineRequested (Transfer) and
#     UploadOnlyRequested are refused, state unchanged and no effect, while
#     the solver is STARTING, RUNNING or SAVING;
#   * the same requests are accepted from READY (the test's premise).

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    return (load_addon_module("core.state"), load_addon_module("core.transitions"),
            load_addon_module("core.events"))


def requests(events):
    payload = dict(data=b"d", param=b"p", data_hash="dh", param_hash="ph")
    return {
        "build": events.BuildRequested(),
        "transfer": events.BuildPipelineRequested(**payload),
        "upload only": events.UploadOnlyRequested(**payload),
    }


def at(state, solver):
    return state.AppState(phase=state.Phase.ONLINE, server=state.Server.RUNNING,
                          remote_root="/r", solver=getattr(state.Solver, solver))


@pytest.mark.parametrize("solver", ["STARTING", "RUNNING", "SAVING"])
@pytest.mark.parametrize("kind", ["build", "transfer", "upload only"])
def test_refused_during_a_run(machine, solver, kind):
    state, transitions, events = machine
    s = at(state, solver)
    t, effects = transitions.transition(s, requests(events)[kind])
    assert t is s and effects == []


@pytest.mark.parametrize("kind", ["build", "transfer", "upload only"])
def test_accepted_when_ready(machine, kind):
    state, transitions, events = machine
    s = at(state, "READY")
    t, effects = transitions.transition(s, requests(events)[kind])
    assert t != s and effects
