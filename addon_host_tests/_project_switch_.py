# License: GPL-3.0-or-later
"""Switching projects on an open connection, in the parts that need no Blender.

Renaming the project while connected switches the connection to the new name
(`communicator.switch_project`), with no reconnect. The state machine's half is
`ProjectSwitched`: it forgets what it held for the project it leaves, the
upload folder first, so nothing lands in the old project's folder before the
new project's first status response, and it asks for that response. It does
nothing while work is in flight or while offline.
`bl_project_rename_resync` drives the whole switch against a real server.
"""

from dataclasses import replace

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    state = load_addon_module("core.state")
    transitions = load_addon_module("core.transitions")
    events = load_addon_module("core.events")
    effects = load_addon_module("core.effects")
    return state, transitions, events, effects


@pytest.fixture(scope="module")
def protocol():
    return load_addon_module("core.protocol")


def built_project(state_mod):
    return state_mod.AppState(
        phase=state_mod.Phase.ONLINE,
        server=state_mod.Server.RUNNING,
        solver=state_mod.Solver.READY,
        remote_root="/data/proj_A",
        session_id="s1",
        server_upload_id="u1",
        server_data_hash="d1",
        server_param_hash="p1",
        violations=[{"kind": "x"}],
        exemptions=[{"kind": "y"}],
        message="done",
        frame=149,
    )


def test_a_switch_forgets_the_old_project_and_asks_for_the_new(machine):
    state_mod, transitions, events, effects = machine
    state, sent = transitions.transition(
        built_project(state_mod), events.ProjectSwitched(name="proj_B"))
    assert state.remote_root == ""
    assert state.solver == state_mod.Solver.NO_DATA
    assert state.frame == 0
    assert state.server_upload_id == ""
    assert state.server_data_hash == "" and state.server_param_hash == ""
    assert state.violations == [] and state.exemptions == []
    assert state.message == ""
    # The connection itself is untouched: same session, server still up.
    assert state.phase == state_mod.Phase.ONLINE
    assert state.server == state_mod.Server.RUNNING
    assert state.session_id == "s1"
    assert any(isinstance(e, effects.DoQuery) for e in sent)
    # No upload is possible until the new project's folder is known.
    assert not state.remote_root


def test_the_first_response_restores_the_new_projects_folder(machine, protocol):
    state_mod, transitions, events, _effects = machine
    state, _ = transitions.transition(
        built_project(state_mod), events.ProjectSwitched(name="proj_B"))
    state, _ = transitions.transition(
        state, events.ServerPolled(response={
            "status": protocol.STATUS_NO_DATA,
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "",
            "root": "/data/proj_B",
        }))
    assert state.remote_root == "/data/proj_B"


@pytest.mark.parametrize("change", [
    lambda s, m: replace(s, activity=m.Activity.BUILDING),
    lambda s, m: replace(s, activity=m.Activity.SENDING),
    lambda s, m: replace(s, phase=m.Phase.OFFLINE),
])
def test_no_switch_while_busy_or_offline(machine, change):
    state_mod, transitions, events, _effects = machine
    before = change(built_project(state_mod), state_mod)
    after, sent = transitions.transition(
        before, events.ProjectSwitched(name="proj_B"))
    assert after == before
    assert sent == []
