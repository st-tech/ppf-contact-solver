# License: GPL-3.0-or-later
"""The answer to a delete does not take the project's folder from an upload.

The server forgets its selection of the project with the project's data (the
delete empties its root) and takes it up again with the next request, so the
answer to the delete itself, and any poll before the next request, names no
root. The add-on used to copy that empty root over its own, and an upload
asked for in that window (Transfer without Build, which waits for the delete
and then uploads, or a Transfer pressed or sent over MCP at once after Delete
Remote Data) was refused for want of a folder, with nothing changed on the
connection. `bl_mcp_connected_actions` hit it under load (checks F and H).

An answer that names no root leaves the record; a project switch still
clears it until the new project's answer names one.
"""

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    state = load_addon_module("core.state")
    transitions = load_addon_module("core.transitions")
    events = load_addon_module("core.events")
    effects = load_addon_module("core.effects")
    protocol = load_addon_module("core.protocol")
    return state, transitions, events, effects, protocol


def built(state_mod):
    return state_mod.AppState(
        phase=state_mod.Phase.ONLINE,
        server=state_mod.Server.RUNNING,
        solver=state_mod.Solver.READY,
        remote_root="/data/proj_A",
        session_id="s1",
        server_upload_id="u1",
    )


def answer(protocol, **fields):
    return {"status": protocol.STATUS_NO_DATA,
            "protocol_version": protocol.PROTOCOL_VERSION,
            "upload_id": "", **fields}


def test_the_answer_after_a_delete_keeps_the_folder_and_offers_the_upload(machine):
    state_mod, transitions, events, effects, protocol = machine
    state, _ = transitions.transition(
        built(state_mod), events.ServerPolled(response=answer(protocol, root="")))
    assert state.solver == state_mod.Solver.NO_DATA
    assert state.remote_root == "/data/proj_A"
    # What the refusal came from: the upload is taken up, not turned down.
    state, sent = transitions.transition(
        state, events.UploadOnlyRequested(
            data=b"d", param=b"p", data_hash="h", param_hash="h", upload_id=1))
    assert any(isinstance(e, effects.DoUploadAtomic) for e in sent)


def test_an_answer_that_names_a_root_still_replaces_it(machine):
    state_mod, transitions, events, _effects, protocol = machine
    state, _ = transitions.transition(
        built(state_mod),
        events.ServerPolled(response=answer(protocol, root="/data/proj_B")))
    assert state.remote_root == "/data/proj_B"


def test_a_switch_still_clears_it_until_the_new_project_names_one(machine):
    state_mod, transitions, events, _effects, protocol = machine
    state, _ = transitions.transition(
        built(state_mod), events.ProjectSwitched(name="proj_B"))
    assert state.remote_root == ""
    state, _ = transitions.transition(
        state, events.ServerPolled(response=answer(protocol, root="")))
    assert state.remote_root == ""
    state, _ = transitions.transition(
        state, events.ServerPolled(response=answer(protocol, root="/data/proj_B")))
    assert state.remote_root == "/data/proj_B"
