# File: _malformed_answer_settles_its_request_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An answer that breaks the protocol (no protocol_version, no upload_id, an
# empty status with no error) to a Run or a Build request settles it as the
# exchange failing. Left alone, the start's guard (or the build's wait) stayed
# up: every later poll was read as answered before the request, Run and Build
# stayed refused, and only Disconnect cleared it.

import pytest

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


def without(key):
    r = quiet()
    del r[key]
    return r


MALFORMED = {
    "no_protocol_version": without("protocol_version"),
    "no_upload_id": without("upload_id"),
    "empty_status_no_error": quiet(status=""),
}


def online():
    state = S.AppState()
    for ev in (E.ConnectRequested(backend_type="local"),
               E.Connected(remote_root="/r", session_id="s"),
               E.ServerPolled(response=quiet())):
        state, _ = T.transition(state, ev)
    return state


@pytest.mark.parametrize("shape", MALFORMED)
@pytest.mark.parametrize("kind", ["start", "build"])
def test_a_malformed_answer_settles_the_request_it_answers(shape, kind):
    state = online()
    if kind == "start":
        state, _ = T.transition(state, E.RunRequested())
        assert state.starting_poll_guard > 0
        answer = E.ServerPolled(response=MALFORMED[shape], answers_start=True)
    else:
        state, _ = T.transition(state, E.BuildRequested())
        answer = E.ServerPolled(response=MALFORMED[shape], answers_build=True)
    state, _ = T.transition(state, answer)
    assert not state.version_ok
    # The server then answers well, and the state is at rest again.
    for _ in range(3):
        state, _ = T.transition(state, E.ServerPolled(response=quiet()))
    assert state.starting_poll_guard == 0
    assert state.solver == S.Solver.READY, state.solver
    assert state.activity == S.Activity.IDLE
    assert state.version_ok
    assert not state.own_start


# The types of the fields themselves: a wrong one raised inside the reducer
# (the request waited on stayed so) or was stored and broke a later reader.
WRONG_TYPES = {
    "frame_none": dict(frame=None),
    "frame_text": dict(frame="five"),
    "frame_inf": dict(frame=float("inf")),
    "progress_text": dict(progress="abc"),
    "projects_int": dict(other_solver_projects=3),
    "error_int": dict(error=7),
    "status_list": dict(status=[]),
    "violations_int": dict(violations=7),
    "root_int": dict(root=5),
    "upload_id_none": dict(upload_id=None),
    "info_int": dict(info=4),
    "saved_states_int": dict(saved_states=3),
    "saved_states_text": dict(saved_states=[5, "twelve"]),
    "saved_states_bool": dict(saved_states=[True]),
    "saved_states_negative": dict(saved_states=[-1]),
}


@pytest.mark.parametrize("shape", WRONG_TYPES)
@pytest.mark.parametrize("kind", ["start", "build"])
def test_a_field_of_the_wrong_type_settles_the_request_it_answers(shape, kind):
    state = online()
    if kind == "start":
        state, _ = T.transition(state, E.RunRequested())
        answer = E.ServerPolled(response=quiet(**WRONG_TYPES[shape]), answers_start=True)
    else:
        state, _ = T.transition(state, E.BuildRequested())
        answer = E.ServerPolled(response=quiet(**WRONG_TYPES[shape]), answers_build=True)
    state, _ = T.transition(state, answer)
    for _ in range(3):
        state, _ = T.transition(state, E.ServerPolled(response=quiet()))
    assert state.starting_poll_guard == 0
    assert state.solver == S.Solver.READY, state.solver
    assert state.activity == S.Activity.IDLE
    assert state.remote_root == "/r" and isinstance(state.server_upload_id, str)


def test_a_server_answer_of_the_right_types_passes_the_check():
    assert T._answer_shape_error(quiet(progress=0.5, frame=3, info="x",
                                       other_solver_projects=["a"], violations=[])) == ""
    assert T._answer_shape_error(quiet(progress=None)) == ""
    assert T._answer_shape_error(quiet(saved_states=[5, 12])) == ""
    assert T._answer_shape_error(quiet(saved_states=[])) == ""


def test_an_answer_with_an_error_and_no_status_does_not_end_an_aborts_wait():
    # It states nothing of the solver: the solver the state already held
    # (NO_BUILD while the build ran) read as the build's end, and the wait ended
    # with the cancel still queued.
    from dataclasses import replace
    state = replace(online(), activity=S.Activity.ABORTING, build_requests=1,
                    solver=S.Solver.NO_BUILD)
    state, _ = T.transition(state, E.ServerPolled(response=quiet(status="", error="cannot examine")))
    assert state.activity == S.Activity.ABORTING
    # An answer that does state the solver ends it.
    state, _ = T.transition(state, E.ServerPolled(response=quiet(status="NO_BUILD")))
    assert state.activity == S.Activity.IDLE


@pytest.mark.parametrize("saved", [3, [5, "twelve"], [True], [-1], [2.5], [None]])
def test_a_checkpoint_list_that_is_not_whole_frames_is_a_protocol_error(saved):
    # The reader used to drop such an entry, so a checkpoint the server holds
    # read as one it does not have.
    assert "saved_states" in T._answer_shape_error(quiet(saved_states=saved))
    state = online()
    state, _ = T.transition(state, E.ServerPolled(response=quiet(saved_states=saved)))
    assert not state.version_ok
