# License: GPL-3.0-or-later
"""A stop that fails leaves no server known, and none busy with another project.

`_server_lost` clears what an answer once told of the server (busy with
another project, its solvers, the launch stage) when the server stops being
known. A Stop Server job that raises reports only an error, which drops the
server to UNKNOWN too, and used to leave that record: the panel showed the
server busy with another project beside a status saying it is not known. A
model check of the panel's states, which requires that a server not known shows
no other project, found it.
"""

import dataclasses

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    state = load_addon_module("core.state")
    transitions = load_addon_module("core.transitions")
    events = load_addon_module("core.events")
    return state, transitions, events


def busy_elsewhere(state_mod, server):
    return state_mod.AppState(
        phase=state_mod.Phase.ONLINE, server=server,
        solver=state_mod.Solver.NO_DATA, remote_root="/data/p", session_id="s",
        busy_project="other", busy_with="run", other_solvers=2,
        other_solver_projects=("other",), solver_loaded=True,
    )


def test_a_failed_stop_forgets_what_the_server_was_busy_with(machine):
    state_mod, transitions, events = machine
    before = busy_elsewhere(state_mod, state_mod.Server.STOPPING)
    after, _ = transitions.transition(before, events.ErrorOccurred(
        error="stop failed", source="stop_server", ends_stop=True))
    assert after.server == state_mod.Server.UNKNOWN
    assert after.busy_project == "" and after.busy_with == ""
    assert after.other_solvers == 0 and after.other_solver_projects == ()
    assert after.solver_loaded is False


# Another job's error leaves the stop under way: only the stop's own report
# ends it (its job queued behind the job that failed is still to run).
def test_another_jobs_error_leaves_the_stop_under_way(machine):
    state_mod, transitions, events = machine
    before = busy_elsewhere(state_mod, state_mod.Server.STOPPING)
    after, _ = transitions.transition(before, events.ErrorOccurred(
        error="exec failed", source="_do_exec"))
    assert after.server == state_mod.Server.STOPPING


def test_a_failed_stop_over_a_loaded_run_forgets_that_it_was_loaded(machine):
    # With the solver of the run still shown running, ``solver_loaded`` is not
    # cleared by the scope rule, so this arm must.
    state_mod, transitions, events = machine
    before = busy_elsewhere(state_mod, state_mod.Server.STOPPING)
    before = dataclasses.replace(before, solver=state_mod.Solver.RUNNING)
    assert before.solver_loaded
    after, _ = transitions.transition(before, events.ErrorOccurred(
        error="stop failed", source="stop_server", ends_stop=True))
    assert after.server == state_mod.Server.UNKNOWN
    assert after.solver_loaded is False


def test_an_error_on_a_running_server_keeps_what_it_is_busy_with(machine):
    state_mod, transitions, events = machine
    before = busy_elsewhere(state_mod, state_mod.Server.RUNNING)
    after, _ = transitions.transition(before, events.ErrorOccurred(error="send failed"))
    assert after.server == state_mod.Server.RUNNING
    assert after.busy_project == "other" and after.other_solvers == 2
