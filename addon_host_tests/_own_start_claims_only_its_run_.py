# File: addon_host_tests/_own_start_claims_only_its_run_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Run or Resume this add-on made takes the first run the server names after
# its answer for its own, and keeps the frames it kept. Two runs it did not
# start were taken that way:
#
#   * a start the server did not take up (``start_refused``): it follows a run
#     started outside, one found at work and not yet named, and names that
#     run once it has read its record. The add-on took that run for its own
#     and kept the frames up to its resume point, which that run rewrote.
#   * a run resumed outside from the add-on's own resumed run, which ended
#     with no answer naming it: its parent is that run, not the run the
#     add-on's frames are of, and it was taken for the add-on's own too.
#
# Covers, with the real reducer and the real runner against a stand-in
# backend and scene record:
#   * a refused start no longer holds ``own_start``, its reason is shown, and
#     the run named next is another's (its frames go);
#   * a Resume's run named with a parent other than the run known is another's;
#   * the add-on's own Resume, named with the run known as its parent, and
#     its own Run, keep what they kept as before.

from __future__ import annotations

import pytest

from conftest import load_addon_module

ROOT = "/r"
A = "aaaaaaaaaaaa"
B = "bbbbbbbbbbbb"
C = "cccccccccccc"
REFUSAL = ("This run was not started: a run of this project started outside "
           "the add-on is already at work, and the server follows it.")


@pytest.fixture(scope="module")
def mods():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.effect_runner"),
            load_addon_module("core.protocol"))


class Backend:
    backend_type = "linux_native"

    def __init__(self):
        self.frames = []

    def receive_data(self, path, project, chunk_size=None, **_):
        import numpy
        name = path.rsplit("/", 1)[-1]
        if name.startswith("vert_"):
            self.frames.append(int(name[5:-4]))
        return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()


class Engine:
    def __init__(self, state):
        self.state = state

    def dispatch(self, event):
        pass


class Follower:
    """The reducer and the runner over one connection; ``record`` stands for
    the scene's record of fetched frames."""

    def __init__(self, mods, fetched, saved_run="", **state_fields):
        state_mod, events, transitions, runner_mod, _protocol = mods
        self.mods = mods
        state = state_mod.AppState(phase=state_mod.Phase.CONNECTING)
        state, _ = transitions.transition(state, events.Connected(
            remote_root=ROOT, session_id="s1", saved_run_id=saved_run))
        from dataclasses import replace
        self.state = replace(state, server=state_mod.Server.RUNNING, **state_fields)
        self.runner = runner_mod.EffectRunner(Engine(self.state))
        self.runner.stop()
        self.runner._worker.join(2.0)
        self.backend = Backend()
        self.runner._backend = self.backend
        self.runner._project_name = "p"
        self.runner._ensure_anim_map = lambda root: None
        # The runs have no Fluid Simulator, and there is no Blender to ask.
        self.runner._note_fluid_target = lambda: None
        self.runner._ensure_fluid_scene = lambda root, fetched, epoch: b""
        self.runner.set_fetched_frames(list(fetched))
        self.record = set(fetched)
        self.runner._clear_scene_fetched_record = self._clear_record
        self.runner._keep_scene_fetched_up_to = self._keep_record
        self.kinds = []
        self.logs = []

    def _clear_record(self):
        self.record = set()

    def _keep_record(self, upto, run):
        self.record = {f for f in self.record if f <= upto}
        return sorted(self.record)

    def dispatch(self, event):
        _state, _events, transitions, _runner, _protocol = self.mods
        self.state, effects = transitions.transition(self.state, event)
        self.runner._engine.state = self.state
        self.kinds = [type(e).__name__ for e in effects]
        self.logs += [e.message for e in effects if type(e).__name__ == "DoLog"]
        for e in effects:
            if type(e).__name__ not in ("DoLog", "DoQuery"):
                self.runner.execute(e)
        while self.runner._cmd_queue:
            fn, args, *_ = self.runner._cmd_queue.pop(0)
            fn(*args)

    def poll(self, status, frame, run, parent=None, start=None, starts=False,
             initialized=True, refused=None):
        _state, events, _transitions, _runner, protocol = self.mods
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "initialized": initialized,
                "root": ROOT, "run_id": run}
        if parent is not None:
            resp["run_parent_id"] = parent
        if start is not None:
            resp["run_start_frame"] = start
        if refused is not None:
            # wire/mod.rs: the refusal is the answer's error too.
            resp["start_refused"] = refused
            resp["error"] = refused
        self.runner._response_cache.record(resp)
        self.dispatch(events.ServerPolled(response=resp, answers_start=starts))


def _resumed(mods):
    """A Resume from frame 2 over run A's frames 1..4."""
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3, 4], saved_run=A, solver=state_mod.Solver.RESUMABLE)
    f.poll(protocol.STATUS_RESUMABLE, 4, run=A, parent="", start=0)
    f.dispatch(events.ResumeRequested(from_frame=2, fetched=(1, 2)))
    f.record = {1, 2}
    assert f.state.own_start
    return f


def test_refused_start_over_an_unnamed_run_claims_no_run(mods):
    _, _, _, _, protocol = mods
    f = _resumed(mods)
    # A notebook started the project over; the server follows that run and
    # has not read its record yet, so it still names run A. It does not take
    # the resume up, and says so.
    f.poll(protocol.STATUS_BUSY, 0, run=A, parent="", start=0, starts=True,
            initialized=False, refused=REFUSAL)
    assert not f.state.own_start
    assert f.state.server_error == REFUSAL
    assert any(REFUSAL in line for line in f.logs)
    # The next answer names that run: a fresh start, which rewrote every frame.
    f.poll(protocol.STATUS_BUSY, 1, run=C, parent="", start=0)
    assert "DoClearFetchedRecord" in f.kinds
    assert f.record == set()
    assert f.state.known_run_id == C


def test_refused_run_waits_on_nothing(mods):
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [], saved_run=A, solver=state_mod.Solver.READY)
    f.dispatch(events.RunRequested(fetched=()))
    f.poll(protocol.STATUS_READY, 0, run=A, starts=True,
           refused="This run was not started.")
    assert not f.state.own_start
    assert f.state.starting_poll_guard == 0
    assert f.state.solver != state_mod.Solver.STARTING


def test_resume_named_with_another_parent_is_not_its_own(mods):
    _, _, _, _, protocol = mods
    f = _resumed(mods)
    # The start is taken up; its run B ends with no answer naming it, and a
    # notebook resumes from B's frame 1 before the next look.
    f.poll(protocol.STATUS_BUSY, 2, run=A, parent="", start=0, starts=True,
            initialized=False, refused="")
    assert f.state.own_start
    f.poll(protocol.STATUS_BUSY, 1, run=C, parent=B, start=1)
    assert "DoClearFetchedRecord" in f.kinds
    assert f.record == set()
    assert not f.state.own_start


def test_own_resume_keeps_its_frames(mods):
    _, _, _, _, protocol = mods
    f = _resumed(mods)
    f.poll(protocol.STATUS_BUSY, 2, run=A, parent="", start=0, starts=True,
            initialized=False, refused="")
    f.poll(protocol.STATUS_BUSY, 3, run=B, parent=A, start=2)
    assert "DoClearFetchedRecord" not in f.kinds
    assert f.record == {1, 2}
    assert sorted(f.runner._fetched) == [1, 2, 3]
    assert not f.state.own_start


def test_own_run_keeps_its_start(mods):
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [], saved_run=A, solver=state_mod.Solver.READY)
    f.dispatch(events.RunRequested(fetched=()))
    f.poll(protocol.STATUS_BUSY, 0, run=A, starts=True, initialized=False, refused="")
    f.poll(protocol.STATUS_BUSY, 1, run=B, parent="", start=0)
    assert "DoClearFetchedRecord" not in f.kinds
    assert sorted(f.runner._fetched) == [1]


def test_resume_with_no_checkpoint_refused_ends_the_start(mods):
    # The server refuses a Resume with no checkpoint on disk: no run is
    # waited on or claimed, and the reason is the answer's error.
    state_mod, events, _, _, protocol = mods
    reason = "This run was not started: there is no saved state to resume from."
    f = Follower(mods, [1, 2], saved_run=A, solver=state_mod.Solver.RESUMABLE)
    f.dispatch(events.ResumeRequested(fetched=(1, 2)))
    f.poll(protocol.STATUS_READY, 2, run=A, starts=True, refused=reason)
    assert not f.state.own_start and not f.state.own_resume
    assert f.state.starting_poll_guard == 0
    assert f.state.solver not in (state_mod.Solver.STARTING, state_mod.Solver.RUNNING)
    assert f.state.server_error == reason
    assert any(reason in line for line in f.logs)


def test_refused_resume_keeps_its_reason_and_the_servers_state(mods):
    # A Resume the server does not take up over a resumable run is no failed
    # run, and its reason outlasts the next poll, which carries no error.
    state_mod, events, transitions, _, protocol = mods
    reason = "This run was not started: there is no saved state to resume from."
    f = Follower(mods, [1, 2], saved_run=A, solver=state_mod.Solver.RESUMABLE)
    f.dispatch(events.ResumeRequested(fetched=(1, 2)))
    f.poll(protocol.STATUS_RESUMABLE, 2, run=A, starts=True, refused=reason)
    assert f.state.solver == state_mod.Solver.RESUMABLE
    assert f.state.start_refusal == reason
    f.poll(protocol.STATUS_RESUMABLE, 2, run=A)
    assert f.state.solver == state_mod.Solver.RESUMABLE
    assert f.state.server_error == ""
    assert f.state.start_refusal == reason
    # Another start supersedes it.
    f.dispatch(events.RunRequested(fetched=()))
    assert f.state.start_refusal == ""


def test_start_refusal_goes_with_the_project_and_a_new_run(mods):
    state_mod, events, _, _, protocol = mods
    reason = "This run was not started."
    f = Follower(mods, [], saved_run=A, solver=state_mod.Solver.READY)
    f.dispatch(events.RunRequested(fetched=()))
    f.poll(protocol.STATUS_READY, 0, run=A, starts=True, refused=reason)
    assert f.state.start_refusal == reason
    f.poll(protocol.STATUS_BUSY, 1, run=C)
    assert f.state.start_refusal == ""
    f.state = f.state.__class__(**{**f.state.__dict__, "start_refusal": reason,
                                   "solver": state_mod.Solver.READY})
    f.dispatch(events.ProjectSwitched(name="q"))
    assert f.state.start_refusal == ""


def test_refused_start_with_an_error_of_its_own_reads_failed(mods):
    # The server's own error is a verdict as before; the reason is kept too.
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [], saved_run=A, solver=state_mod.Solver.READY)
    f.dispatch(events.RunRequested(fetched=()))
    resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
            "status": protocol.STATUS_READY, "frame": 0, "root": ROOT, "run_id": A,
            "error": "launch failed", "start_refused": "This run was not started."}
    f.dispatch(events.ServerPolled(response=resp, answers_start=True))
    assert f.state.solver == state_mod.Solver.FAILED
    assert f.state.start_refusal == "This run was not started."
