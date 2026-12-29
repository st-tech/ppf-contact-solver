# File: addon_host_tests/_run_identity_refetches_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The server names the run its answer is about (``run_id``), and a run it
# names that is not the one the add-on's fetched frames are of rewrote them.
#
# A run started outside was taken for one only when it was met over a verdict
# or a project waiting for a build: met with the add-on still showing a run
# (a notebook resumed right after the run the add-on watched ended), or on a
# connection's first answer, the earlier run's frames stayed fetched, and the
# live fetch refused the new run's frames below the last one fetched as going
# back. A scene saved with a record of fetched frames, opened again after a
# run outside, kept that record, and Fetch All skipped every frame it listed.
#
# Covers, with the real reducer and the real runner's live fetch against a
# stand-in backend:
#   * a run named over the run the add-on watched drops the runner's list and
#     the record, and its frames are fetched live;
#   * a connection's first answer naming another run than the scene's record
#     was taken under clears the record; naming the same run keeps it;
#   * this add-on's own Run and Resume keep what they kept when their run is
#     named, but a run named in an answer given before the start's own, or by
#     that answer, is another's;
#   * a server that names no run, and a record that names none, change nothing.

from __future__ import annotations

import pytest

from conftest import load_addon_module

ROOT = "/r"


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
        self.kinds = []

    def dispatch(self, event):
        _state, _events, transitions, _runner, _protocol = self.mods
        self.state, effects = transitions.transition(self.state, event)
        self.runner._engine.state = self.state
        self.kinds = [type(e).__name__ for e in effects]
        for e in effects:
            if type(e).__name__ in ("DoClearFetchedRecord", "DoRunTakenUp"):
                self.record = set()
            elif type(e).__name__ not in ("DoLog", "DoQuery"):
                self.runner.execute(e)
        while self.runner._cmd_queue:
            fn, args, *_ = self.runner._cmd_queue.pop(0)
            fn(*args)

    def poll(self, status, frame, run=None, initialized=True, starts=False):
        _state, events, _transitions, _runner, protocol = self.mods
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "initialized": initialized,
                "root": ROOT}
        if run is not None:
            resp["run_id"] = run
        self.runner._response_cache.record(resp)
        self.dispatch(events.ServerPolled(response=resp, answers_start=starts))

    def take(self):
        """The frames queued for the pump, which then takes them."""
        with self.runner._anim_lock:
            frames = [f[0] for f in self.runner._anim_frames]
            self.runner._anim_frames.clear()
        return frames


def test_run_named_over_the_run_watched_shows_its_frames(mods):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3, 4, 5], solver=state_mod.Solver.RUNNING)
    f.poll(protocol.STATUS_BUSY, 5, run="aaaaaaaaaaaa")
    assert f.take() == []
    # The run ended and a notebook resumed from frame 2 before the next look.
    f.poll(protocol.STATUS_BUSY, 3, run="bbbbbbbbbbbb")
    assert f.take() == [3], f.backend.frames
    assert f.record == set()
    assert "DoClearFetchedRecord" in f.kinds
    assert f.state.known_run_id == "bbbbbbbbbbbb"


def test_first_answer_naming_another_run_clears_the_saved_record(mods):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run="aaaaaaaaaaaa")
    assert f.state.known_run_id == "aaaaaaaaaaaa"
    # A selection names no run until the record is told.
    f.poll(protocol.STATUS_READY, 0, run="")
    assert f.record == {1, 2, 3}
    f.poll(protocol.STATUS_READY, 4, run="bbbbbbbbbbbb")
    assert f.record == set()
    assert f.runner._fetched == []


def test_first_answer_naming_the_saved_run_keeps_the_record(mods):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run="aaaaaaaaaaaa")
    f.poll(protocol.STATUS_READY, 3, run="aaaaaaaaaaaa")
    assert f.record == {1, 2, 3}
    assert "DoClearFetchedRecord" not in f.kinds


def test_run_at_work_on_first_answer_of_another_run_shows_its_frames(mods):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3, 4], saved_run="aaaaaaaaaaaa")
    f.poll(protocol.STATUS_BUSY, 2, run="bbbbbbbbbbbb")
    assert f.take() == [2], f.backend.frames
    assert f.record == set()


@pytest.mark.parametrize("request_kind", ["run", "resume"])
def test_own_start_keeps_what_it_kept(mods, request_kind):
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run="aaaaaaaaaaaa",
                 solver=state_mod.Solver.RESUMABLE)
    f.poll(protocol.STATUS_RESUMABLE, 3, run="aaaaaaaaaaaa")
    kept = (1, 2) if request_kind == "resume" else ()
    f.dispatch(events.RunRequested(fetched=kept) if request_kind == "run"
               else events.ResumeRequested(fetched=kept))
    assert f.state.own_start
    # The start's own answer still names the run before it.
    f.poll(protocol.STATUS_BUSY, 2 if kept else 0, run="aaaaaaaaaaaa",
           initialized=False, starts=True)
    f.poll(protocol.STATUS_BUSY, 3, run="cccccccccccc")
    assert "DoClearFetchedRecord" not in f.kinds
    assert sorted(f.runner._fetched) == [*kept, 3]
    assert f.state.known_run_id == "cccccccccccc" and not f.state.own_start
    # Another run named after it is another's.
    f.poll(protocol.STATUS_BUSY, 1, run="dddddddddddd")
    assert "DoClearFetchedRecord" in f.kinds


def test_run_named_before_the_start_is_answered_is_another(mods):
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run="aaaaaaaaaaaa",
                 solver=state_mod.Solver.RESUMABLE)
    f.dispatch(events.ResumeRequested(fetched=(1, 2)))
    f.poll(protocol.STATUS_BUSY, 1, run="bbbbbbbbbbbb")
    assert "DoClearFetchedRecord" in f.kinds
    assert f.runner._fetched == []
    assert f.state.own_start


def test_run_named_by_the_starts_own_answer_is_another(mods):
    # A run at work that no answer had named yet: the server does not take
    # the start up, and answers it with that run.
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run="aaaaaaaaaaaa",
                 solver=state_mod.Solver.RESUMABLE)
    f.dispatch(events.ResumeRequested(fetched=(1, 2)))
    f.poll(protocol.STATUS_BUSY, 1, run="bbbbbbbbbbbb", starts=True)
    assert "DoClearFetchedRecord" in f.kinds
    # Only that run's frame, fetched live, is left.
    assert f.runner._fetched == [1]
    assert f.state.own_start


def test_a_start_whose_request_failed_takes_no_run_for_its_own(mods):
    # The server took the start up but its answer was lost: it goes on naming
    # the run there before (one run outside since the last look) until its
    # own run's first record.
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [1, 2], saved_run="aaaaaaaaaaaa", solver=state_mod.Solver.RESUMABLE)
    f.dispatch(events.ResumeRequested(fetched=(1, 2)))
    f.dispatch(events.ErrorOccurred(error="lost", answers_start=True))
    assert not f.state.own_start
    f.poll(protocol.STATUS_BUSY, 2, run="bbbbbbbbbbbb", initialized=False)
    assert "DoClearFetchedRecord" in f.kinds


def test_a_start_that_ends_without_naming_its_run_is_forgotten(mods):
    state_mod, events, _, _, protocol = mods
    f = Follower(mods, [], saved_run="aaaaaaaaaaaa", solver=state_mod.Solver.READY)
    f.dispatch(events.RunRequested(fetched=()))
    f.poll(protocol.STATUS_READY, 0, run="aaaaaaaaaaaa", starts=True)
    assert not f.state.own_start


@pytest.mark.parametrize("saved_run, run", [("", "bbbbbbbbbbbb"), ("aaaaaaaaaaaa", None)])
def test_nothing_named_changes_nothing(mods, saved_run, run):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, [1, 2], saved_run=saved_run, solver=state_mod.Solver.READY)
    f.poll(protocol.STATUS_READY, 2, run=run)
    assert f.record == {1, 2}
    assert sorted(f.runner._fetched) == [1, 2]
