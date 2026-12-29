# File: addon_host_tests/_outside_run_refetches_frames_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run this add-on did not start rewrites frames the add-on already holds.
#
# After a crash the panel reads FAILED with the crashed run's frames fetched.
# A run started outside the add-on (a notebook resuming from an earlier
# checkpoint, or starting over) is followed: the server's BUSY answer reads
# RUNNING. That run rewrites the frames after its start point, but the runner's
# list of fetched frames and the scene's record still named them, so the live
# fetch refused every frame below the crashed run's last one as going back,
# the frames up to it were skipped as fetched, and a Fetch All skipped them
# too: the crashed run's frames stayed on screen. The server does not say
# where the run started, so following it drops what the add-on holds, as an
# accepted Run does.
#
# Covers, with the real reducer and the real runner's live fetch against a
# stand-in backend:
#   * an outside resume after a crash shows its first frame, below the
#     crashed run's last one, and then the frames the crash had reached;
#   * the scene's record and the animation still queued are dropped;
#   * a Fetch All in flight ends there (its frames are the replaced run's);
#   * the add-on's own run, and a run met on a first answer (no verdict
#     known before it), keep what is fetched.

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
    """Serves any frame as one vertex and records what was asked for."""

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


def answer(protocol, status, frame):
    return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
            "status": status, "frame": frame, "initialized": True,
            "root": ROOT}


class Follower:
    """The reducer and the runner, with the scene's record beside them."""

    def __init__(self, mods, solver, fetched, **state_fields):
        state_mod, _events, _transitions, runner_mod, _protocol = mods
        self.mods = mods
        self.state = state_mod.AppState(
            phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
            solver=solver, remote_root=ROOT, server_upload_id="u1",
            known_upload_id="u1", frame=max(fetched, default=0), **state_fields)
        self.runner = runner_mod.EffectRunner(Engine(self.state))
        self.runner.stop()
        self.runner._worker.join(2.0)
        self.backend = Backend()
        self.runner._backend = self.backend
        self.runner._project_name = "p"
        # The run has no Fluid Simulator, and there is no Blender to ask.
        self.runner._note_fluid_target = lambda: None
        self.runner._ensure_fluid_scene = lambda root, fetched, epoch: b""
        self.runner.set_fetched_frames(list(fetched))
        self.record = set(fetched)
        with self.runner._anim_lock:
            self.runner._anim_map = {"o": object()}
            self.runner._anim_upload_id = "u1"
            self.runner._anim_statistics_manifest = b""
            # A frame of the crashed run still waiting for the pump.
            self.runner._anim_frames.append((max(fetched, default=0), None, [], None))
        self.kinds = []

    def poll(self, status, frame):
        _state, events, transitions, _runner, protocol = self.mods
        resp = answer(protocol, status, frame)
        self.runner._response_cache.record(resp)
        self.state, effects = transitions.transition(
            self.state, events.ServerPolled(response=resp))
        self.runner._engine.state = self.state
        self.kinds = [type(e).__name__ for e in effects]
        for e in effects:
            if type(e).__name__ == "DoClearFetchedRecord":
                self.record = set()
            elif type(e).__name__ != "DoLog":
                self.runner.execute(e)
        while self.runner._cmd_queue:
            fn, args, *_ = self.runner._cmd_queue.pop(0)
            fn(*args)

    def queued(self):
        with self.runner._anim_lock:
            return [f[0] for f in self.runner._anim_frames]


def test_outside_resume_after_a_crash_shows_its_frames(mods):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, state_mod.Solver.FAILED, [1, 2, 3, 4, 5])
    # Resumed from the checkpoint at frame 2, first seen at frame 3.
    f.poll(protocol.STATUS_BUSY, 3)
    assert f.state.solver == state_mod.Solver.RUNNING
    assert f.queued() == [3], (f.queued(), f.backend.frames)
    assert f.record == set()
    assert "DoClearFetchedRecord" in f.kinds
    # The run goes past the frame the crash had reached.
    for frame in (4, 5):
        with f.runner._anim_lock:
            f.runner._anim_frames.clear()
        f.poll(protocol.STATUS_BUSY, frame)
        assert f.queued() == [frame], (frame, f.backend.frames)
    assert f.backend.frames == [3, 4, 5]


@pytest.mark.parametrize("solver", ["READY", "RESUMABLE"])
def test_outside_run_after_a_finished_run_shows_its_frames(mods, solver):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, getattr(state_mod.Solver, solver), [1, 2, 3, 4, 5])
    f.poll(protocol.STATUS_BUSY, 1)
    assert f.queued() == [1]
    assert f.record == set()


def test_outside_run_ends_a_fetch_all_in_flight(mods):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, state_mod.Solver.FAILED, [1, 2, 3],
                 activity=state_mod.Activity.FETCHING, fetch_id=7)
    f.poll(protocol.STATUS_BUSY, 2)
    assert f.state.activity == state_mod.Activity.IDLE
    assert f.state.error
    assert f.record == set()


@pytest.mark.parametrize("solver", ["RUNNING", "NO_DATA"])
def test_a_run_already_followed_keeps_its_frames(mods, solver):
    # The add-on's own run (RUNNING), or a run met on the first answer of a
    # connection (NO_DATA): nothing says the frames fetched are another run's.
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, getattr(state_mod.Solver, solver), [1, 2])
    with f.runner._anim_lock:
        f.runner._anim_frames.clear()
    f.poll(protocol.STATUS_BUSY, 3)
    assert f.queued() == [3]
    assert f.record == {1, 2}
    assert "DoClearFetchedRecord" not in f.kinds
    assert sorted(f.runner._fetched) == [1, 2, 3]
