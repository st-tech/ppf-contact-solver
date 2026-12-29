# File: addon_host_tests/_foreign_run_refetches_frames_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run this add-on did not start, seen at work over a project the add-on
# shows waiting for a build or building, rewrites the frames the runner
# holds as fetched.
#
# Another client's upload cleared the scene's record of fetched frames, but
# the runner's own list kept the replaced upload's frames, and a run met next
# from NO_BUILD or BUILDING (that client building and running) was not taken
# for a run started outside: the live fetch then refused each of its frames
# below the last one fetched as going back, and skipped the frames the list
# named. The same holds for a build and run by another client over this
# add-on's own upload-only transfer, with no change of upload. Both drop the
# runner's list as an accepted Run does.
#
# Covers, with the real reducer and the real runner's live fetch against a
# stand-in backend:
#   * another client's upload drops the runner's list with the record;
#   * a run met from NO_BUILD or BUILDING drops the runner's list, the
#     animation and the record, and its frames are fetched live;
#   * a run met on a connection's first answer (NO_DATA) keeps them.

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
    def __init__(self, mods, solver, fetched, upload="u1"):
        state_mod, _events, _transitions, runner_mod, _protocol = mods
        self.mods = mods
        self.state = state_mod.AppState(
            phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
            solver=solver, remote_root=ROOT, server_upload_id=upload,
            known_upload_id=upload, frame=0)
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

    def poll(self, status, frame, upload="u1", initialized=True):
        _state, events, transitions, _runner, protocol = self.mods
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": upload,
                "status": status, "frame": frame, "initialized": initialized,
                "root": ROOT}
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

    def take(self):
        """The frames queued for the pump, which then takes them."""
        with self.runner._anim_lock:
            frames = [f[0] for f in self.runner._anim_frames]
            self.runner._anim_frames.clear()
        return frames



def test_foreign_upload_drops_the_runners_list(mods):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, state_mod.Solver.READY, [1, 2, 3, 4, 5])
    f.poll(protocol.STATUS_NO_BUILD, 0, upload="u2")
    assert f.record == set()
    assert f.runner._fetched == []
    # That client builds and runs; its frames are fetched live.
    f.poll(protocol.STATUS_BUILDING, 0, upload="u2")
    for frame in (1, 2):
        f.poll(protocol.STATUS_BUSY, frame, upload="u2")
        assert f.take() == [frame], (frame, f.backend.frames)
    assert f.backend.frames == [1, 2]


@pytest.mark.parametrize("solver", ["NO_BUILD", "BUILDING"])
def test_run_met_from_no_build_or_building_shows_its_frames(mods, solver):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, getattr(state_mod.Solver, solver), [1, 2, 3, 4, 5])
    f.poll(protocol.STATUS_BUSY, 2)
    assert f.take() == [2], f.backend.frames
    assert f.record == set()
    assert "DoClearFetchedRecord" in f.kinds


def test_run_met_on_first_answer_keeps_its_frames(mods):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, state_mod.Solver.NO_DATA, [1, 2])
    f.poll(protocol.STATUS_BUSY, 3)
    assert f.take() == [3]
    assert f.record == {1, 2}
    assert sorted(f.runner._fetched) == [1, 2, 3]
