# File: addon_host_tests/_fetch_refused_until_resume_discards_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A resumed run keeps the earlier run's frames after its resume point on disk
# until the solver has set the scene up (it discards them then, just before
# it reports itself initialized). The answer to a resume names the resume
# point as its frame, so a run resumed from frame 2 reads BUSY at frame 2
# from the start. Read as RUNNING there, it let a Fetch All through (the
# panel greys Fetch out then; the MCP tool and the scripting API do not):
# the fetch counted the frames on disk, fetched the earlier run's frames 3
# to 5 and took them as fetched. Once the solver had replaced them, the live
# fetch skipped the resumed run's frame 3 as fetched, and the earlier run's
# frames stayed on screen. A run is shown starting until it reports itself
# initialized, so the fetch is refused, as it is while any run starts.
#
# Covers, with the real reducer and the real runner's fetch against a
# stand-in backend that serves files from a directory:
#   * the answer to a resume shows the run starting until it is initialized;
#   * a Fetch All asked for then is refused, and the resumed run's first
#     frame past its resume point is fetched live once the solver wrote it.

from __future__ import annotations

import os

import numpy
import pytest

from conftest import load_addon_module

OLD, NEW = 1.0, 2.0


@pytest.fixture(scope="module")
def mods():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.effect_runner"),
            load_addon_module("core.protocol"))


class Backend:
    """Serves the files of a directory, zeros for anything not there."""

    backend_type = "linux_native"

    def __init__(self):
        self.got = []

    def receive_data(self, path, project, chunk_size=None, **_):
        name = os.path.basename(path)
        if name.startswith("vert_") and os.path.exists(path):
            with open(path, "rb") as f:
                data = f.read()
            self.got.append((int(name[5:-4]), float(numpy.frombuffer(data, numpy.float32)[0])))
            return data
        return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()


class Engine:
    def __init__(self, state):
        self.state = state
        self.events = []

    def dispatch(self, event):
        self.events.append(event)


def write_frame(out, i, value):
    with open(os.path.join(out, f"vert_{i}.bin"), "wb") as f:
        f.write(numpy.full((1, 3), value, dtype=numpy.float32).tobytes())


class Resumer:
    """The reducer and the runner over a run that reached frame 5."""

    def __init__(self, mods, root):
        state_mod, _events, _transitions, runner_mod, _protocol = mods
        self.mods = mods
        self.root = str(root)
        self.out = os.path.join(self.root, "session", "output")
        os.makedirs(self.out)
        for i in range(1, 6):
            write_frame(self.out, i, OLD)
        self.state = state_mod.AppState(
            phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
            solver=state_mod.Solver.RESUMABLE, remote_root=self.root,
            server_upload_id="u1", known_upload_id="u1", frame=5)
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
        self.runner.set_fetched_frames([1, 2, 3, 4, 5])

    def answer(self, frame, initialized, answers_start=False):
        _s, events, _t, _r, protocol = self.mods
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": protocol.STATUS_BUSY, "frame": frame,
                "initialized": initialized, "loaded": True, "root": self.root}
        self.runner._response_cache.record(resp)
        return self.dispatch(events.ServerPolled(response=resp, answers_start=answers_start))

    def dispatch(self, event):
        _s, _e, transitions, _r, _p = self.mods
        self.state, effects = transitions.transition(self.state, event)
        self.runner._engine.state = self.state
        for e in effects:
            if type(e).__name__ not in ("DoLog", "DoQuery", "DoClearFetchedRecord",
                                        "DoRedrawUI"):
                self.runner.execute(e)
        return effects

    def work(self):
        """Run the worker's queued jobs, then the reports they made."""
        engine = self.runner._engine
        while self.runner._cmd_queue or engine.events:
            while self.runner._cmd_queue:
                fn, args, *_ = self.runner._cmd_queue.pop(0)
                fn(*args)
            reports, engine.events = engine.events, []
            for event in reports:
                if type(event).__name__ != "ProgressUpdated":
                    self.dispatch(event)

    def queued(self):
        with self.runner._anim_lock:
            return [(f[0], float(f[1][0][0])) for f in self.runner._anim_frames]


def test_fetch_all_refused_until_the_resumed_run_discards(mods, tmp_path):
    state_mod, events, _t, _r, _p = mods
    r = Resumer(mods, tmp_path)
    r.dispatch(events.ResumeRequested(from_frame=2, fetched=(1, 2)))
    # The answer to the resume: the run is loading from frame 2.
    r.answer(2, initialized=False, answers_start=True)
    assert r.state.solver == state_mod.Solver.STARTING
    # A Fetch All asked for by a caller that does not check the panel's
    # state (MCP, the scripting API).
    effects = r.dispatch(events.FetchRequested(fetch_id=1, fetched=(1, 2)))
    assert effects == [] and r.state.activity == state_mod.Activity.IDLE
    r.work()
    # Nothing of the earlier run past the resume point is downloaded.
    assert r.backend.got == [], r.backend.got
    # The solver discards frames 3 to 5, initializes and writes its frame 3.
    for i in (3, 4, 5):
        os.remove(os.path.join(r.out, f"vert_{i}.bin"))
    write_frame(r.out, 3, NEW)
    with r.runner._anim_lock:
        r.runner._anim_frames.clear()
    r.answer(3, initialized=True)
    assert r.state.solver == state_mod.Solver.RUNNING
    r.work()
    assert r.queued() == [(3, NEW)], (r.queued(), r.backend.got)
    assert sorted(r.runner._fetched) == [1, 2, 3]


def test_initialized_resumed_run_reads_running(mods, tmp_path):
    state_mod, events, _t, _r, _p = mods
    r = Resumer(mods, tmp_path)
    r.dispatch(events.ResumeRequested(from_frame=2, fetched=(1, 2)))
    r.answer(2, initialized=True, answers_start=True)
    assert r.state.solver == state_mod.Solver.RUNNING
    # Running, the run's frames come by the live fetch: a Fetch All is
    # refused, as the panel's Fetch is greyed out then.
    effects = r.dispatch(events.FetchRequested(fetch_id=1, fetched=(1, 2)))
    assert effects == [] and r.state.activity == state_mod.Activity.IDLE
