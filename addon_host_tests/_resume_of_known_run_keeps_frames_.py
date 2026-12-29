# File: addon_host_tests/_resume_of_known_run_keeps_frames_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run the add-on did not start, resumed from the run its fetched frames are
# of, rewrites only the frames after the point it resumed from. Where the
# server names that run's parent (``run_parent_id``) and the frame it started
# from (``run_start_frame``), the add-on keeps the frames up to that point and
# drops those after it; before, it dropped them all, and Fetch All downloaded
# every one again.
#
# Covers, with the real reducer and the real runner against a stand-in
# backend and scene record:
#   * a run named over the run watched, resumed from it, keeps the frames up
#     to its start in the runner's list and the record, and fetches its own
#     after it live;
#   * the same over the record a scene was saved with (a connection's first
#     answer);
#   * a parent other than the run known, an answer missing either field (a
#     server that predates them), and another client's upload in the same
#     answer drop everything as before;
#   * the runner's step on the scene's record: it drops the frames after the
#     start, stamps what it keeps with the new run, and clears a record of
#     another project.

from __future__ import annotations

import sys
import types

import pytest

from conftest import load_addon_module

ROOT = "/r"
A = "aaaaaaaaaaaa"
B = "bbbbbbbbbbbb"
C = "cccccccccccc"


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
    the scene's record of fetched frames, ``record_run`` for its stamp."""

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
        self.record_run = saved_run
        self.runner._clear_scene_fetched_record = self._clear_record
        self.runner._keep_scene_fetched_up_to = self._keep_record
        self.kinds = []

    def _clear_record(self):
        self.record = set()

    def _keep_record(self, upto, run):
        self.record = {f for f in self.record if f <= upto}
        self.record_run = run
        return sorted(self.record)

    def dispatch(self, event):
        _state, _events, transitions, _runner, _protocol = self.mods
        self.state, effects = transitions.transition(self.state, event)
        self.runner._engine.state = self.state
        self.kinds = [type(e).__name__ for e in effects]
        for e in effects:
            if type(e).__name__ not in ("DoLog", "DoQuery"):
                self.runner.execute(e)
        while self.runner._cmd_queue:
            fn, args, *_ = self.runner._cmd_queue.pop(0)
            fn(*args)

    def poll(self, status, frame, run, parent=None, start=None, upload="u1"):
        _state, events, _transitions, _runner, protocol = self.mods
        resp = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": upload,
                "status": status, "frame": frame, "initialized": True,
                "root": ROOT, "run_id": run}
        if parent is not None:
            resp["run_parent_id"] = parent
        if start is not None:
            resp["run_start_frame"] = start
        self.runner._response_cache.record(resp)
        self.dispatch(events.ServerPolled(response=resp))

    def take(self):
        """The frames queued for the pump, which then takes them."""
        with self.runner._anim_lock:
            frames = [f[0] for f in self.runner._anim_frames]
            self.runner._anim_frames.clear()
        return frames


def test_resume_of_the_run_watched_keeps_frames_up_to_its_start(mods):
    state_mod, _, _, _, protocol = mods
    f = Follower(mods, [], solver=state_mod.Solver.RUNNING)
    f.poll(protocol.STATUS_BUSY, 5, run=A, parent="", start=0)
    f.take()
    f.record = {1, 2, 3, 4, 5}
    f.runner.set_fetched_frames([1, 2, 3, 4, 5])
    # A notebook resumed from frame 2 right after the run ended.
    f.poll(protocol.STATUS_BUSY, 3, run=B, parent=A, start=2)
    assert "DoClearFetchedRecord" not in f.kinds
    assert "DoKeepFetchedUpTo" in f.kinds
    assert f.record == {1, 2}
    assert f.record_run == B
    # Frame 3 is the new run's, fetched live.
    assert f.take() == [3], f.backend.frames
    assert sorted(f.runner._fetched) == [1, 2, 3]
    assert f.state.known_run_id == B


def test_saved_record_of_the_parent_keeps_frames_up_to_the_start(mods):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3, 4], saved_run=A)
    f.poll(protocol.STATUS_RESUMABLE, 4, run=B, parent=A, start=3)
    assert f.record == {1, 2, 3}
    assert sorted(f.runner._fetched) == [1, 2, 3]
    assert f.record_run == B


@pytest.mark.parametrize("parent, start", [
    (C, 2),       # resumed from a run no answer named
    ("", 2),      # a fresh start, or a parent the server cannot name
    (A, None),    # no start frame
    (None, None), # a server that predates both fields
])
def test_other_lineage_or_missing_fields_drop_everything(mods, parent, start):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3, 4], saved_run=A)
    f.poll(protocol.STATUS_RESUMABLE, 4, run=B, parent=parent, start=start)
    assert "DoClearFetchedRecord" in f.kinds
    assert "DoKeepFetchedUpTo" not in f.kinds
    assert f.record == set()
    assert f.runner._fetched == []


def test_another_clients_upload_drops_everything(mods):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run=A)
    f.poll(protocol.STATUS_RESUMABLE, 3, run=A, upload="u1")
    f.poll(protocol.STATUS_RESUMABLE, 3, run=B, parent=A, start=2, upload="u9")
    assert "DoClearFetchedRecord" in f.kinds
    assert f.record == set()


def test_same_run_named_again_changes_nothing(mods):
    _, _, _, _, protocol = mods
    f = Follower(mods, [1, 2, 3], saved_run=A)
    f.poll(protocol.STATUS_RESUMABLE, 3, run=A, parent=C, start=1)
    assert f.kinds == []
    assert f.record == {1, 2, 3}


class _Item:
    def __init__(self, value, project, run):
        self.value, self.project, self.run = value, project, run


class _Record(list):
    def remove(self, i):  # Blender's CollectionProperty.remove takes an index
        del self[i]


class _SceneState:
    def __init__(self, items, current=True):
        self.fetched_frame = _Record(items)
        self.current = current

    def convert_fetched_frames_to_list(self):
        return [i.value for i in self.fetched_frame] if self.current else []

    def clear_fetched_frames(self):
        self.fetched_frame.clear()


@pytest.fixture
def scene_state(mods, monkeypatch, tmp_path):
    holder = {}
    groups = types.ModuleType("blender_addon.models.groups")
    groups.has_addon_data = lambda scene: True
    groups.get_addon_data = lambda scene: types.SimpleNamespace(
        state=getattr(scene, "state", None) or holder["state"])
    load_addon_module("core.state")
    if "blender_addon.models" not in sys.modules:
        pkg = types.ModuleType("blender_addon.models")
        pkg.__path__ = []
        monkeypatch.setitem(sys.modules, "blender_addon.models", pkg)
    monkeypatch.setitem(sys.modules, "blender_addon.models.groups", groups)
    monkeypatch.setattr(sys.modules["bpy"], "context",
                        types.SimpleNamespace(scene=object()), raising=False)
    # The runner drops the statistics of the frames it drops from the record,
    # which reads the .blend's cache folder: an empty one under tmp_path.
    monkeypatch.setattr(sys.modules["bpy"], "data", types.SimpleNamespace(
        scenes=holder.setdefault("others", []),
        filepath=str(tmp_path / "scene.blend")), raising=False)
    return holder


def _runner(mods):
    _, _, _, runner_mod, _ = mods
    state_mod = mods[0]
    r = runner_mod.EffectRunner(Engine(state_mod.AppState()))
    r.stop()
    r._worker.join(2.0)
    return r


def test_runner_trims_and_stamps_the_scene_record(mods, scene_state):
    _, _, _, _, _ = mods
    effects = load_addon_module("core.effects")
    state = _SceneState([_Item(n, "p", A) for n in (1, 4, 2, 5, 3)])
    scene_state["state"] = state
    r = _runner(mods)
    r.execute(effects.DoKeepFetchedUpTo(frame=3, run=B))
    assert [i.value for i in state.fetched_frame] == [1, 2, 3]
    assert {i.run for i in state.fetched_frame} == {B}
    assert sorted(r._fetched) == [1, 2, 3]


def test_runner_clears_a_record_of_another_project(mods, scene_state):
    effects = load_addon_module("core.effects")
    state = _SceneState([_Item(n, "q", A) for n in (1, 2)], current=False)
    scene_state["state"] = state
    r = _runner(mods)
    r.execute(effects.DoKeepFetchedUpTo(frame=3, run=B))
    assert list(state.fetched_frame) == []
    assert r._fetched == []


def test_runner_clears_the_other_scenes_records_of_the_project(mods, scene_state):
    effects = load_addon_module("core.effects")
    scene_state["state"] = _SceneState([_Item(1, "p", A)])
    same = _SceneState([_Item(1, "p", A)])
    other = _SceneState([_Item(1, "q", A)])
    scene_state["others"].extend(
        types.SimpleNamespace(state=s) for s in (same, other))
    r = _runner(mods)
    r._project_name = "p"
    r.execute(effects.DoKeepFetchedUpTo(frame=1, run=B))
    assert list(same.fetched_frame) == []
    assert [i.value for i in other.fetched_frame] == [1]
