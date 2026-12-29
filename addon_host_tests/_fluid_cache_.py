# File: _fluid_cache_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""The fetched frames of the Fluid Simulator on disk: how a frame is taken
from the fetch worker, what a clear, a resume, another run and a first save do
to the files, and that a run with a simulator never misses a frame's file in
silence.

Run with: python3 -m pytest addon_host_tests/_fluid_cache_.py
"""

import os
import types

import numpy as np
import pytest

from conftest import load_addon_module

ff = load_addon_module("core.fluid_frame")
fc = load_addon_module("core.fluid_cache")
runner_mod = load_addon_module("core.effect_runner")
synthetic = load_addon_module("debug.synthetic_fluid")

SCENE = synthetic.session_toml(["Air"], 0.05)


@pytest.fixture
def cache(monkeypatch, tmp_path):
    folder = tmp_path / "data" / "scene"
    monkeypatch.setattr(fc, "get_pc2_dir", lambda: str(folder))
    monkeypatch.setattr(fc, "bpy", types.SimpleNamespace(
        data=types.SimpleNamespace(filepath="", scenes=[], objects=[])))
    fc._bump()
    yield types.SimpleNamespace(folder=folder / fc.FOLDER)
    fc._bump()


def blob(time=0.0):
    return ff.encode([synthetic.vortex_ring(ff, time, cell=0.05, half_blocks=2)])


def fetch(n, scene=SCENE, epoch=0):
    fc.commit(fc.stage(fc.directory(), n, epoch, scene, blob(0.05 * n)))


def files(cache):
    return sorted(p.name for p in cache.folder.iterdir())


def test_a_frame_shows_only_once_it_is_applied(cache):
    staged = fc.stage(fc.directory(), 3, 0, SCENE, blob())
    assert fc.listing().frames == [] and fc.shown_frame(3) is None
    fc.commit(staged)
    assert fc.listing().frames == [3]
    assert fc.load_scene().names == ["Air"]
    assert not [n for n in files(cache) if n.startswith(".")]


def test_a_dropped_frame_leaves_no_file(cache):
    staged = fc.stage(fc.directory(), 3, 0, SCENE, blob())
    fc.discard(staged)
    assert files(cache) == []


def test_a_damaged_frame_is_refused_and_leaves_no_file(cache):
    with pytest.raises(ff.FluidFrameError):
        fc.stage(fc.directory(), 1, 0, SCENE, blob()[:-7])
    two = synthetic.session_toml(["Air", "Steam"], 0.05)
    with pytest.raises(fc.FluidCacheError, match="2"):
        fc.stage(fc.directory(), 1, 0, two, blob())
    assert not cache.folder.exists() or files(cache) == []


def test_a_live_fetch_skips_frames_and_the_nearest_earlier_one_shows(cache):
    fetch(2)
    fetch(6)
    assert [fc.shown_frame(n) for n in (0, 1, 2, 5, 6, 60)] == [None, None, 2, 2, 6, 6]
    # Fetch All brings the rest.
    fetch(4)
    assert fc.shown_frame(5) == 4


def test_a_resume_drops_the_later_frames(cache):
    for n in (1, 2, 3, 4):
        fetch(n)
    top = fc.extents()[0].upper.copy()
    fc.drop_frames_after(2)
    assert fc.listing().frames == [1, 2]
    assert fc.extents()[0].upper[1] <= top[1]
    generation = fc.generation()
    fc.drop_frames_after(2)
    assert fc.generation() == generation


def test_a_clear_empties_the_folder(cache):
    fetch(1)
    fc.stage(fc.directory(), 2, 0, SCENE, blob())
    fc.clear_fluid_cache()
    assert files(cache) == [] and fc.load_scene() is None
    fetch(1)
    assert files(cache) == ["fluid_1.bin", "fluid_sim.toml"]


def test_another_runs_simulators_drop_the_frames(cache):
    fetch(1)
    fetch(2)
    other = synthetic.session_toml(["Steam"], 0.05)
    fetch(3, scene=other)
    assert fc.listing().frames == [3] and fc.load_scene().names == ["Steam"]


def test_what_an_earlier_version_fetched_asks_for_a_new_run(cache):
    old = bytearray(blob())
    old[8:12] = (1).to_bytes(4, "little")
    with pytest.raises(ff.FluidFrameError, match="Run the simulation again"):
        fc.stage(fc.directory(), 1, 0, SCENE, bytes(old))
    with pytest.raises(fc.FluidCacheError, match="Run the simulation again"):
        fc.stage(fc.directory(), 1, 0, SCENE.replace(b"version = 2", b"version = 1"), blob())


def test_a_first_save_moves_the_frames(cache, monkeypatch, tmp_path):
    unsaved = tmp_path / "unsaved"
    kept = fc.get_pc2_dir
    monkeypatch.setattr(fc, "unsaved_dir", lambda: str(unsaved))
    monkeypatch.setattr(fc, "get_pc2_dir", lambda: str(unsaved))
    fetch(1)
    late = fc.stage(fc.directory(), 2, 0, SCENE, blob())
    monkeypatch.setattr(fc, "get_pc2_dir", kept)
    fc.migrate_fluid_on_save()
    assert fc.listing().frames == [1]
    # A frame that was in flight arrives in the new folder too.
    fc.commit(late)
    assert fc.listing().frames == [1, 2]


def test_a_file_with_frames_of_its_own_keeps_them(cache, monkeypatch, tmp_path):
    unsaved = tmp_path / "unsaved"
    fetch(5)
    (unsaved / fc.FOLDER).mkdir(parents=True)
    (unsaved / fc.FOLDER / "fluid_1.bin").write_bytes(blob())
    monkeypatch.setattr(fc, "unsaved_dir", lambda: str(unsaved))
    fc.migrate_fluid_on_save()
    assert fc.listing().frames == [5]


# ---------------------------------------------------------------------------
# The fetch
# ---------------------------------------------------------------------------


class Backend:
    backend_type = "linux_native"

    def __init__(self, stored):
        self.stored, self.asked = stored, []

    def receive_data(self, path, project, chunk_size=None, **_):
        self.asked.append(path)
        name = os.path.basename(path)
        if name not in self.stored:
            raise RuntimeError("Server error: File not found")
        return self.stored[name]


@pytest.fixture
def runner(cache):
    r = runner_mod.EffectRunner(types.SimpleNamespace(dispatch=lambda event: None, state=None))
    r.stop()
    r._worker.join(2.0)
    r._project_name = "p"
    r._fluid_target = fc.directory()
    return r


def test_the_session_says_whether_there_is_a_simulator(runner):
    runner._backend = Backend({})
    assert runner._ensure_fluid_scene("/r", runner._fetched, runner._anim_epoch) == b""
    runner._ensure_fluid_scene("/r", runner._fetched, runner._anim_epoch)
    assert len(runner._backend.asked) == 1, "asked once per upload"


def test_a_missing_frame_file_of_a_run_with_a_simulator_is_an_error(runner):
    runner._backend = Backend({"fluid_sim.toml": SCENE})
    scene = runner._ensure_fluid_scene("/r", runner._fetched, runner._anim_epoch)
    assert scene == SCENE
    with pytest.raises(RuntimeError, match="fluid_4.bin"):
        runner._stage_fluid_frame("/r", 4, scene, 0, None)


def test_an_unreadable_scene_file_is_an_error(runner):
    runner._backend = Backend({})
    runner._backend.receive_data = lambda *a, **k: (_ for _ in ()).throw(OSError("line cut"))
    with pytest.raises(RuntimeError, match="line cut"):
        runner._ensure_fluid_scene("/r", runner._fetched, runner._anim_epoch)


def test_emptying_the_queue_removes_the_staged_files(runner, cache):
    runner._backend = Backend({"fluid_4.bin": blob()})
    runner._anim_fluid[4] = runner._stage_fluid_frame("/r", 4, SCENE, 0, None)
    assert files(cache)
    with runner._anim_lock:
        runner._drop_staged_fluid()
    assert files(cache) == [] and runner.take_fluid_frame(4) is None


def test_the_work_of_the_fetched_frames_is_put_together(cache):
    from dataclasses import replace

    ring = synthetic.vortex_ring(ff, 0.0, cell=0.05, half_blocks=2)
    works = {1: ff.Work(9, 200, 1e-5, 0.5, 2, 90, 0.5), 2: ff.Work(7, 30, 2e-5, 1e-3, 1, 100, 0.25)}
    # The later frame first: the last one is by number.
    for n in (2, 1):
        staged = fc.stage(fc.directory(), n, 0, SCENE, ff.encode([replace(ring, work=works[n])]))
        fc.commit(staged)
        fc.extents()
    run = fc.extents()[0]
    last = run.work
    assert (last.last_iterations, last.most_iterations, last.cut_short, last.blocks) == (7, 200, 3, 100)
    assert (last.most_residual, last.seconds) == (0.5, 0.25)
    assert last.last_residual == pytest.approx(2e-5) and run.cell == 0.05
    assert run.by_level.sum() == len(ring.blocks)


# --- the surfaces that block the air ---

fs = load_addon_module("core.fluid_surface")
NONE = 0xFFFFFFFF


def session(moving=True, still=True):
    """A session with a cloth triangle of sim 0, one with no sim, a collider
    that moves (among the solver's vertices) and one at rest."""
    out = {"fluid_sim.toml": SCENE,
           "vertex_sim.bin": np.array([0] * 3 + [NONE] * 3 + [0] * 3, "<u4").tobytes(),
           "collision_vertex_sim.bin": np.array([NONE] * 3 + [0] * 3 if still else [], "<u4").tobytes(),
           "displacement.bin": np.array([[0, 0, 0], [0, 5, 0]], "<f8").tobytes()}
    if moving:
        out["tri.bin"] = np.arange(9).astype("<u8").tobytes()
    if still:
        out |= {"static_vert.bin": np.arange(18).astype("<f8").tobytes(),
                "static_vert_dmap.bin": np.array([0, 0, 0, 1, 1, 1], "<u4").tobytes(),
                "static_tri.bin": np.arange(6).astype("<u8").tobytes()}
    return out


VERT = np.arange(27, dtype=np.float32).reshape(9, 3)


def test_the_surfaces_are_those_of_the_simulators(runner):
    runner._backend = Backend(session())
    got = runner._ensure_fluid_surfaces("/r", SCENE, runner._fetched, runner._anim_epoch)
    assert got.vertices.tolist() == [0, 1, 2, 6, 7, 8]
    assert got.triangles.tolist() == [[0, 1, 2], [3, 4, 5]] and got.sim.tolist() == [0, 0]
    # Placed by its group's offset.
    assert got.still_points.tolist() == [[9, 15, 11], [12, 18, 14], [15, 21, 17]]
    assert got.still_triangles.tolist() == [[0, 1, 2]]
    asked = len(runner._backend.asked)
    runner._ensure_fluid_surfaces("/r", SCENE, runner._fetched, runner._anim_epoch)
    assert len(runner._backend.asked) == asked, "asked once per upload"
    back = fs.decode(got.encoded, "surfaces.npz")
    assert back.encoded == got.encoded
    assert np.array_equal(back.points(got.frame_bytes(VERT, "v"), "s"), VERT[[0, 1, 2, 6, 7, 8]])


@pytest.mark.parametrize("moving,still", [(False, True), (True, False), (False, False)])
def test_a_scene_may_lack_cloth_or_colliders(runner, moving, still):
    runner._backend = Backend(session(moving, still))
    got = runner._ensure_fluid_surfaces("/r", SCENE, runner._fetched, runner._anim_epoch)
    assert (len(got.triangles), len(got.still_triangles)) == (2 * moving, int(still))


def test_surfaces_that_do_not_fit_are_refused(runner):
    parts = session()
    for name, blob in (("tri.bin", np.array([0, 1, 9], "<u8").tobytes()),
                       ("static_vert.bin", b"123"), ("vertex_sim.bin", None)):
        runner._backend = Backend({k: v for k, v in (parts | {name: blob}).items() if v is not None})
        with pytest.raises(fs.FluidSurfaceError, match=name.split(".")[0]):
            runner._ensure_fluid_surfaces("/r", SCENE, runner._fetched, runner._anim_epoch)
    got = fs.collect(SCENE, lambda *name: parts.get(name[-1]))
    with pytest.raises(fs.FluidSurfaceError, match="vertex 8"):
        got.frame_bytes(VERT[:4], "vert_1.bin")
    with pytest.raises(fs.FluidSurfaceError):
        got.points(b"\0" * 11, "surface_1.bin")


def test_the_surfaces_live_and_go_with_their_frames(cache):
    parts = session()
    surfaces = fs.collect(SCENE, lambda *name: parts.get(name[-1]))

    def bring(n, surfaces=surfaces):
        fc.commit(fc.stage(fc.directory(), n, 0, SCENE, blob(), surfaces, VERT + n))

    # Frames fetched before surfaces were kept stay, and have none.
    fetch(1)
    assert fc.load_surfaces(fc.directory()) is None
    bring(2)
    bring(3)
    assert fc.listing().frames == [1, 2, 3]
    assert files(cache) == ["fluid_1.bin", "fluid_2.bin", "fluid_3.bin", "fluid_sim.toml",
                            "surface_2.bin", "surface_3.bin", "surfaces.npz"]
    fc.drop_frames_after(2)
    assert "surface_3.bin" not in files(cache) and "surface_2.bin" in files(cache)
    # Another mesh is another run, though its simulators are the same.
    parts["tri.bin"] = np.arange(3).astype("<u8").tobytes()
    bring(4, fs.collect(SCENE, lambda *name: parts.get(name[-1])))
    assert fc.listing().frames == [4]
    staged = fc.stage(fc.directory(), 5, 0, SCENE, blob(), surfaces, VERT)
    fc.discard(staged)
    fc.clear_fluid_cache()
    assert files(cache) == []


def test_only_the_frame_asked_for_keeps_its_coarse_copy(cache):
    fetch(1)
    fetch(2)
    for n in (1, 2, 1):
        frame = fc.load_frame(n)[0]
        ff.coarsened(frame, len(frame.blocks) // 2)
        other = fc.load_frame(3 - n)[0]
        assert other._coarse is None and frame._coarse is None
    frame = fc.load_frame(1)[0]
    ff.coarsened(frame, len(frame.blocks) // 2)
    assert fc.load_frame(1)[0]._coarse is not None
