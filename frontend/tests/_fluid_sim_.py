# File: frontend/tests/_fluid_sim_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The Fluid Simulator's data layer, without a solver: what the scene API takes
# and refuses, the session files it writes, the vertices each sim is given in
# a built scene, the add-on's payload, and the reader of the solver's frames.
#
# Two sets of files under crates/ppf-cts-solver/testdata/fluid_sim tie this to
# the solver. The session there must be what the frontend writes, and the
# solver's test loads it. The frame there must be what the solver writes, which
# its test checks, and it is read here.

from __future__ import annotations

import shutil
import struct
import sys
import tomllib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from frontend import _rust  # noqa: F401
    from frontend._asset_ import AssetManager
    from frontend._decoder_ import ParamDecoder
    from frontend._fluid_sim_ import (
        NO_SIM,
        FluidFrame,
        FluidSimManager,
        read_frame,
        read_session_frame,
        resolve_sims,
        strand_notes,
        write_session,
    )
    from frontend._mesh_ import MeshManager
    from frontend._plot_ import PlotManager
    from frontend._scene_ import Scene
    from frontend._session_inspect_ import SessionGet
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )

TESTDATA = REPO_ROOT / "crates" / "ppf-cts-solver" / "testdata" / "fluid_sim"
SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_fluid_sim"

TET_V = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


@pytest.fixture
def scratch():
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    SCRATCH_ROOT.mkdir(parents=True)
    try:
        yield SCRATCH_ROOT
    finally:
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


@pytest.fixture
def scene(scratch):
    asset = AssetManager()
    mesh = MeshManager(str(scratch / "cache"))
    V, F = mesh.square(res=4)
    asset.add.tri("sheet", V, F)
    V, F = mesh.box(0.5, 0.5, 0.5)
    asset.add.tri("box", V, F)
    V, E = mesh.line([0, 0, 0], [1, 0, 0], 8)
    asset.add.rod("rod", V, E)
    return Scene("fluid_sim", PlotManager(), asset)


# --- the scene API ------------------------------------------------------------


def test_the_defaults_are_the_documented_ones():
    manager = FluidSimManager()
    assert manager.empty
    sim = manager.add()
    assert sim.settings == {
        "name": "Fluid", "cell_size": 0.02, "max_cells": 4_000_000, "air_density": 1.2,
        "wind": (0.0, 0.0, 0.0), "vorticity": 0.0, "detail": 1.0, "surface_cells": 4, "levels": 11, "rebuild_every": 4,
        "max_iterations": 200, "residual": 1e-4, "residual_speed": 0.0, "sweeps": 2,
        "stop_unsolved": False, "two_way": True,
    }
    sim.emitter(TET_V, TET_F)
    (e,) = sim.emitters
    assert e["velocity"] == (0.0, 0.0, 0.0)
    assert (e["start"], e["end"], e["t0"], e["dt"]) == (0.0, -1.0, 0.0, 1 / 60)
    np.testing.assert_array_equal(e["transform"], np.eye(3, 4)[None])
    assert not manager.empty
    assert manager.clear().empty


@pytest.mark.parametrize("key, values", [
    ("cell_size", [0, -1, np.nan, np.inf, 1e-60, 1e60, "a", None, True]),
    ("max_cells", [511, 2_000_000_001, 1000.0, "many", True]),
    ("air_density", [0, -1, np.nan]),
    ("wind", [3.0, (0, 0), (0, 0, np.nan), (0, 0, 0, 0)]),
    ("vorticity", [-0.1, 1.1, np.nan]),
    ("detail", [0.0, 0.09, 10.1, np.nan]),
    ("surface_cells", [2, 65, 4.0]),
    ("levels", [0, 12, 3.0]),
    ("rebuild_every", [0, 101, 4.0]),
    ("max_iterations", [0, 10_001, 5.0]),
    ("residual", [0.0, 9e-7, 0.11, np.nan]),
    ("residual_speed", [-0.1, np.inf]),
    ("sweeps", [0, 17]),
    ("stop_unsolved", [1, None]),
    ("two_way", [0, "no"]),
])
def test_a_setting_out_of_range_is_refused_by_name(key, values):
    for value in values:
        manager = FluidSimManager()
        with pytest.raises(ValueError, match=f"fluid sim 'air': {key}"):
            manager.add("air", **{key: value})
        assert manager.empty


def test_a_name_is_non_empty_and_unique():
    manager = FluidSimManager()
    manager.add("air")
    with pytest.raises(ValueError, match="already a fluid sim named 'air'"):
        manager.add("air")
    for name in ("", "  ", 3):
        with pytest.raises(ValueError, match="non-empty name"):
            manager.add(name)


def test_an_object_joins_one_sim_only():
    manager = FluidSimManager()
    a = manager.add("a").influence("sheet", "ball").influence("sheet")
    assert a.objects == ["sheet", "ball"]
    with pytest.raises(ValueError, match="'ball' is already influenced by fluid sim 'a'.*'b'"):
        manager.add("b").influence("ball")
    with pytest.raises(TypeError, match="named by a str"):
        a.influence(["sheet"])


@pytest.mark.parametrize("change, match", [
    ({"velocity": (0, np.nan, 0)}, "velocity"),
    ({"start": -1}, "start"),
    ({"start": 2, "end": 1}, "end is 1.0, not after its start 2.0"),
    ({"end": 0}, "end is 0.0"),
    ({"end": np.nan}, "end"),
    ({"dt": 0}, "dt"),
    ({"t0": np.inf}, "t0"),
    ({"transforms": np.eye(4)[None]}, r"transforms has shape \(1, 4, 4\)"),
    ({"transforms": np.eye(3, 4)}, "transforms has shape"),
    ({"transforms": np.zeros((0, 3, 4))}, "transforms has shape"),
    ({"transforms": np.full((1, 3, 4), np.nan)}, "transforms holds a value"),
    ({"V": np.zeros((4, 2))}, "the vertices has shape"),
    ({"V": np.full((4, 3), np.inf)}, "the vertices holds a value"),
    ({"F": TET_F[:3]}, "not closed: 3 of its edges"),
    ({"F": [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 3, 2]]}, "turned against each other at 3"),
    ({"F": [[0, 1, 4]]}, "outside its 4 vertices"),
    ({"F": [[0, 1, 1]]}, "one vertex twice"),
    ({"F": TET_F * 1.0}, "vertex indices"),
    ({"F": np.zeros((0, 3), int)}, "the faces have shape"),
    ({"name": ""}, "non-empty name"),
])
def test_an_emitter_that_cannot_be_is_refused_by_name(change, match):
    sim = FluidSimManager().add("air")
    args = {"V": TET_V, "F": TET_F, "name": "vent", **change}
    with pytest.raises(ValueError, match=match) as err:
        sim.emitter(args.pop("V"), args.pop("F"), **args)
    assert change.get("name") == "" or "fluid sim 'air': emitter 'vent'" in str(err.value)
    assert not sim.emitters


def test_emitters_have_their_own_names():
    sim = FluidSimManager().add("air").emitter(TET_V, TET_F).emitter(TET_V, TET_F)
    assert [e["name"] for e in sim.emitters] == ["emitter-0", "emitter-1"]
    with pytest.raises(ValueError, match="'emitter-1' is there twice"):
        sim.emitter(TET_V, TET_F, name="emitter-1")


# --- the session files --------------------------------------------------------


def _checked_in_session() -> dict:
    manager = FluidSimManager()
    sim = manager.add('wind "1"', cell_size=0.05, max_cells=1_000_000, air_density=1.25,
                      wind=(1, 0, -0.5), vorticity=0.25, detail=2, surface_cells=5, levels=6,
                      rebuild_every=2, max_iterations=300, residual=1e-5, residual_speed=0.001,
                      sweeps=3, stop_unsolved=True,
                      two_way=False).influence("solid")
    moves = np.tile(np.eye(3, 4), (2, 1, 1))
    moves[1, 0, 3] = 0.5
    sim.emitter(TET_V, TET_F, velocity=(0, 1, 0), start=0.5,
                end=2, transforms=moves, t0=0.5, dt=0.25, name="source")
    manager.add("still").influence("floor")
    return resolve_sims(manager, {"solid": [0, 1, 2, 3], "other": [4]}, {"floor": [0, 1, 2]},
                        5, 3, {"solid": True, "other": True, "floor": True}, {})


def test_the_session_is_the_one_the_solver_loads(scratch):
    write_session(str(scratch), _checked_in_session())
    wrote = scratch / "bin" / "fluid_sim"
    want = TESTDATA / "session"
    assert sorted(p.name for p in wrote.iterdir()) == sorted(p.name for p in want.iterdir())
    for path in want.iterdir():
        assert (wrote / path.name).read_bytes() == path.read_bytes(), path.name


def test_a_name_with_any_character_survives_the_manifest(scratch):
    manager = FluidSimManager()
    name = 'a"b\\c\n\x7f\u00e9\U0001f4a8'
    manager.add(name)
    write_session(str(scratch), resolve_sims(manager, {}, {}, 0, 0, {}, {}))
    with open(scratch / "bin" / "fluid_sim" / "fluid_sim.toml", "rb") as f:
        assert tomllib.load(f)["sim"][0]["name"] == name


def test_a_scene_without_a_sim_writes_nothing(scratch, scene):
    scene.add("sheet")
    scene.build(quiet=True).export_fixed(str(scratch / "session"), delete_exist=True)
    assert not (scratch / "session" / "bin" / "fluid_sim").exists()


# --- a built scene ------------------------------------------------------------


def test_a_built_scene_gives_each_vertex_its_sim(scratch, scene):
    # The rod comes first in the solver's order, whatever order it was added in.
    scene.add("sheet", "a").at(0, 0, 2)
    scene.add("rod", "string").at(0, 0, 4)
    scene.add("sheet", "b").at(0, 0, 3)
    for k, name in enumerate(("floor", "pillar", "wall")):
        scene.add("box", name).at(5 * k, 0, 0).pin()
    scene.fluid_sim.add("one").influence("b", "pillar").influence("string", strand_diameter=0.002)
    scene.fluid_sim.add("two").influence("a", "wall")
    fixed = scene.build(quiet=True)
    session = scratch / "session"
    fixed.export_fixed(str(session), delete_exist=True)

    bin_dir = session / "bin"
    vertex_sim = np.fromfile(bin_dir / "fluid_sim" / "vertex_sim.bin", dtype="<u4")
    collision = np.fromfile(bin_dir / "fluid_sim" / "collision_vertex_sim.bin", dtype="<u4")
    vert = np.fromfile(bin_dir / "vert.bin", dtype="<f8").reshape(-1, 3)
    vert_dmap = np.fromfile(bin_dir / "vert_dmap.bin", dtype="<u4")
    static = np.fromfile(bin_dir / "static_vert.bin", dtype="<f8").reshape(-1, 3)
    static_dmap = np.fromfile(bin_dir / "static_vert_dmap.bin", dtype="<u4")
    assert len(vertex_sim) == len(vert) and len(collision) == len(static)
    # The displacement map numbers the objects in the order they were added,
    # which names each vertex's object independently of the vertex maps.
    want = {"a": 1, "string": 0, "b": 0, "floor": NO_SIM, "pillar": 0, "wall": 1}
    by_object = np.array(list(want.values()), dtype=np.uint32)
    np.testing.assert_array_equal(vertex_sim, by_object[vert_dmap])
    np.testing.assert_array_equal(collision, by_object[static_dmap])
    thick = np.fromfile(bin_dir / "fluid_sim" / "strand_diameter.bin", dtype="<f4")
    np.testing.assert_array_equal(thick, np.where(vert_dmap == 1, np.float32(0.002), 0))
    assert set(vert_dmap) == {0, 1, 2} and set(static_dmap) == {3, 4, 5}


def test_an_object_the_scene_does_not_have_is_refused(scene):
    scene.add("sheet")
    scene.fluid_sim.add("air").influence("shet")
    with pytest.raises(ValueError, match=r"'air' influences object 'shet'.*\['sheet'\]"):
        scene.build(quiet=True)


def test_a_rod_says_how_many_strands_it_stands_for(scene):
    scene.add("rod", "hair").at(0, 1, 0).param.set("density", 6.5e-6)
    rope = scene.add("rod", "6f0c2a3e").at(0, 2, 0)
    rope._statistics_name = "Rope"
    rope.param.set("density", 0.1)
    scene.add("rod", "wire").param.set("density", 0.1)
    air = scene.fluid_sim.add("air").influence("hair", "6f0c2a3e")
    air.influence("wire", strand_diameter=0.01)
    fixed = scene.build(quiet=True)
    notes = strand_notes(fixed._fluid_sim)
    assert notes[0] == "fluid sim 'air': rod 'hair' of 6.5e-06 kg/m stands for 1 strand of 0.08 mm"
    assert "rod 'Rope' of 0.1 kg/m stands for 15,303 strands of 0.08 mm" in notes[1]
    assert "stands for 1 strand of 10 mm" in notes[2]


def test_a_strand_diameter_that_cannot_be_is_refused(scene):
    scene.add("sheet")
    sim = scene.fluid_sim.add("air")
    for value in (0.0, -1.0, np.nan, "thin"):
        with pytest.raises(ValueError, match="'air': strand_diameter"):
            sim.influence("sheet", strand_diameter=value)
    assert sim.objects == []
    sim.influence("sheet", strand_diameter=1e-4)
    with pytest.raises(ValueError, match="strand diameter for object 'sheet', which is not a rod"):
        scene.build(quiet=True)


def test_welded_objects_share_their_sim():
    def resolve(*pairs):
        manager = FluidSimManager()
        for k, names in enumerate(pairs):
            manager.add(f"sim-{k}").influence(*names)
        return resolve_sims(manager, {"a": [0, 1, 2], "b": [2, 1, 3], "c": [4]}, {}, 5, 0,
                            {"a": True, "b": True, "c": True}, {}, piece={"a": "a", "b": "a"})

    assert resolve(["a", "b"])["vertex_sim"].tolist() == [0, 0, 0, 0, NO_SIM]
    assert resolve(["c"])["vertex_sim"].tolist() == [NO_SIM] * 4 + [0]
    for pairs in (["a"],), (["b"],), (["a"], ["b"]):
        with pytest.raises(ValueError, match="'a' and 'b' are welded into one mesh"):
            resolve(*pairs)


# --- the add-on's payload -----------------------------------------------------


def _decoder(payload) -> ParamDecoder:
    decoder = ParamDecoder.__new__(ParamDecoder)
    decoder._data = payload
    return decoder


@pytest.mark.parametrize("packed", [True, False])
def test_the_payload_makes_the_same_sims(scene, packed):
    moves = np.tile(np.eye(3, 4), (3, 1, 1))
    moves[:, 1, 3] = [0, 1, 2]
    if packed:
        raw = TET_V.astype("<f4").tobytes()
        mesh = {"vert": [raw[:10], raw[10:]], "face": TET_F.astype("<u4").tobytes(),
                "transforms": moves.astype("<f4").tobytes()}
    else:
        mesh = {"vert": TET_V.tolist(), "face": TET_F.tolist(), "transforms": moves.tolist()}
    _decoder({"fluid_sim": {"sims": [
        {"name": "air", "cell_size": 0.1, "wind": [1, 0, 0], "objects": ["sheet"],
         "strand_diameter": {},
         "emitters": [{"name": "vent", "t0": 0.0, "dt": 0.5, "velocity": [0, 2, 0], "end": 3.0, **mesh}]},
        {"name": "empty"},
    ]}}).apply_fluid_sim(scene)
    air, empty = scene.fluid_sim.sims
    assert air.objects == ["sheet"] and air.settings["wind"] == (1.0, 0.0, 0.0)
    (e,) = air.emitters
    np.testing.assert_array_equal(e["vert"], TET_V)
    np.testing.assert_array_equal(e["face"], TET_F)
    np.testing.assert_array_equal(e["transform"], moves)
    assert (e["name"], e["velocity"], e["end"]) == ("vent", (0.0, 2.0, 0.0), 3.0)
    assert empty.objects == [] and empty.emitters == []


def test_a_payload_that_cannot_be_is_refused(scene):
    _decoder({}).apply_fluid_sim(scene)
    assert scene.fluid_sim.empty
    with pytest.raises(ValueError, match="'sim'"):
        _decoder({"fluid_sim": {"sim": []}}).apply_fluid_sim(scene)
    with pytest.raises(TypeError, match="colour"):
        _decoder({"fluid_sim": {"sims": [{"name": "a", "colour": 1}]}}).apply_fluid_sim(scene)
    with pytest.raises(ValueError, match="does not influence: .'rod'"):
        _decoder({"fluid_sim": {"sims": [{"name": "c", "strand_diameter": {"rod": 1e-4}}]}}
                 ).apply_fluid_sim(scene)
    bad = {"name": "b", "emitters": [{"name": "vent", "vert": b"12345", "face": b""}]}
    with pytest.raises(ValueError, match="'b': emitter 'vent': vert is 5 bytes"):
        _decoder({"fluid_sim": {"sims": [bad]}}).apply_fluid_sim(scene)


# --- the frames ---------------------------------------------------------------


def _linear(p, channel):
    """The channels of the checked-in frame, linear in space
    (`linear` in crates/ppf-cts-solver/src/fluid_sim_frame.rs)."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return {
        "pressure": -x - 4.0 * z,
        "velocity": np.stack([y, -x, 0.5 * z], axis=-1),
    }[channel]


def test_the_solvers_frame_is_read_whole():
    sims = read_frame(str(TESTDATA / "fluid_frame.bin"))
    assert list(sims) == [0, 2]
    air = sims[0]
    assert (air.cell, air.time) == (0.25, 1.5)
    assert air.origin.tolist() == [-1.0, 0.5, 2.0] and air.wind.tolist() == [0.5, 0.0, -0.25]
    assert air.blocks.tolist() == [[2, 0, 0, 0], [2, 1, 0, 0], [2, 0, 1, 0], [2, 1, 1, 0],
                                   [0, 0, 0, 1]]
    size = air.cell * 2.0 ** air.blocks[:, 3]
    z, y, x = np.meshgrid(*[np.arange(8) + 0.5] * 3, indexing="ij")
    centers = np.stack([x, y, z], axis=-1)[None] * size[:, None, None, None, None]
    centers = centers + (air.origin + air.blocks[:, :3] * 8 * size[:, None])[:, None, None, None]
    assert air.pressure.dtype == air.velocity.dtype == np.float32
    np.testing.assert_array_equal(air.pressure, _linear(centers, "pressure"))
    np.testing.assert_array_equal(np.moveaxis(air.velocity, 1, -1), _linear(centers, "velocity"))
    empty = sims[2]
    assert empty.blocks.shape == (0, 4) and empty.velocity.shape == (0, 3, 8, 8, 8)
    assert empty.sample([[0, 0, 0]], "velocity").tolist() == [[0.5, 0.0, -0.25]]


def test_a_sample_is_exact_for_a_linear_field_across_levels():
    air = read_frame(str(TESTDATA / "fluid_frame.bin"))[0]
    rng = np.random.default_rng(0)
    # A coarse cell inside the blocks' outer faces, where every value read is a
    # cell's: x crosses from the coarse block to the fine ones at 3.
    low, high = air.origin + 0.5, air.origin + [6.0 - 0.5, 4.0 - 0.5, 4.0 - 0.5]
    points = rng.uniform(low, high, (4000, 3))
    points = np.concatenate([points, [[3.0, 1.0, 3.0], [2.999, 2.0, 4.0], [3.001, 2.0, 4.0]]])
    for channel in ("pressure", "velocity"):
        np.testing.assert_allclose(air.sample(points, channel), _linear(points, channel),
                                   atol=2e-5)


def test_a_sample_outside_every_block_is_the_background():
    air = read_frame(str(TESTDATA / "fluid_frame.bin"))[0]
    far = [[-1.001, 1.0, 3.0], [5.01, 1.0, 3.0], [0.0, 1e30, 0.0], [-1e6, 0.0, 0.0]]
    assert not air.sample(far, "pressure").any()
    assert air.sample(far, "velocity").tolist() == [[0.5, 0.0, -0.25]] * 4
    assert air.sample(np.zeros((0, 3)), "pressure").shape == (0,)
    for points, channel, match in (
        ([[0, 0, 0]], "density", "'density' is not one of"),
        ([0, 0, 0], "pressure", "shape"),
        ([[0, np.nan, 0]], "pressure", "not finite"),
    ):
        with pytest.raises(ValueError, match=match):
            air.sample(points, channel)


def test_blocks_at_negative_and_far_places_are_found():
    blocks = np.array([[-1, -1, -1, 0], [2**30, 0, -(2**30), 0], [-1, 0, 0, 2]], np.int32)
    fill = np.arange(1, 4, dtype=np.float32)[:, None, None, None] * np.ones((3, 8, 8, 8), np.float32)
    air = FluidFrame((0, 0, 0), 1.0, 0.0, (0, 0, 0), blocks, np.zeros((3, 3, 8, 8, 8)), fill)
    inside = (blocks[:, :3] * 8.0 + 4.0) * 2.0 ** blocks[:, 3:]
    assert air.sample(inside, "pressure").tolist() == [1.0, 2.0, 3.0]


def test_a_damaged_frame_is_refused(scratch):
    good = (TESTDATA / "fluid_frame.bin").read_bytes()
    path = scratch / "fluid_0.bin"

    def refused(raw, match):
        path.write_bytes(raw)
        with pytest.raises(ValueError, match=match):
            read_frame(str(path))

    def patched(at, value):
        return good[:at] + value + good[at + len(value):]

    refused(good[:10], "too short for a fluid frame")
    refused(patched(0, b"X"), "not a fluid frame")
    refused(patched(8, struct.pack("<I", 1)), "version 1 .* run the scene again")
    refused(good[:200], "too short for the headers of 2 sims")
    refused(good[:-1], "sim 0 is cut short")
    refused(good + b"\0", "its headers account for")
    refused(patched(24, struct.pack("<Q", 8)), "starts at 8, not 240")
    refused(patched(56, struct.pack("<d", np.nan)), "header of sim 0")
    refused(patched(128, struct.pack("<I", 0)), "sim 0 is there twice")
    refused(patched(240 + 12, struct.pack("<i", -1)), "level")


def test_a_session_frame_is_keyed_by_the_sims_names(scratch):
    output = scratch / "output"
    output.mkdir()
    assert read_session_frame(str(scratch), str(output), 4) is None
    shutil.copy(TESTDATA / "fluid_frame.bin", output / "fluid_4.bin")
    manager = FluidSimManager()
    for name in ("one", "two"):
        manager.add(name)
    write_session(str(scratch), resolve_sims(manager, {}, {}, 0, 0, {}, {}))
    with pytest.raises(ValueError, match="holds sim 2, but .* names 2"):
        read_session_frame(str(scratch), str(output), 4)
    manager.add("three")
    write_session(str(scratch), resolve_sims(manager, {}, {}, 0, 0, {}, {}))
    assert list(read_session_frame(str(scratch), str(output), 4)) == ["one", "three"]
    # Without a frame number, the newest one with vertices is read.
    get = SessionGet(SimpleNamespace(info=SimpleNamespace(path=str(scratch)),
                                     output=SimpleNamespace(path=str(output)),
                                     session=SimpleNamespace(proj_root=str(REPO_ROOT))))
    for n in (3, 4):
        np.zeros(3, "<f4").tofile(output / f"vert_{n}.bin")
    assert list(get.fluid_frame()) == ["one", "three"]
    assert get.fluid_frame(3) is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
