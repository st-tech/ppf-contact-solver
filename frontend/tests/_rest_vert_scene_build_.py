# File: frontend/tests/_rest_vert_scene_build_.py
# License: Apache v2.0
#
# Integration test for `Object.set_rest_vert`, the flat pattern of a shell,
# through `Scene.build()` / `FixedScene.export_fixed()`.
#
# Verifies that the pattern reaches `bin/rest_vert.bin` as given, whatever the
# object's own placement, masked to the vertices that have one, and that what
# cannot be honored is refused when the scene is built: a start past the strain
# limit (one within it is accepted), a collapsed triangle, a vertex count that
# does not match, an animated rest shape beside it, and an object that is no
# shell. A welded seam between patterns is in `_weld_scene_build_.py`.

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    from frontend import _rust  # noqa: F401
    from frontend._asset_ import AssetManager
    from frontend._mesh_ import MeshManager
    from frontend._plot_ import PlotManager
    from frontend._scene_ import Scene
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )

# Scratch directory lives under the repo, never under /tmp: cleaned up
# by each test.
SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_rest_vert"


@pytest.fixture
def new_scene():
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    asset = AssetManager()
    V, F = MeshManager(str(SCRATCH_ROOT / "cache")).square(res=4)
    asset.add.tri("sheet", V, F)
    asset.add.rod("rod", np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1]]))
    yield lambda name: Scene(name, PlotManager(), asset)
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


def _rows(scene, fixed, obj) -> np.ndarray:
    name = next(k for k, o in scene.object_dict.items() if o is obj)
    return np.asarray(fixed._map_by_name[name], dtype=np.int64)


def test_the_pattern_is_exported_as_given(new_scene):
    scene = new_scene("pattern")
    cut = scene.add("sheet").at(0, 2, 0).rotate(40, "x")
    plain = scene.add("sheet").at(3, 2, 0)
    flat = np.asarray(cut.get("V"), dtype=np.float64) * (1.04, 0.98, 1.0)
    cut.set_rest_vert(flat)
    fixed = scene.build(quiet=True)
    out = SCRATCH_ROOT / "export"
    fixed.export_fixed(str(out), delete_exist=True)
    assert "has_rest_vert = true" in (out / "info.toml").read_text(encoding="utf-8")
    mask = np.fromfile(out / "bin" / "rest_vert_mask.bin", dtype=np.uint8).astype(bool)
    n = len(mask)
    raw = (out / "bin" / "rest_vert.bin").stat().st_size
    dtype = np.float64 if raw == n * 24 else np.float32
    rest = np.fromfile(out / "bin" / "rest_vert.bin", dtype=dtype).reshape(n, 3)
    rows, others = _rows(scene, fixed, cut), _rows(scene, fixed, plain)
    assert mask[rows].all() and not mask[others].any()
    np.testing.assert_allclose(rest[rows], flat, atol=1e-6)


def test_a_strain_limit_is_measured_against_the_pattern(new_scene):
    for limit, accepted in ((0.08, True), (0.03, False)):
        scene = new_scene(f"limit{limit}")
        sheet = scene.add("sheet")
        sheet.set_rest_vert(np.asarray(sheet.get("V")) / (1.05, 1.0, 1.0))
        sheet.param.set("strain-limit", limit)
        if accepted:
            scene.build(quiet=True)
        else:
            with pytest.raises(ValueError, match="start past the strain limit"):
                scene.build(quiet=True)


def test_a_start_past_the_limit_may_ease_onto_the_pattern(new_scene):
    def past(name, **param):
        scene = new_scene(name)
        sheet = scene.add("sheet")
        sheet.set_rest_vert(np.asarray(sheet.get("V")) / (1.05, 1.0, 1.0))
        sheet.param.set("strain-limit", 0.03)
        for key, value in param.items():
            sheet.param.set(key.replace("_", "-"), value)
        return scene

    with pytest.raises(ValueError, match="ease-rest-shape"):
        past("off").build(quiet=True)
    # The switch is the object's own: another one past its limit is refused.
    mixed = past("mixed", ease_rest_shape=1.0)
    other = mixed.add("sheet").at(3, 0, 0)
    other.set_rest_vert(np.asarray(other.get("V")) / (1.05, 1.0, 1.0))
    other.param.set("strain-limit", 0.03)
    with pytest.raises(ValueError, match="start past the strain limit"):
        mixed.build(quiet=True)
    with pytest.raises(ValueError, match="plastic"):
        past("plastic", ease_rest_shape=1.0, plasticity=0.5).build(quiet=True)

    streamed = past("streamed", ease_rest_shape=1.0)
    moving = streamed.add("sheet").at(3, 0, 0)
    world = moving.vertex(True)
    moving.set_rest_vert_anim([0.0, 1.0], [world, 0.9 * world])
    with pytest.raises(ValueError, match="cannot share a scene"):
        streamed.build(quiet=True)

    out = SCRATCH_ROOT / "ease"
    past("on", ease_rest_shape=1.0).build(quiet=True).export_fixed(str(out), delete_exist=True)
    assert "ease_rest = true" in (out / "info.toml").read_text(encoding="utf-8")
    plain = new_scene("plain")
    plain.add("sheet")
    plain.build(quiet=True).export_fixed(str(out), delete_exist=True)
    assert "ease_rest = false" in (out / "info.toml").read_text(encoding="utf-8")


def test_fold_lines_reach_the_solver_in_its_own_vertices(new_scene):
    def two_sheets(name):
        scene = new_scene(name)
        scene.add("sheet").at(3, 0, 0)
        return scene, scene.add("sheet")

    scene, sheet = two_sheets("fold")
    face = np.asarray(sheet.get("F"), dtype=np.int64)
    run = [(int(a), int(b)) for f in face for a, b in zip(f, np.roll(f, -1))]
    inner = [e for e in run if e[::-1] in run and e[0] < e[1]]
    border = next(e for e in run if e[::-1] not in run)
    sheet.set_fold_lines(inner[:2], [170.0, -180.0])
    fixed = scene.build(quiet=True)
    out = SCRATCH_ROOT / "fold"
    fixed.export_fixed(str(out), delete_exist=True)
    edge = np.fromfile(out / "bin" / "fold_edge.bin", dtype=np.uint32).reshape(-1, 2)
    at = fixed.vertex(True)[edge]
    assert np.allclose(at, np.asarray(sheet.vertex(True))[np.array(inner[:2])], atol=1e-6)
    angle = np.fromfile(out / "bin" / "fold_angle.bin", dtype=np.float32)
    assert np.allclose(np.degrees(angle), [170.0, -180.0])

    for edges, angles, why in (
        ([border], 10.0, "exactly two triangles"),
        ([inner[0], inner[0][::-1]], 10.0, "listed twice"),
        (inner[:1], 181.0, "from -180 to 180"),
        (inner[:1], float("nan"), "from -180 to 180"),
    ):
        scene, sheet = two_sheets("fold-bad")
        sheet.set_fold_lines(edges, angles)
        with pytest.raises(ValueError, match=why):
            scene.build(quiet=True)


def test_stitch_lines_reach_the_solver_in_its_own_vertices(new_scene):
    def two_sheets(name):
        scene = new_scene(name)
        return scene, scene.add("sheet").at(3, 0, 0), scene.add("sheet")

    scene, first, second = two_sheets("line")
    face = np.asarray(first.get("F"), dtype=np.int64)
    edge = np.unique(np.sort(np.vstack([face[:, [0, 1]], face[:, [1, 2]], face[:, [0, 2]]]), axis=1), axis=0)
    first.set_stitch_lines(edge[:2], [2**31 - 2, 4], stretch=10.0)
    second.set_stitch_lines(edge[:3, ::-1], 4, [1.0, 2.0, 3.0], bend=5.0, shorten=0.25)
    fixed = scene.build(quiet=True)
    out = SCRATCH_ROOT / "line"
    fixed.export_fixed(str(out), delete_exist=True)

    def read(name, kind=np.float32):
        return np.fromfile(out / "bin" / f"line_{name}.bin", dtype=kind)

    at = fixed.vertex(True)[read("edge", np.uint32).reshape(-1, 2)]
    want = np.vstack([np.asarray(first.vertex(True))[edge[:2]], np.asarray(second.vertex(True))[edge[:3, ::-1]]])
    assert np.allclose(at, want, atol=1e-6)
    # Two lines on the first sheet, and the second sheet's line 4 is another.
    line = read("id", np.uint32)
    assert len(set(line.tolist())) == 3 and len(set(line[2:].tolist())) == 1
    assert read("stretch").tolist() == [10.0, 10.0, 1.0, 2.0, 3.0]
    assert read("bend").tolist() == [0.0, 0.0, 5.0, 5.0, 5.0]
    assert read("shorten").tolist() == [0.0, 0.0, 0.25, 0.25, 0.25]

    apart = next(
        [a, b] for a in range(int(face.max()) + 1) for b in range(a) if [b, a] not in edge.tolist()
    )
    for edges, values, why in (
        ([apart], {}, "is not an edge of its triangles"),
        # Numbers past either end, one of which adds up to an edge's key.
        ([[0, int(face.max()) + 1]], {}, "is not an edge of its triangles"),
        ([[1, -1]], {}, "is not an edge of its triangles"),
        ([edge[0], edge[0][::-1]], {}, "listed twice"),
        (edge[:1], {"stretch": -1.0}, "stretch of 0 or more"),
        (edge[:1], {"bend": float("nan")}, "bend of 0 or more"),
        (edge[:1], {"shorten": 1.0}, "from 0 to below 1"),
        # In range as a double, not as the solver reads them.
        (edge[:1], {"shorten": 1.0 - 1e-9}, "from 0 to below 1"),
        (edge[:1], {"stretch": 1e39}, "stretch of 0 or more"),
    ):
        scene, _, sheet = two_sheets("line-bad")
        sheet.set_stitch_lines(edges, np.arange(len(edges)), **values)
        with pytest.raises(ValueError, match=why):
            scene.build(quiet=True)

    scene, _, sheet = two_sheets("line-damping")
    sheet.set_stitch_lines(edge[:1], 0, stretch=1.0)
    sheet.set_param_anim("bending-damping", [0.0, 1.0])
    with pytest.raises(ValueError, match="keyframes its 'bending-damping'"):
        scene.build(quiet=True)

    scene, _, sheet = two_sheets("line-anim")
    sheet.set_stitch_lines(edge[:1], 0, stretch=1.0)
    V = np.asarray(sheet.get("V"), dtype=float)
    sheet.set_rest_vert_anim([0.0, 1.0], [V, 1.1 * V])
    with pytest.raises(ValueError, match="changes over time"):
        scene.build(quiet=True)

    for bad in ((np.zeros((2, 3), int), 0), (edge[:2], [0]), (edge[:2], 0.5)):
        with pytest.raises(ValueError):
            sheet.set_stitch_lines(*bad)


def test_rest_angle_maps_reach_the_solver_on_one_set_of_keys(new_scene):
    def two_sheets(name):
        scene = new_scene(name)
        return scene, scene.add("sheet").at(3, 0, 0), scene.add("sheet")

    scene, first, second = two_sheets("angle")
    run = [(int(a), int(b)) for f in np.asarray(first.get("F")) for a, b in zip(f, np.roll(f, -1))]
    inner = [e for e in run if e[::-1] in run and e[0] < e[1]]
    border = next(e for e in run if e[::-1] not in run)
    first.set_rest_angle_map(inner[:2], [[0.0, 10.0], [40.0, 10.0]], [1.0, 3.0])
    second.set_rest_angle_map(inner[:1], [[90.0], [-90.0], [0.0]], [0.0, 2.0, 4.0])
    fixed = scene.build(quiet=True)
    out = SCRATCH_ROOT / "angle"
    fixed.export_fixed(str(out), delete_exist=True)
    edge = np.fromfile(out / "bin" / "angle_edge.bin", dtype=np.uint32).reshape(-1, 2)
    want = np.vstack([np.asarray(first.vertex(True))[inner[:2]], np.asarray(second.vertex(True))[inner[:1]]])
    assert np.allclose(fixed.vertex(True)[edge], want, atol=1e-6)
    assert np.fromfile(out / "bin" / "angle_time.bin").tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    value = np.degrees(np.fromfile(out / "bin" / "angle_value.bin", dtype=np.float32)).reshape(5, 3)
    assert np.allclose(value, [[0, 10, 90], [0, 10, 0], [20, 10, -90], [40, 10, -45], [40, 10, 0]], atol=1e-4)

    for edges, angles, why in (
        ([border], 10.0, "exactly two triangles"),
        ([(1, -1)], 10.0, "exactly two triangles"),
        ([inner[0], inner[0][::-1]], 10.0, "listed twice"),
        (inner[:1], 181.0, "from -180 to 180"),
        (inner[:1], float("nan"), "from -180 to 180"),
    ):
        scene, _, sheet = two_sheets("angle-bad")
        sheet.set_rest_angle_map(edges, angles)
        with pytest.raises(ValueError, match=why):
            scene.build(quiet=True)

    scene, first, second = two_sheets("angle-creep")
    first.set_rest_angle_map(inner[:1], 10.0).param.set("bend-plasticity", 1.0)
    scene.build(quiet=True)
    scene, first, second = two_sheets("angle-creep-keyed")
    first.set_rest_angle_map(inner[:1], [[0.0], [10.0]], [0.0, 1.0]).param.set("bend-plasticity", 1.0)
    with pytest.raises(ValueError, match="bend-plasticity"):
        scene.build(quiet=True)

    for angle, time in (([1.0, 2.0], None), ([[1.0], [2.0]], [1.0, 1.0]), ([[1.0], [2.0]], [-1.0, 1.0]), ([1.0], [0.0])):
        with pytest.raises(ValueError):
            first.set_rest_angle_map(inner[:1], angle, time)


def test_what_cannot_be_honored_is_refused(new_scene):
    scene = new_scene("collapsed")
    sheet = scene.add("sheet")
    sheet.set_rest_vert(np.asarray(sheet.get("V")) * (1.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="collapses triangle"):
        scene.build(quiet=True)

    scene = new_scene("count")
    sheet = scene.add("sheet")
    sheet.set_rest_vert(np.asarray(sheet.get("V"))[:-1])
    with pytest.raises(ValueError, match="vertices"):
        scene.build(quiet=True)

    scene = new_scene("both")
    sheet = scene.add("sheet")
    world = sheet.vertex(True)
    sheet.set_rest_vert(world)
    sheet.set_rest_vert_anim([0.0, 1.0], [world, 0.9 * world])
    with pytest.raises(ValueError, match="animated rest"):
        scene.build(quiet=True)

    with pytest.raises(ValueError):
        new_scene("rod").add("rod").set_rest_vert(np.zeros((2, 3)))
