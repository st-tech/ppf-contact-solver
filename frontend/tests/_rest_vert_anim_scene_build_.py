# File: frontend/tests/_rest_vert_anim_scene_build_.py
# License: Apache v2.0
#
# Integration test for `Object.set_rest_vert_anim` through `Scene.build()` /
# `FixedScene.export_fixed()` (issue #169).
#
# Verifies the contract the solver's `Scene::rest_shape_schedule` depends on:
#   * an animated rest shape reaches `bin/rest_vert_anim.bin` frame-major,
#     with `rest_vert_times.bin` and a `rest_vert_mask.bin` marking the
#     driven vertices, in the space of the untranslated concatenated pose
#     (`vertex(False)`), so a `.at()` offset does not move the rest shape;
#   * two objects with their own keyframes are sampled at the union of their
#     times, each interpolated between its keyframes and held at its ends;
#   * a solid with a few flat or inside-out tetrahedra builds and says so,
#     while one that is mostly such is refused,
#   * what cannot be honored is refused when the scene is built: a strain
#     limit or plasticity on the same shell, plasticity elsewhere, a keyframed
#     shrink anywhere, a keyframe that collapses an element, a tetrahedron
#     turned inside out, a vertex count that does not match, a rod and a
#     static object.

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
SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_rest_vert_anim"

TET_V = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
TET_T = np.array([[0, 1, 2, 3]])

# The same tetrahedron with a thin one on its slanted face, holding about 3% of
# the volume: the apex 4 sits just above that face.
CAPPED_V = np.vstack([TET_V, np.full(3, 1.0 / 3.0 + 0.01)])
CAPPED_F = np.array(
    [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 4], [2, 3, 4], [3, 1, 4]]
)
CAPPED_T = np.array([[0, 1, 2, 3], [1, 3, 2, 4]])


class Workspace:
    """A scratch asset/mesh/plot bundle backing a from-scratch Scene."""

    def __enter__(self) -> "Workspace":
        self.root = SCRATCH_ROOT
        self.root.mkdir(parents=True, exist_ok=True)
        self.asset = AssetManager()
        self.mesh = MeshManager(str(self.root / "cache"))
        self.plot = PlotManager()
        V, F = self.mesh.square(res=3)
        self.asset.add.tri("sheet", V, F)
        V, F = self.mesh.square(res=4)
        self.asset.add.tri("sheet4", V, F)
        self.asset.add.tet("tet", TET_V, TET_F, TET_T)
        self.asset.add.tet("capped", CAPPED_V, CAPPED_F, CAPPED_T)
        self.asset.add.rod(
            "rod", np.array([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]]), np.array([[0, 1]])
        )
        return self

    def __exit__(self, *_exc) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def scene(self, name: str) -> Scene:
        return Scene(name, self.plot, self.asset)


def _shortened(world: np.ndarray, factor: float) -> np.ndarray:
    """`world` scaled along x about its own center."""
    out = world.copy()
    cx = 0.5 * (out[:, 0].min() + out[:, 0].max())
    out[:, 0] = cx + factor * (out[:, 0] - cx)
    return out


def _frames(fixed, n_vert: int) -> np.ndarray:
    return fixed._rest_vert_anim.reshape(-1, n_vert, 3)


def _rows(scene, fixed, obj) -> np.ndarray:
    """The rows `obj`'s vertices occupy in the concatenated arrays, in the
    object's own vertex order: the build may place them in any order."""
    name = next(k for k, o in scene.object_dict.items() if o is obj)
    return np.asarray(fixed._map_by_name[name], dtype=np.int64)


def test_schedule_is_written_in_the_untranslated_space():
    with Workspace() as ws:
        scene = ws.scene("one")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        local = sheet.vertex(False)
        short = _shortened(world, 0.6)
        sheet.set_rest_vert_anim([0.0, 1.0], [world, short])
        fixed = scene.build(quiet=True)

        n = len(world)
        np.testing.assert_array_equal(fixed._rest_vert_times, [0.0, 1.0])
        frames = _frames(fixed, n)[:, _rows(scene, fixed, sheet)]
        assert frames.shape == (2, n, 3)
        np.testing.assert_allclose(frames[0], local, atol=1e-6)
        np.testing.assert_allclose(frames[1], short - (world - local), atol=1e-6)
        assert fixed._rest_vert_mask.all()

        export_dir = ws.root / "export_one"
        fixed.export_fixed(str(export_dir), delete_exist=True)
        info = (export_dir / "info.toml").read_text(encoding="utf-8")
        assert "has_rest_vert_anim = true" in info
        assert "rest_vert_anim_frames = 2" in info
        on_disk = np.fromfile(export_dir / "bin" / "rest_vert_anim.bin")
        np.testing.assert_array_equal(on_disk.reshape(-1, 3), fixed._rest_vert_anim)
        times = np.fromfile(export_dir / "bin" / "rest_vert_times.bin")
        np.testing.assert_array_equal(times, [0.0, 1.0])
        mask = np.fromfile(export_dir / "bin" / "rest_vert_mask.bin", dtype=np.uint8)
        assert mask.shape == (n,) and mask.all()


def test_two_objects_are_sampled_at_the_union_of_their_times():
    with Workspace() as ws:
        scene = ws.scene("two")
        a = scene.add("sheet").at(0, 2, 0)
        b = scene.add("sheet4").at(3, 2, 0)
        wa, wb = a.vertex(True), b.vertex(True)
        la, lb = a.vertex(False), b.vertex(False)
        sa, sb = _shortened(wa, 0.5), _shortened(wb, 0.8)
        a.set_rest_vert_anim([0.0, 1.0], [wa, sa])
        b.set_rest_vert_anim([0.5, 2.0], [wb, sb])
        fixed = scene.build(quiet=True)

        np.testing.assert_array_equal(fixed._rest_vert_times, [0.0, 0.5, 1.0, 2.0])
        na, nb = len(wa), len(wb)
        frames = _frames(fixed, na + nb)
        oa, ob = wa - la, wb - lb
        rows_a = frames[:, _rows(scene, fixed, a)]
        rows_b = frames[:, _rows(scene, fixed, b)]
        # a: its keyframes at 0 and 1, the midpoint at 0.5, held at 2.
        np.testing.assert_allclose(rows_a[0], wa - oa, atol=1e-6)
        np.testing.assert_allclose(rows_a[1], 0.5 * (wa + sa) - oa, atol=1e-6)
        np.testing.assert_allclose(rows_a[2], sa - oa, atol=1e-6)
        np.testing.assert_allclose(rows_a[3], sa - oa, atol=1e-6)
        # b: held at its first keyframe before 0.5, a third of the way at 1.
        np.testing.assert_allclose(rows_b[0], wb - ob, atol=1e-6)
        np.testing.assert_allclose(rows_b[1], wb - ob, atol=1e-6)
        np.testing.assert_allclose(
            rows_b[2], wb + (sb - wb) / 3.0 - ob, atol=1e-6
        )
        np.testing.assert_allclose(rows_b[3], sb - ob, atol=1e-6)


def test_a_solid_takes_its_whole_volume():
    with Workspace() as ws:
        scene = ws.scene("solid")
        tet = scene.add("tet").at(0, 2, 0)
        world = tet.vertex(True)
        grown = world[0] + 1.5 * (world - world[0])
        tet.set_rest_vert_anim([0.0, 1.0], [world, grown])
        fixed = scene.build(quiet=True)
        frames = _frames(fixed, 4)[:, _rows(scene, fixed, tet)]
        offset = world - tet.vertex(False)
        np.testing.assert_allclose(frames[1], grown - offset, atol=1e-6)


@pytest.mark.parametrize(
    "setup, match",
    [
        (lambda s: s.param.set("strain-limit", 0.05), "strain limit"),
        (lambda s: s.param.set("plasticity", 0.5), "'plasticity'"),
    ],
)
def test_refused_beside_what_rewrites_the_same_rest_shape(setup, match):
    with Workspace() as ws:
        scene = ws.scene("refuse")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        sheet.set_rest_vert_anim([0.0, 1.0], [world, _shortened(world, 0.6)])
        setup(sheet)
        with pytest.raises(ValueError, match=match):
            scene.build(quiet=True)


def test_refused_beside_plasticity_on_another_object():
    with Workspace() as ws:
        scene = ws.scene("elsewhere")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        sheet.set_rest_vert_anim([0.0, 1.0], [world, _shortened(world, 0.6)])
        other = scene.add("sheet4").at(3, 2, 0)
        other.param.set("plasticity", 0.5)
        with pytest.raises(ValueError, match="its rest shape is animated"):
            scene.build(quiet=True)


def test_refused_beside_a_keyframed_shrink():
    with Workspace() as ws:
        scene = ws.scene("shrink")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        sheet.set_rest_vert_anim([0.0, 1.0], [world, _shortened(world, 0.6)])
        other = scene.add("sheet4").at(3, 2, 0)
        other.set_param_anim("shrink-x", [1.0, 0.8])
        with pytest.raises(ValueError, match="keyframes its shrink"):
            scene.build(quiet=True)


def test_refuses_a_collapsed_triangle():
    with Workspace() as ws:
        scene = ws.scene("collapse")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        flat = world.copy()
        flat[:, 0] = flat[:, 0].mean()
        sheet.set_rest_vert_anim([0.0, 1.0], [world, flat])
        with pytest.raises(ValueError, match="collapses triangle .* t = 1 s"):
            scene.build(quiet=True)


def test_refuses_a_tetrahedron_turned_inside_out():
    with Workspace() as ws:
        scene = ws.scene("inverted")
        tet = scene.add("tet").at(0, 2, 0)
        world = tet.vertex(True)
        mirrored = world.copy()
        mirrored[:, 2] = 2.0 * world[0, 2] - mirrored[:, 2]
        tet.set_rest_vert_anim([0.0, 1.0], [world, mirrored])
        with pytest.raises(ValueError, match="inside out at t = 1 s"):
            scene.build(quiet=True)


@pytest.mark.parametrize("height", [0.0, -0.01], ids=["flat", "inside-out"])
def test_a_few_unusable_tetrahedra_build_and_are_reported(height, capsys):
    with Workspace() as ws:
        scene = ws.scene("capped")
        solid = scene.add("capped").at(0, 2, 0)
        world = solid.vertex(True)
        moved = world.copy()
        face = world[[1, 2, 3]].mean(axis=0)
        moved[4] = face + (height / 0.01) * (world[4] - face)
        solid.set_rest_vert_anim([0.0, 1.0], [world, moved])
        scene.build()
        assert "1 of 2 tetrahedra turn flat or inside out" in capsys.readouterr().out


def test_refuses_a_vertex_count_that_does_not_match():
    with Workspace() as ws:
        scene = ws.scene("count")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        sheet.set_rest_vert_anim([0.0], [world[:-1]])
        with pytest.raises(ValueError, match="vertices per keyframe"):
            scene.build(quiet=True)


def test_refuses_a_rod():
    with Workspace() as ws:
        scene = ws.scene("rod")
        rod = scene.add("rod")
        world = rod.vertex(True)
        with pytest.raises(ValueError, match="shell or a solid"):
            rod.set_rest_vert_anim([0.0], [world])


def test_refuses_a_static_object():
    with Workspace() as ws:
        scene = ws.scene("static")
        sheet = scene.add("sheet").at(0, 2, 0)
        world = sheet.vertex(True)
        sheet.set_rest_vert_anim([0.0], [world])
        sheet.pin()
        with pytest.raises(ValueError, match="static object"):
            scene.build(quiet=True)


# --- A SOLID's Blender surface carried onto its tetrahedra (decoder) ---------

CUBE_V = np.array(
    [[x, y, z] for x in (0.0, 1.0) for y in (0.0, 1.0) for z in (0.0, 1.0)]
)
CUBE_F = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5],
    [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6],
    [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3],
])


class _TetMesh(tuple):
    """The `(V, F, T)` triple the decoder reads, with the Blender surface the
    tetrahedra were built from attached as the tetrahedralizer attaches it."""


def _cube_with_center():
    from frontend._decoder_ import _build_solid_weight_transfer

    V = np.vstack([CUBE_V, [[0.5, 0.5, 0.5]]])
    T = np.array([[a, b, c, 8] for a, b, c in CUBE_F])
    mesh = _TetMesh((V, CUBE_F, T))
    mesh._pin_blender_surface = (CUBE_V.copy(), CUBE_F.copy())
    return mesh, _build_solid_weight_transfer(mesh, CUBE_F, "cube")


def test_solid_frames_carry_an_affine_motion_exactly():
    from frontend._decoder_ import _solid_rest_shape_frames

    mesh, transfer = _cube_with_center()
    A = np.array([[1.3, 0.2, 0.0], [0.0, 0.9, 0.1], [0.0, 0.0, 1.1]])
    t = np.array([0.1, -0.2, 0.3])
    frames = np.stack([CUBE_V, CUBE_V @ A.T + t])
    out = _solid_rest_shape_frames(transfer, CUBE_V, frames, mesh[0], "cube")
    np.testing.assert_array_equal(out[0], mesh[0])
    np.testing.assert_allclose(out[1], mesh[0] @ A.T + t, atol=1e-12)


def test_solid_frames_spread_a_local_bump_inward():
    from frontend._decoder_ import _solid_rest_shape_frames

    mesh, transfer = _cube_with_center()
    bumped = CUBE_V.copy()
    bumped[7] += [0.3, 0.3, 0.3]
    out = _solid_rest_shape_frames(
        transfer, CUBE_V, bumped[None], mesh[0], "cube"
    )[0]
    np.testing.assert_allclose(out[:8], bumped, atol=1e-12)
    moved = out[8] - mesh[0][8]
    # The centre moves toward the bumped corner, by less than the corner.
    assert np.all(moved > 0.0) and np.all(moved < 0.3)


def test_solid_frames_refuse_a_vertex_count_that_does_not_match():
    from frontend._decoder_ import _solid_rest_shape_frames

    mesh, transfer = _cube_with_center()
    with pytest.raises(ValueError, match="surface its tetrahedra were built"):
        _solid_rest_shape_frames(
            transfer, CUBE_V, CUBE_V[None, :-1], mesh[0], "cube"
        )
