# File: frontend/tests/_solid_skin_scene_build_.py
# License: Apache v2.0
#
# Integration test for a solid's SKIN (`skin-young-mod`, `skin-poiss-rat`)
# through `Scene.build()` (issue #169).
#
# A solid's surface triangles follow the shell faces in the face table, and
# the solver gives them a membrane of their own exactly when their
# `skin-young-mod` is positive. What the build must deliver:
#   * the skin's two keys on every surface triangle of the solid, and zero on a
#     shell's faces, so a shell never takes a skin;
#   * the keys dropped from the tetrahedra, which do not read them;
#   * a solid's static shrink carried onto its skin faces along both axes, so
#     the skin's rest shape is the surface of the shrunk solid;
#   * refusals: a skin on anything but a solid, and a skin beside a keyframed
#     or mapped shrink, which no single factor describes;
#   * the skin's STRAIN LIMIT (`skin-strain-limit`) moved onto the skin faces'
#     `strain-limit`, which the solver's shell limiter reads, with the skin
#     key itself dropped everywhere and a limit working with a stiffness of 0.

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

SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_solid_skin"

TET_V = np.array(
    [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
)
TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
TET_T = np.array([[0, 1, 2, 3]])


class Workspace:
    def __enter__(self) -> "Workspace":
        self.root = SCRATCH_ROOT
        self.root.mkdir(parents=True, exist_ok=True)
        self.asset = AssetManager()
        self.mesh = MeshManager(str(self.root / "cache"))
        self.plot = PlotManager()
        V, F = self.mesh.square(res=3)
        self.sheet_faces = len(F)
        self.asset.add.tri("sheet", V, F)
        self.asset.add.tet("tet", TET_V, TET_F, TET_T)
        return self

    def __exit__(self, *_exc) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def scene(self, name: str) -> Scene:
        return Scene(name, self.plot, self.asset)


def test_skin_reaches_the_solid_surface_and_no_shell():
    with Workspace() as ws:
        scene = ws.scene("skin")
        sheet = scene.add("sheet").at(0, 3, 0)
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-young-mod", 2.5e4)
        tet.param.set("skin-poiss-rat", 0.3)
        fixed = scene.build(quiet=True)
        skin = np.asarray(fixed._tri_param["skin-young-mod"], dtype=float)
        poiss = np.asarray(fixed._tri_param["skin-poiss-rat"], dtype=float)
        n_sheet = ws.sheet_faces
        n_tet_faces = len(TET_F)
        assert len(skin) == n_sheet + n_tet_faces
        np.testing.assert_array_equal(skin[:n_sheet], 0.0)
        np.testing.assert_array_equal(skin[n_sheet:], 2.5e4)
        np.testing.assert_allclose(poiss[n_sheet:], 0.3)
        assert not fixed._tet_param.get("skin-young-mod")
        assert not fixed._tet_param.get("skin-poiss-rat")


def test_a_static_shrink_is_carried_onto_the_skin():
    with Workspace() as ws:
        scene = ws.scene("shrunk")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-young-mod", 1e4)
        tet.param.set("shrink", 0.8)
        fixed = scene.build(quiet=True)
        np.testing.assert_allclose(fixed._tri_param["shrink-x"], 0.8)
        np.testing.assert_allclose(fixed._tri_param["shrink-y"], 0.8)


def test_no_skin_leaves_the_surface_unshrunk():
    with Workspace() as ws:
        scene = ws.scene("plain")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("shrink", 0.8)
        fixed = scene.build(quiet=True)
        np.testing.assert_allclose(fixed._tri_param["shrink-x"], 1.0)
        np.testing.assert_array_equal(fixed._tri_param["skin-young-mod"], 0.0)


def test_refuses_a_skin_on_a_shell():
    with Workspace() as ws:
        scene = ws.scene("shell")
        sheet = scene.add("sheet").at(0, 3, 0)
        sheet.param.set("skin-young-mod", 1e4)
        with pytest.raises(ValueError, match="only a solid supports"):
            scene.build(quiet=True)


def test_refuses_a_skin_beside_a_keyframed_shrink():
    with Workspace() as ws:
        scene = ws.scene("keyed")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-young-mod", 1e4)
        tet.set_param_anim("shrink", [1.0, 0.8])
        with pytest.raises(ValueError, match="keyframes of its 'shrink'"):
            scene.build(quiet=True)


def test_a_skin_strain_limit_reaches_the_skin_faces_only():
    with Workspace() as ws:
        scene = ws.scene("limit")
        sheet = scene.add("sheet").at(0, 3, 0)
        sheet.param.set("strain-limit", 0.1)
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-young-mod", 2.5e4)
        tet.param.set("skin-strain-limit", 0.03)
        fixed = scene.build(quiet=True)
        limit = np.asarray(fixed._tri_param["strain-limit"], dtype=float)
        n_sheet = ws.sheet_faces
        assert len(limit) == n_sheet + len(TET_F)
        np.testing.assert_allclose(limit[:n_sheet], 0.1)
        np.testing.assert_allclose(limit[n_sheet:], 0.03)
        # No element carries the skin key itself: the solver never reads it.
        assert not fixed._tri_param.get("skin-strain-limit")
        assert not fixed._tet_param.get("skin-strain-limit")


def test_a_skin_strain_limit_works_with_no_skin_stiffness():
    with Workspace() as ws:
        scene = ws.scene("limit-only")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-strain-limit", 0.05)
        fixed = scene.build(quiet=True)
        np.testing.assert_allclose(fixed._tri_param["strain-limit"], 0.05)
        np.testing.assert_array_equal(fixed._tri_param["skin-young-mod"], 0.0)


def test_no_skin_strain_limit_leaves_the_surface_unlimited():
    with Workspace() as ws:
        scene = ws.scene("unlimited")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-young-mod", 1e4)
        fixed = scene.build(quiet=True)
        assert not any(fixed._tri_param.get("strain-limit", []))


def test_refuses_a_skin_strain_limit_on_a_shell():
    with Workspace() as ws:
        scene = ws.scene("limit-shell")
        sheet = scene.add("sheet").at(0, 3, 0)
        sheet.param.set("skin-strain-limit", 0.05)
        with pytest.raises(ValueError, match="only a solid supports"):
            scene.build(quiet=True)


def test_refuses_a_skin_strain_limit_beside_a_shrink():
    with Workspace() as ws:
        scene = ws.scene("limit-shrunk")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-strain-limit", 0.05)
        tet.param.set("shrink", 0.8)
        with pytest.raises(ValueError, match="unshrunk rest shape"):
            scene.build(quiet=True)


def test_refuses_a_skin_strain_limit_beside_a_keyframed_shrink():
    with Workspace() as ws:
        scene = ws.scene("limit-keyed")
        tet = scene.add("tet").at(0, 0, 0)
        tet.param.set("skin-strain-limit", 0.05)
        tet.set_param_anim("shrink", [1.0, 0.8])
        with pytest.raises(ValueError, match="skin strain limit"):
            scene.build(quiet=True)
