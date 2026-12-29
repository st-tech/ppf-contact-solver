# File: frontend/tests/_bend_friction_scene_build_.py
# Code: Claude Code
# License: Apache v2.0
#
# `bend-friction` and `bend-friction-range` through `Scene.build()`: they reach
# the shell's faces and nothing else, a map and keyframes included, and are
# refused where they mean nothing.

from __future__ import annotations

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
    from frontend._plot_ import PlotManager
    from frontend._scene_ import Scene
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )

KEY, RANGE = "bend-friction", "bend-friction-range"
V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
F = np.array([[0, 1, 2], [0, 2, 3]])
TET_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


@pytest.fixture
def scene():
    asset = AssetManager()
    asset.add.tri("sheet", V, F)
    asset.add.tet("tet", TET_V, TET_F, np.array([[0, 1, 2, 3]]))
    asset.add.tri("ball", TET_V, TET_F)
    asset.add.rod("rod", V[:2], np.array([[0, 1]]))
    return Scene("friction", PlotManager(), asset)


def test_both_reach_the_shell_alone(scene):
    scene.add("sheet").param.set(KEY, 40.0).set(RANGE, 8.0)
    scene.add("tet").at(0, 0, 3)
    scene.add("rod").at(0, 0, 6)
    fixed = scene.build(quiet=True)
    np.testing.assert_allclose(fixed._tri_param[KEY], [40.0] * 2 + [0.0] * 4)
    np.testing.assert_allclose(fixed._tri_param[RANGE], [8.0] * 2 + [10.0] * 4)
    for table in (fixed._tet_param, fixed._rod_param):
        assert not table.get(KEY) and not table.get(RANGE)


def test_maps_reach_their_faces(scene):
    sheet = scene.add("sheet")
    sheet.set_param_spatial(KEY, [0.0, 0.0, 0.0, 1.0], 30.0)
    sheet.set_param_spatial(RANGE, [0.0, 0.0, 0.0, 1.0], 40.0)
    fixed = scene.build(quiet=True)
    np.testing.assert_allclose(fixed._tri_param[KEY], [0.0, 10.0], rtol=1e-6)
    np.testing.assert_allclose(fixed._tri_param[RANGE], [10.0, 20.0], rtol=1e-6)


def test_the_friction_may_be_keyed_and_its_range_not(scene):
    sheet = scene.add("sheet")
    scene.set_param_anim_times([0.0, 1.0])
    sheet.set_param_anim(KEY, [0.0, 40.0])
    scene.build(quiet=True)
    sheet.set_param_anim(RANGE, [10.0, 20.0])
    with pytest.raises(ValueError, match=f"sheet.*keyframes '{RANGE}'"):
        scene.build(quiet=True)


@pytest.mark.parametrize("kind", ["tet", "rod", "pdrd"])
def test_refused_on_what_is_no_shell(scene, kind):
    if kind == "pdrd":
        obj = scene.add("ball").as_pdrd()
    else:
        obj = scene.add(kind)
    obj.param.set(RANGE, 5.0)
    scene.build(quiet=True)
    obj.param.set(KEY, 1.0)
    with pytest.raises(ValueError, match=f"'{KEY}', which only a shell"):
        scene.build(quiet=True)


@pytest.mark.parametrize("friction,reach", [(-1.0, 10.0), (np.nan, 10.0), (np.inf, 10.0),
                                            (5.0, 0.0), (5.0, -1.0), (5.0, np.nan)])
def test_refuses_a_value_out_of_range(scene, friction, reach):
    scene.add("sheet").param.set(KEY, friction).set(RANGE, reach)
    with pytest.raises(ValueError, match="curvature in 1/m"):
        scene.build(quiet=True)


CURVATURE = "bend-plasticity-curvature"


def test_the_plasticity_curvature_is_mapped_keyed_and_shells_only(scene):
    sheet = scene.add("sheet")
    sheet.param.set(CURVATURE, 6.0)
    scene.set_param_anim_times([0.0, 1.0])
    sheet.set_param_anim(CURVATURE, [6.0, 12.0]).set_param_spatial(CURVATURE, [0.0, 0.0, 0.0, 1.0], 18.0)
    tet = scene.add("tet").at(0, 0, 3)
    fixed = scene.build(quiet=True)
    np.testing.assert_allclose(fixed._tri_param[CURVATURE], [6.0, 10.0] + [0.0] * 4, rtol=1e-6)
    tet.param.set(CURVATURE, 1.0)
    with pytest.raises(ValueError, match=f"'{CURVATURE}', which only a shell"):
        scene.build(quiet=True)


SHARE = "bend-plasticity-share"


def test_the_plasticity_share_is_mapped_and_shells_only(scene):
    sheet = scene.add("sheet")
    sheet.param.set(SHARE, 0.5)
    sheet.set_param_spatial(SHARE, [0.0, 0.0, 0.0, 1.0], 0.2)
    tet = scene.add("tet").at(0, 0, 3)
    fixed = scene.build(quiet=True)
    np.testing.assert_allclose(fixed._tri_param[SHARE], [0.5, 0.4] + [1.0] * 4, rtol=1e-6)
    tet.param.set(SHARE, 0.5)
    with pytest.raises(ValueError, match=f"'{SHARE}', which only a shell"):
        scene.build(quiet=True)


def test_refuses_a_keyed_plasticity_share(scene):
    scene.set_param_anim_times([0.0, 1.0])
    scene.add("sheet").set_param_anim(SHARE, [1.0, 0.5])
    with pytest.raises(ValueError, match="stays as it is over time"):
        scene.build(quiet=True)


@pytest.mark.parametrize("share", [-0.1, 1.1, np.nan])
def test_refuses_a_plasticity_share_out_of_range(scene, share):
    scene.add("sheet").param.set(SHARE, share)
    with pytest.raises(ValueError, match="share from 0 to 1"):
        scene.build(quiet=True)


@pytest.mark.parametrize("curvature", [-1.0, np.nan, np.inf])
def test_refuses_a_plasticity_curvature_out_of_range(scene, curvature):
    scene.add("sheet").param.set(CURVATURE, curvature)
    with pytest.raises(ValueError, match="curvature in 1/m"):
        scene.build(quiet=True)


def test_the_folds_of_a_creeping_shell_are_listed(scene, tmp_path):
    scene.add("sheet", "still")
    scene.add("sheet", "creeps").at(0, 0, 3).param.set("bend-plasticity", 1.0)
    keyed = scene.add("sheet", "keyed").at(0, 0, 6)
    scene.set_param_anim_times([0.0, 1.0])
    keyed.set_param_anim("bend-plasticity", [0.0, 1.0])
    scene.add("tet").at(0, 0, 9).param.set("bend-plasticity", 1.0)
    fixed = scene.build(quiet=True)
    assert sorted(fixed._creep_local) == ["creeps", "keyed"]
    want = [np.sort(np.asarray(fixed._map_by_name[name])[[0, 2]]) for name in fixed._creep_local]
    np.testing.assert_array_equal(fixed._creep_edge, want)
    for edge in fixed._creep_local.values():
        np.testing.assert_array_equal(edge, [[0, 2]])


def test_an_edge_of_two_triangles_wound_apart_is_no_fold():
    assert Scene._folds(F, 4).tolist() == [2]
    assert Scene._folds(np.array([[0, 1, 2], [0, 3, 2]]), 4).tolist() == []
    # A third triangle takes 0-2's fold and gives 0-1 and 1-2 theirs.
    assert Scene._folds(np.vstack([F, [[0, 2, 1]]]), 4).tolist() == [1, 6]
