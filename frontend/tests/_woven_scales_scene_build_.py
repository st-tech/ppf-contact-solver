# File: frontend/tests/_woven_scales_scene_build_.py
# License: Apache v2.0
#
# `warp-scale`, `weft-scale` and `shear-scale` through `Scene.build()`: they
# reach the shell's faces and nothing else, a map and keyframes included, and
# are refused on an object that cannot carry them. `shear-limit` likewise, and
# a start past it.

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

KEYS = ("warp-scale", "weft-scale", "shear-scale")
V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
F = np.array([[0, 1, 2], [0, 2, 3]])
UV = [V[f][:, :2].astype(np.float32) for f in F]
TET_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
TET_F = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])


@pytest.fixture
def scene():
    asset = AssetManager()
    asset.add.tri("sheet", V, F)
    asset.add.tet("tet", TET_V, TET_F, np.array([[0, 1, 2, 3]]))
    return Scene("woven", PlotManager(), asset)


def test_the_scales_reach_the_shell_alone(scene):
    sheet = scene.add("sheet").set_uv(UV)
    scene.add("tet").at(0, 0, 3)
    for i, key in enumerate(KEYS):
        sheet.param.set(key, 0.5 + i)
    fixed = scene.build(quiet=True)
    for i, key in enumerate(KEYS):
        np.testing.assert_allclose(fixed._tri_param[key], [0.5 + i] * 2 + [1.0] * 4)
        assert not fixed._tet_param.get(key)


def test_a_map_reaches_its_faces(scene):
    sheet = scene.add("sheet").set_uv(UV)
    sheet.set_param_spatial("shear-scale", [1.0, 1.0, 1.0, 0.0], 0.1)
    fixed = scene.build(quiet=True)
    np.testing.assert_allclose(fixed._tri_param["shear-scale"], [0.1, 0.4], rtol=1e-6)


def test_ones_need_neither_the_model_nor_a_uv_map(scene):
    scene.add("sheet").param.set("model", "arap")
    scene.build(quiet=True)


@pytest.mark.parametrize("key", KEYS)
@pytest.mark.parametrize("how", ["value", "map", "keyed"])
@pytest.mark.parametrize("why", ["no UV map", "baraff-witkin", "only a shell"])
def test_refuses_what_cannot_carry_it(scene, key, how, why):
    obj = scene.add("tet" if why == "only a shell" else "sheet")
    if why == "baraff-witkin":
        obj.set_uv(UV).param.set("model", "arap")
    if how == "value":
        obj.param.set(key, 0.5)
    elif how == "map":
        obj.set_param_spatial(key, [0.0, 0.0, 0.0, 1.0], 0.5)
    elif why == "only a shell":
        with pytest.raises(ValueError, match="tetrahedral"):
            obj.set_param_anim(key, [1.0, 0.5])
        return
    else:
        scene.set_param_anim_times([0.0, 1.0])
        obj.set_param_anim(key, [1.0, 0.5])
    with pytest.raises(ValueError, match=f"{key}.*{why}"):
        scene.build(quiet=True)


@pytest.mark.parametrize(
    "key,value", [("warp-scale", 0.0), ("weft-scale", -1.0), ("shear-scale", -0.1),
                  ("shear-scale", float("nan"))]
)
def test_refuses_a_value_out_of_range(scene, key, value):
    scene.add("sheet").set_uv(UV).param.set(key, value)
    with pytest.raises(ValueError, match=key):
        scene.build(quiet=True)


def limited(scene, shear=30.0, uv=UV):
    sheet = scene.add("sheet")
    if uv is not None:
        sheet.set_uv(uv)
    sheet.param.set("strain-limit", 0.05).set("shear-limit", shear)
    return sheet


def test_the_shear_limit_reaches_the_faces(scene):
    limited(scene).set_param_spatial("shear-limit", [0.0, 0.0, 0.0, 1.0], 60.0)
    fixed = scene.build(quiet=True)
    np.testing.assert_allclose(fixed._tri_param["shear-limit"], [30.0, 40.0], rtol=1e-6)


def rest_sheared(degrees, turn=0.0, mirrored=False):
    """A rest shape against which the flat sheet is sheared by `degrees`, and the
    UV map whose axes are the fibers at rest, the whole turned by `turn`."""
    shear = np.radians(degrees)
    # Warp along x and weft leaning toward it now; square to each other at rest.
    now = np.array([[1.0, np.sin(shear)], [0.0, np.cos(shear)]])
    rest = V.copy()
    rest[:, :2] = V[:, :2] @ np.linalg.inv(now).T
    uv = [rest[f][:, :2].astype(np.float32) for f in F]
    if mirrored:
        uv = [u * np.float32([-1, 1]) for u in uv]
    c, s = np.cos(turn), np.sin(turn)
    rest[:, :2] = rest[:, :2] @ np.array([[c, -s], [s, c]]).T
    return rest, uv


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("turn", [0.0, 0.7, 2.5])
def test_a_start_past_the_shear_limit_is_refused_or_eased(scene, turn, mirrored):
    rest, uv = rest_sheared(25.0, turn, mirrored)
    limited(scene, uv=uv).set_rest_vert(rest)
    # Inside, though far past the strain limit on the bias.
    scene.build(quiet=True)
    rest, uv = rest_sheared(35.0, turn, mirrored)
    scene.clear()
    sheet = limited(scene, uv=uv).set_rest_vert(rest)
    with pytest.raises(ValueError, match="sheared 35.0 degrees"):
        scene.build(quiet=True)
    sheet.param.set("ease-rest-shape", 1.0)
    scene.build(quiet=True)


@pytest.mark.parametrize("shear", [-1.0, 90.0, float("nan")])
def test_refuses_a_shear_limit_out_of_range(scene, shear):
    limited(scene, shear)
    with pytest.raises(ValueError, match="shear-limit"):
        scene.build(quiet=True)


def test_refuses_a_shear_limit_it_cannot_hold(scene):
    limited(scene, uv=None)
    with pytest.raises(ValueError, match="no UV map"):
        scene.build(quiet=True)
    scene.clear()
    limited(scene).param.set("strain-limit", 0.0)
    with pytest.raises(ValueError, match="no 'strain-limit'"):
        scene.build(quiet=True)
    scene.clear()
    scene.set_param_anim_times([0.0, 1.0])
    limited(scene).set_param_anim("shear-limit", [30.0, 20.0])
    with pytest.raises(ValueError, match="keyframes 'shear-limit'"):
        scene.build(quiet=True)
    scene.clear()
    limited(scene, 0.0).set_param_spatial("shear-limit", [0.0, 0.0, 0.0, 1.0], 30.0)
    with pytest.raises(ValueError, match="whole shell"):
        scene.build(quiet=True)
