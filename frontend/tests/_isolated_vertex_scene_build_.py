# File: frontend/tests/_isolated_vertex_scene_build_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# `Scene.build()` refuses a vertex that no element uses and no pin holds: it has
# no mass, so the solve fails on a singular system before its first frame, and
# on a static object it aborts the collision-mesh build. A pinned one is
# prescribed and builds.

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
    from frontend._plot_ import PlotManager
    from frontend._scene_ import Scene
except ImportError:
    pytest.skip(
        "frontend._rust extension not built; run `cargo build --release` first",
        allow_module_level=True,
    )

SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_isolated_vertex"

# A triangle and, last, a vertex on nothing.
TRI_V = np.array(
    [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1], [0.5, 0.3, 0.5]]
)
TRI_F = np.array([[0, 1, 2]], dtype=np.int32)
ROD_V = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.5, 0.3, 0.5]])
ROD_E = np.array([[0, 1]], dtype=np.int32)


@pytest.fixture
def scene():
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)
    SCRATCH_ROOT.mkdir(parents=True)
    asset = AssetManager()
    asset.add.tri("sheet", TRI_V, TRI_F)
    asset.add.rod("rope", ROD_V, ROD_E)
    yield Scene("isolated-vertex", PlotManager(), asset)
    shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


@pytest.mark.parametrize(
    "asset, index", [("sheet", 3), ("rope", 2)], ids=["shell", "rod"]
)
def test_a_loose_vertex_is_refused_by_object_and_index(scene, asset, index):
    scene.add(asset)
    with pytest.raises(ValueError, match=f"'{asset}' has 1 isolated.*index {index}\\..*Scan Selected Meshes"):
        scene.build(quiet=True)


def test_a_loose_vertex_of_a_static_collider_is_refused(scene):
    scene.add("sheet").pin()
    scene.add("rope").at(0.0, 0.5, 0.0).pin([0, 1, 2])
    with pytest.raises(ValueError, match="'sheet' has 1 isolated.*from the collider"):
        scene.build(quiet=True)


def test_a_pinned_loose_vertex_builds(scene):
    scene.add("sheet").pin([3])
    scene.build(quiet=True)


def test_a_loose_vertex_a_stitch_refers_to_builds_with_a_warning(scene):
    scene._asset.add.stitch("hold", (
        np.array([[3, 0, 0, 0]]), np.array([[1.0, 1.0, 0.0, 0.0]])))
    scene.add("sheet").stitch("hold")
    with pytest.warns(FutureWarning, match="held by its stitch"):
        scene.build(quiet=True)
