# File: frontend/tests/_material_schedule_times_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The keyframe times the per-frame material tables are written at (public issue
# 177). A map that changes over time brings its own list, so it takes effect in a
# scene that sets none; where the scene has times as well, the tables are written
# at the union of the two and both schedules keep their values there.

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

SCRATCH_ROOT = REPO_ROOT / "frontend" / "tests" / "_scratch_material_schedule"

SQUARE = (
    np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 1.0], [0.0, 0.0, 1.0]]),
    np.array([[0, 2, 1], [0, 3, 2]], dtype=np.uint32),
)


@pytest.fixture
def scene():
    SCRATCH_ROOT.mkdir(parents=True, exist_ok=True)
    try:
        asset = AssetManager()
        asset.add.tri("square", *SQUARE)
        yield Scene("material_schedule", PlotManager(), asset)
    finally:
        shutil.rmtree(SCRATCH_ROOT, ignore_errors=True)


def table(fixed, key):
    """The key's value on the first triangle, per keyframe."""
    return [frame[0] for frame in fixed._tri_param_anim[key]]


def rising_map(obj, times):
    obj.param.set("bend", 1.0)
    obj.set_param_spatial_anim("bend", [np.zeros(4), np.ones(4)], times, 5.0)


def test_a_map_over_time_needs_no_scene_times(scene):
    rising_map(scene.add("square"), [0.0, 2.0])
    fixed = scene.build(quiet=True)
    assert fixed._param_anim_times == [0.0, 2.0]
    assert table(fixed, "bend") == pytest.approx([1.0, 5.0])


def test_the_two_schedules_are_joined(scene):
    obj = scene.add("square")
    rising_map(obj, [0.0, 2.0])
    scene.set_param_anim_times([0.0, 1.0, 4.0])
    obj.set_param_anim("friction", [0.0, 0.2, 0.8])
    fixed = scene.build(quiet=True)
    assert fixed._param_anim_times == [0.0, 1.0, 2.0, 4.0]
    assert table(fixed, "bend") == pytest.approx([1.0, 3.0, 5.0, 5.0])
    assert table(fixed, "friction") == pytest.approx([0.0, 0.2, 0.4, 0.8])


def test_scene_times_alone_are_written_as_given(scene):
    obj = scene.add("square")
    scene.set_param_anim_times([0.0, 1.0, 4.0])
    obj.set_param_anim("friction", [0.0, 0.2, 0.8])
    fixed = scene.build(quiet=True)
    assert fixed._param_anim_times == [0.0, 1.0, 4.0]
    assert table(fixed, "friction") == [0.0, 0.2, 0.8]


def test_values_without_scene_times_are_refused_by_name(scene):
    scene.add("square").set_param_anim("friction", [0.0, 0.2])
    with pytest.raises(ValueError, match="'friction'.*set_param_anim_times"):
        scene.build(quiet=True)


def test_a_count_that_differs_from_the_scene_times_is_refused(scene):
    scene.set_param_anim_times([0.0, 1.0, 4.0])
    scene.add("square").set_param_anim("friction", [0.0, 0.2])
    with pytest.raises(ValueError, match="2 values.*3"):
        scene.build(quiet=True)
