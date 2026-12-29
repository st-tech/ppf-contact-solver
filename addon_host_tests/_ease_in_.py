# File: _ease_in_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Ease In: which starts it lets through, what cannot share a scene with it, and
# what the panel says of the triangles that still wait.

from types import SimpleNamespace as NS

import numpy as np
import pytest
from conftest import load_addon_module

P = load_addon_module("core.pattern")
M = load_addon_module("models.material_maps")
T = load_addon_module("core.transitions")

REST = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
TRI = np.array([[0, 1, 2]])


def _start(stretch, limit, ease):
    P.refuse_overstretched_start(NS(name="Skirt"), REST * [stretch, 1.0, 1.0], REST, TRI, limit, ease)


def test_a_start_past_the_limit_passes_with_ease_in_only():
    with pytest.raises(P.PatternError, match="Turn on Ease In"):
        _start(1.3, 0.05, False)
    _start(1.3, 0.05, True)


def test_ease_in_has_a_largest_stretch_which_a_wider_limit_raises():
    with pytest.raises(P.PatternError, match="to ease in"):
        _start(1.6, 0.05, True)
    _start(1.6, 0.7, True)
    # A Strain Limit that varies over the cloth is known to the scene build.
    with pytest.raises(P.PatternError, match="to ease in"):
        _start(1.6, None, True)
    _start(1.6, None, False)


def _group(name="Skirt", kind="SHELL", source="UV_PATTERN", included=True, **over):
    row = NS(name=f"{name} piece", included=included, rest_shape_source=source)
    values = dict(name=name, object_type=kind, assigned_objects=[row], pin_vertex_groups=[], ease_in=False,
                  enable_strain_limit=True, enable_plasticity=False, shrink_x=1.0, shrink_y=1.0)
    return NS(**{**values, **over})


def test_it_acts_on_a_pattern_under_a_limit_only():
    assert M.eases_in(_group(ease_in=True))
    for off in (dict(), dict(ease_in=True, source="INITIAL"), dict(ease_in=True, included=False),
                dict(ease_in=True, enable_strain_limit=False), dict(ease_in=True, shrink_x=0.9),
                dict(ease_in=True, kind="SOLID")):
        assert not M.eases_in(_group(**off)), off


def test_other_writers_of_rest_shapes_are_found_anywhere_in_the_scene():
    easing = _group(ease_in=True)
    pin = NS(name="Hold", track_rest_pose_deformation=True, has_captured_anim=True)
    for kind, other in (
            ("PLASTICITY", _group("B", source="INITIAL", enable_plasticity=True)),
            ("TRACKING", _group("B", "SOLID", "INITIAL", pin_vertex_groups=[pin])),
            ("SHAPE_KEYS", _group("B", source="SHAPE_KEY_MIX"))):
        found = M.ease_in_conflict([other, easing])
        assert found[0] is easing and found[1] == kind and found[2] is other
        assert M.ease_in_conflict([other, _group()]) is None
    assert M.ease_in_conflict([easing, _group("B")]) is None


@pytest.mark.parametrize("easing, ok", [
    ({"waiting": 1240, "worst_stretch": 0.05}, True), (None, True),
    ({"waiting": "1240", "worst_stretch": 0.05}, False), ({"waiting": 3}, False),
    ({"waiting": 3, "worst_stretch": float("nan")}, False), ([3, 0.1], False)])
def test_the_status_answer_is_checked(easing, ok):
    assert (T._answer_shape_error({"rest_easing": easing}) == "") == ok
    assert T._answer_shape_error({}) == ""
