# The widest open seam of a simulation: when the panel and get_remote_status
# name it, and when they say nothing.

import sys
from types import ModuleType
from types import SimpleNamespace as NS

import pytest
from conftest import load_addon_module

S = load_addon_module("core.sew_first")
T = load_addon_module("core.transitions")


@pytest.fixture(autouse=True)
def _encoder(monkeypatch):
    # The package needs Blender's modules; bl_tailor_open_seam runs the real one.
    name = "blender_addon.core.encoder"
    encoder = ModuleType(name)
    encoder.resolve_world_scaling = lambda state: state.world_scaling
    monkeypatch.setitem(sys.modules, name, encoder)


def _state(scale=1.0):
    return NS(world_scaling=scale)


def _answer(gap, closing=0.0, name="Sleeve L"):
    return {"frame": 60, "stitch_gap": {"gap": gap, "vertex": 7, "object": name, "closing": closing}}


def test_absent_without_stitches():
    assert S.open_seam(_state(), {"frame": 60}) is None
    assert S.open_seam(_state(), {}) is None


def test_a_loaded_stitch_under_the_limit_is_sewn():
    assert S.open_seam(_state(), _answer(0.0032)) is None
    assert S.open_seam(_state(), _answer(0.005)) is None


def test_over_the_limit_it_is_named():
    assert S.open_seam(_state(), _answer(0.0072)) == {"object": "Sleeve L", "mm": 7.2}
    assert S.open_seam(_state(), _answer(0.0072, name=None)) == {"object": None, "mm": 7.2}


def test_nothing_is_said_while_the_seams_draw_together():
    # What the frame was solved with decides, whatever Sew First says by now.
    for closing, seen in ((1.0, False), (0.04, False), (0.0, True), (0, True)):
        assert (S.open_seam(_state(), _answer(0.03, closing)) is not None) == seen, closing


def test_the_limit_is_real_cloth_in_a_scaled_scene():
    # A scene modeled ten times too large: 30 mm of it are 3 mm of cloth.
    assert S.open_seam(_state(scale=0.1), _answer(0.030)) is None
    assert S.open_seam(_state(scale=0.1), _answer(0.072)) == {"object": "Sleeve L", "mm": 7.2}
    # And one modeled ten times too small.
    assert S.open_seam(_state(scale=10.0), _answer(0.0032)) == {"object": "Sleeve L", "mm": 32.0}


@pytest.mark.parametrize("widest, ok", [
    ({"gap": 0.007, "closing": 0.5, "object": "Sleeve L"}, True), ({"gap": 0, "closing": 0, "object": None}, True),
    (None, True), ({"gap": "0.007", "closing": 0.0, "object": "A"}, False),
    ({"gap": float("nan"), "closing": 0.0, "object": "A"}, False), ({"gap": -1.0, "closing": 0.0, "object": "A"}, False),
    ({"gap": 0.007, "object": "A"}, False), ({"gap": 0.007, "closing": None, "object": "A"}, False),
    ({"gap": 0.007, "closing": 0.0}, False), ({"gap": 0.007, "closing": 0.0, "object": 3}, False), ([0.007], False)])
def test_the_status_answer_is_checked(widest, ok):
    assert (T._answer_shape_error({"stitch_gap": widest}) == "") == ok
