# File: addon_host_tests/_direction_pairs_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The shapes the solve cannot take, judged on a stand-in entry
# (`core/direction_pairs.py`): a zero direction with a magnitude, a Max
# Towards direction that picks no vertex, and a frame window that covers no
# time. Each guard has its refuse side and its accept side, including the
# zero and the exact-boundary cases.

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def dp():
    return load_addon_module("core.direction_pairs")


def test_a_zero_direction_with_a_magnitude_is_refused(dp):
    refusal = dp.pair_refusal("The wind", "d", (0, 0, 0), "s", 2.5)
    assert refusal and "d [0, 0, 0] has zero length but s is 2.5" in refusal
    assert dp.pair_refusal("The wind", "d", (0, 0, 0), "s", -0.001)


def test_a_zero_magnitude_or_a_nonzero_direction_is_accepted(dp):
    assert dp.pair_refusal("w", "d", (0, 0, 0), "s", 0.0) is None
    assert dp.pair_refusal("w", "d", (0, 0, 0), "s", 0) is None
    assert dp.pair_refusal("w", "d", (0, 0, 1e-30), "s", 5) is None
    assert dp.pair_refusal("w", "d", (1, 0, 0), "s", 5) is None
    assert dp.pair_refusal("w", "d", (1, 0, 0), "s", 0) is None
    assert dp.pair_refusal("w", "d", (), "s", 0) is None


def test_a_direction_below_single_precision_is_the_zero_it_is_stored_as(dp):
    # The settings hold single-precision floats: 1e-160 reads back as 0, so a
    # magnitude over it is the zero-direction shape. 1e-300 squares to zero in
    # double precision, 1e-160 does not, 1e-40 is a denormal the setting keeps.
    for tiny in (1e-160, 1e-300, 1e-50):
        assert dp.pair_refusal("w", "d", (0, 0, tiny), "s", 5), tiny
        assert dp.pair_refusal("w", "d", (tiny, -tiny, tiny), "s", 5), tiny
    assert dp.pair_refusal("w", "d", (0, 0, 1e-40), "s", 5) is None
    assert dp.pair_refusal("w", "d", (0, 0, 1e-160), "s", 0) is None


def test_a_wall_normal_below_single_precision_is_refused(dp):
    mutation = load_addon_module("core.mutation")
    for normal in ((0, 0, 0), (0, 0, 1e-160), (1e-300, 0, -1e-50)):
        assert mutation.wall_normal_refusal(normal), normal
    for normal in ((0, 0, 1), (0, 0, 1e-40), (0, 0, 5)):
        assert mutation.wall_normal_refusal(normal) is None, normal


def test_a_max_towards_direction_below_the_vertex_threshold_is_refused(dp):
    assert dp.max_towards_refusal("p", "dir", (0, 0, 0))
    assert dp.max_towards_refusal("p", "dir", (0, 0, 1e-13))
    # exactly the encoder's threshold picks a vertex
    assert dp.max_towards_refusal("p", "dir", (0, 0, 1e-12)) is None
    assert dp.max_towards_refusal("p", "dir", (0, 1, 0)) is None


def _pair_op(start, end, op_type="SPIN", **more):
    return NS(frame_start=start, frame_end=end, op_type=op_type, **more)


def test_a_window_that_covers_no_time_is_refused_with_its_ends(dp):
    for start, end in ((10, 10), (10, 9), (0, 0), (1, -5), (-3, -3)):
        refusal = dp.window_refusal(_pair_op(start, end), "Operation 0")
        assert refusal and f"from frame {start} to frame {end}" in refusal
        assert f"after frame_start ({start})" in refusal


def test_a_window_with_an_end_after_its_start_is_accepted(dp):
    assert dp.window_refusal(_pair_op(0, 1), "w") is None
    assert dp.window_refusal(_pair_op(-5, -4), "w") is None
    assert dp.window_refusal(_pair_op(1, 100000), "w") is None


def test_an_embedded_move_has_no_window_to_judge(dp):
    assert dp.window_refusal(_pair_op(5, 5, "EMBEDDED_MOVE"), "w") is None
    # a collision window has no op_type: judged
    assert dp.window_refusal(NS(frame_start=5, frame_end=5), "w")
    assert dp.window_refusal(NS(frame_start=5, frame_end=6), "w") is None


def test_a_window_bound_is_read_as_an_integer(dp):
    assert dp.window_refusal(_pair_op(3.0, 3.0), "w")
    assert dp.window_refusal(_pair_op(3.0, 4.0), "w") is None


def _spin(**kw):
    base = dict(op_type="SPIN", frame_start=0, frame_end=10,
                spin_axis=(0, 0, 1), spin_angular_velocity=5.0,
                spin_center_mode="CENTROID", spin_center_direction=(0, 0, 1),
                scale_center_mode="CENTROID", scale_center_direction=(0, 0, 1))
    base.update(kw)
    return NS(**base)


def test_a_static_spin_is_judged_on_its_window_and_its_axis(dp):
    assert dp.static_op_refusals(_spin(), "op") == []
    assert len(dp.static_op_refusals(_spin(frame_end=0), "op")) == 1
    assert len(dp.static_op_refusals(_spin(spin_axis=(0, 0, 0)), "op")) == 1
    assert len(dp.static_op_refusals(
        _spin(frame_end=0, spin_axis=(0, 0, 0)), "op")) == 2
    assert dp.static_op_refusals(
        _spin(spin_axis=(0, 0, 0), spin_angular_velocity=0), "op") == []
    # a zero axis is read only for a SPIN
    assert dp.static_op_refusals(
        _spin(op_type="MOVE", spin_axis=(0, 0, 0)), "op") == []


def test_a_pin_operation_is_judged_on_window_axis_and_max_towards(dp):
    assert dp.pin_op_refusals(_spin(), "op") == []
    assert len(dp.pin_op_refusals(_spin(frame_start=4, frame_end=4), "op")) == 1
    assert len(dp.pin_op_refusals(_spin(spin_axis=(0, 0, 0)), "op")) == 1
    zero = (0, 0, 0)
    spin = _spin(spin_center_mode="MAX_TOWARDS", spin_center_direction=zero)
    assert len(dp.pin_op_refusals(spin, "op")) == 1
    # the direction is read only while the mode is Max Towards, and only the
    # one of the operation's own type
    assert dp.pin_op_refusals(
        _spin(spin_center_direction=zero), "op") == []
    assert dp.pin_op_refusals(_spin(
        scale_center_mode="MAX_TOWARDS", scale_center_direction=zero), "op") == []
    scale = _spin(op_type="SCALE", scale_center_mode="MAX_TOWARDS",
                  scale_center_direction=zero, spin_axis=(0, 0, 0))
    assert len(dp.pin_op_refusals(scale, "op")) == 1
    ok = _spin(spin_center_mode="MAX_TOWARDS", spin_center_direction=(1, 0, 0))
    assert dp.pin_op_refusals(ok, "op") == []


def _kf(**kw):
    base = dict(enable_translational=True, enable_angular=False,
                direction=(0, 0, 0), speed=1.0, angular_axis="X",
                angular_axis_custom=(0, 0, 0), angular_speed=1.0)
    base.update(kw)
    return NS(**base)


def test_a_velocity_keyframe_is_judged_only_where_it_overwrites(dp):
    assert len(dp.velocity_keyframe_refusals(_kf(), "kf")) == 1
    assert dp.velocity_keyframe_refusals(_kf(speed=0.0), "kf") == []
    assert dp.velocity_keyframe_refusals(
        _kf(enable_translational=False), "kf") == []
    assert dp.velocity_keyframe_refusals(_kf(direction=(1, 0, 0)), "kf") == []
    # a custom axis is read only for Custom and only while spin is on
    custom = _kf(enable_translational=False, enable_angular=True,
                 angular_axis="CUSTOM")
    assert len(dp.velocity_keyframe_refusals(custom, "kf")) == 1
    assert dp.velocity_keyframe_refusals(
        _kf(enable_translational=False, enable_angular=True), "kf") == []
    assert dp.velocity_keyframe_refusals(
        _kf(enable_translational=False, enable_angular=False,
            angular_axis="CUSTOM"), "kf") == []
    assert dp.velocity_keyframe_refusals(
        _kf(enable_translational=False, enable_angular=True,
            angular_axis="CUSTOM", angular_speed=0.0), "kf") == []
    both = _kf(enable_angular=True, angular_axis="CUSTOM")
    assert len(dp.velocity_keyframe_refusals(both, "kf")) == 2


def test_a_wind_keyframe_hold_is_not_judged(dp):
    kf = NS(use_hold=False, wind_direction_value=(0, 0, 0),
            wind_strength_value=3.0)
    assert dp.wind_keyframe_refusal(kf, "kf")
    kf.use_hold = True
    assert dp.wind_keyframe_refusal(kf, "kf") is None
    kf.use_hold = False
    kf.wind_strength_value = 0.0
    assert dp.wind_keyframe_refusal(kf, "kf") is None


def test_the_first_wind_keyframe_belongs_to_the_scene_wind(dp):
    def kf(frame, strength):
        return NS(frame=frame, use_hold=False, wind_direction_value=(0, 0, 0),
                  wind_strength_value=strength)
    item = NS(keyframes=[kf(0, 9.0), kf(5, 0.0), kf(7, 2.0)])
    out = dp.wind_list_refusals(None, item)
    assert len(out) == 1 and "frame 7" in out[0]
    assert dp.wind_list_refusals(None, NS(keyframes=[kf(0, 9.0)])) == []
    assert dp.wind_list_refusals(None, NS(keyframes=[])) == []


def test_resulting_lays_updates_over_an_entry_and_none_leaves_a_field(dp):
    entry = NS(a=1, b=2)
    view = dp.Resulting(entry, {"a": 10, "b": None})
    assert view.a == 10 and view.b == 2
    zero = dp.Resulting(entry, {"a": 0})
    assert zero.a == 0
    with pytest.raises(AttributeError):
        view.c
    with pytest.raises(AttributeError):
        view._private
    new = dp.Resulting(None, {"a": 5}, {"a": 1, "b": 7})
    assert new.a == 5 and new.b == 7
    with pytest.raises(AttributeError):
        new.c


def test_rna_defaults_reads_arrays_and_scalars_and_skips_rna_type(dp):
    struct = NS(properties=[
        NS(identifier="rna_type", default=1),
        NS(identifier="vec", is_array=True, default_array=[0.0, 1.0]),
        NS(identifier="n", is_array=False, default=3),
        NS(identifier="coll"),
    ])
    assert dp.rna_defaults(struct) == {"vec": (0.0, 1.0), "n": 3}


def test_a_window_is_judged_and_shown_in_whole_frames(dp):
    refusal = dp.window_refusal(_pair_op(3.2, 3.9), "w")
    assert refusal and "from frame 3 to frame 3" in refusal


def test_a_view_can_be_copied_before_its_fields_exist(dp):
    import copy
    view = dp.Resulting(NS(a=1), {"a": 2})
    again = copy.copy(view)
    assert again.a == 2
    assert copy.deepcopy(view).a == 2
