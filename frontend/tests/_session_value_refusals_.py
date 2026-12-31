# File: tests/_session_value_refusals_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# A session value no run can start with is refused at build, by name.

import numpy as np
import pytest

from frontend._session_values_ import NOT_NEGATIVE, POSITIVE

V = np.array([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.1]])
F = np.array([[0, 1, 2]], dtype=np.int32)


def _session(app_name):
    from frontend import App

    app = App.create(app_name)
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    scene.add("sheet")
    return app.session.create(scene.build())


@pytest.mark.parametrize(
    "key, value",
    [
        ("fps", 0),
        ("frames", -1),
        ("min-newton-steps", -1),
        ("cg-max-iter", -1),
        ("gravity", [0.0, float("nan"), 0.0]),
    ],
)
def test_session_value_is_refused_by_name(key, value):
    session = _session("value-refusal")
    session.param.set(key, value)
    with pytest.raises(ValueError, match=f"'{key}' is"):
        session.build()


@pytest.mark.parametrize(
    "key, value",
    [
        ("cg-max-iter", 0),
        ("cg-tol", 0.0),
        ("cg-tol", -1.0),
        ("gravity", [0.0, float("-inf"), 0.0]),
    ],
)
def test_a_value_a_still_scene_ran_with_warns(key, value):
    session = _session("value-that-ran")
    session.param.set(key, value)
    with pytest.warns(FutureWarning, match=f"'{key}' is"):
        session.build()


@pytest.mark.parametrize("key", NOT_NEGATIVE)
def test_a_number_below_zero_is_refused_and_zero_taken(key):
    accepted = _session("value-zero")
    accepted.param.set(key, 0.0)
    accepted.build()
    session = _session("value-below-zero")
    session.param.set(key, -1.0)
    with pytest.raises(ValueError, match=f"'{key}' is -1.0: it must be 0 or more"):
        session.build()


@pytest.mark.parametrize("key", POSITIVE)
def test_a_number_that_must_be_positive_is_refused_at_zero(key):
    session = _session("value-at-zero")
    session.param.set(key, 0.0)
    with pytest.raises(ValueError, match=f"'{key}' is 0.0: it must be more than 0"):
        session.build()


def test_a_scheduled_value_is_refused_too():
    session = _session("value-scheduled")
    session.param.dyn("air-density").time(0.5).change(-2.0)
    with pytest.raises(ValueError, match="'air-density' is -2.0"):
        session.build()


def _scene(app_name, key, value):
    from frontend import App

    app = App.create(app_name)
    app.asset.add.tri("sheet", V, F)
    scene = app.scene.create()
    scene.add("sheet").param.set(key, value)
    return scene


def test_a_negative_contact_offset_is_refused_by_name():
    with pytest.raises(ValueError, match="'sheet': 'contact-offset' is -0.001"):
        _scene("offset-refusal", "contact-offset", -0.001).build()


def test_shrink_on_a_shell_is_refused_and_one_is_taken():
    _scene("shrink-default", "shrink", 1.0).build()
    with pytest.raises(ValueError, match="'shrink' is 0.8.*'shrink-x' and 'shrink-y'"):
        _scene("shrink-refusal", "shrink", 0.8).build()


def test_the_record_of_refused_values_names_every_rule():
    from frontend._compat_ import NOW_REFUSED

    assert set(NOW_REFUSED) == {
        *NOT_NEGATIVE, *POSITIVE, "contact-offset", "stitch-stiffness",
        "sand-friction", "sand-particle-mass", "shrink",
    }


def _grains(app_name, key, value):
    from frontend import App

    app = App.create(app_name)
    app.asset.add.points("grains", V)
    scene = app.scene.create()
    scene.add("grains").param.set("contact-offset", 0.005).set(key, value)
    return scene


def test_a_negative_stitch_stiffness_is_refused_and_zero_taken():
    _scene("stitch-zero", "stitch-stiffness", 0.0).build()
    with pytest.raises(ValueError, match="'sheet': 'stitch-stiffness' is -1.0"):
        _scene("stitch-negative", "stitch-stiffness", -1.0).build()


def test_a_negative_sand_friction_is_refused_and_zero_taken():
    _grains("sand-zero", "sand-friction", 0.0).build()
    with pytest.raises(ValueError, match="'grains': 'sand-friction' is -0.5"):
        _grains("sand-negative", "sand-friction", -0.5).build()


@pytest.mark.parametrize("value", [0.0, -0.001])
def test_a_sand_grain_without_mass_is_refused(value):
    with pytest.raises(ValueError, match="'sand-particle-mass' is .*more than 0"):
        _grains("sand-mass", "sand-particle-mass", value).build()


# Refused by earlier releases too, pinned here beside the others.
def test_restitution_and_gap_limit_outside_their_range_are_refused():
    with pytest.raises(ValueError, match="restitution"):
        _scene("restitution-negative", "restitution", -0.5).build()
    with pytest.raises(ValueError, match="contact-gap-limit -0.1"):
        _scene("limit-negative", "contact-gap-limit", -0.1).build()
    _scene("limit-off", "contact-gap-limit", 0.0).build()
