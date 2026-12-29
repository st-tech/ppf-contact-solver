# File: _pin_follows_a_surface_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin that follows a collider's skin: each point keeps its offset from the
# nearest skin of the starting pose and turns with it, and nothing else may move
# such a pin.

import types

import numpy as np
import pytest

from conftest import load_addon_module

pin_follow = load_addon_module("core.pin_follow")


def _tube(rings=13, sides=16, radius=0.1, length=1.0):
    along = np.linspace(0.0, length, rings)
    turn = np.linspace(0.0, 2.0 * np.pi, sides, endpoint=False)
    rest = np.array([[x, radius * np.cos(a), radius * np.sin(a)] for x in along for a in turn])
    faces = []
    for i in range(rings - 1):
        for j in range(sides):
            a, b = i * sides + j, i * sides + (j + 1) % sides
            faces += [(a, b, b + sides), (a, b + sides, a + sides)]
    return rest, np.array(faces)


def _nearest(points, rest, faces):
    """The nearest triangle and the point on it, by brute force on a fine
    sampling of every triangle."""
    grid = [(i / 40, j / 40) for i in range(41) for j in range(41 - i)]
    u, v = np.array(grid).T
    a, b, c = (rest[faces[:, k]] for k in range(3))
    spots = (a[:, None] * (1 - u - v)[None, :, None] + b[:, None] * u[None, :, None]
             + c[:, None] * v[None, :, None])
    found = [np.unravel_index(np.argmin(np.linalg.norm(spots - p, axis=2)), spots.shape[:2]) for p in points]
    return [f for f, _ in found], [spots[f, k] for f, k in found]


def _bent(rest, angle):
    """The tube bent along a circle that turns by *angle* over its length."""
    r = 1.0 / angle
    t = rest[:, 0] * angle
    return np.column_stack([(r - rest[:, 1]) * np.sin(t), r - (r - rest[:, 1]) * np.cos(t), rest[:, 2]])


def _band(offset=0.004, n=40):
    turn = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + 0.013
    r = 0.1 * np.cos(np.pi / 16) + offset
    return np.column_stack([np.full(n, 0.52), r * np.cos(turn), r * np.sin(turn)])


@pytest.fixture
def bound():
    rest, faces = _tube()
    points = _band()
    face, spot = _nearest(points, rest, faces)
    return pin_follow.Binding(points, rest, faces, face, spot), rest, points


def test_the_start_pose_is_unchanged(bound):
    binding, rest, points = bound
    assert np.abs(binding.at(rest[binding.vertices]) - points).max() < 1e-14


def test_a_rigid_motion_carries_the_points_exactly(bound):
    binding, rest, points = bound
    c, s = np.cos(2.5), np.sin(2.5)
    turn = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    shift = np.array([3.0, -2.0, 0.5])
    moved = binding.at((rest @ turn.T + shift)[binding.vertices])
    assert np.abs(moved - (points @ turn.T + shift)).max() < 1e-12


@pytest.mark.parametrize("angle", [0.3, 1.0, 1.6])
def test_a_bending_tube_keeps_the_band_on_its_skin(bound, angle):
    binding, rest, points = bound
    moved = binding.at(_bent(rest, angle)[binding.vertices])
    # The skin the band sits on, bent by the same map: it stays within 2% of
    # the tube's radius of where the bend itself takes it.
    assert np.abs(moved - _bent(points, angle)).max() < 0.002
    # A pin that stays behind is far away by then.
    assert np.linalg.norm(points - _bent(points, angle), axis=1).max() > 0.03


def test_only_the_faces_around_the_band_are_read(bound):
    binding, rest, _ = bound
    assert len(binding.vertices) < len(rest)


def test_a_collapsed_skin_gives_finite_places(bound):
    binding, rest, _ = bound
    assert np.isfinite(binding.at(np.zeros((len(binding.vertices), 3)))).all()


def _pin(**fields):
    return types.SimpleNamespace(**{"follow_name": "", "follow_uuid": "", "operations": [], **fields})


def test_what_a_pin_may_follow_with():
    shell = types.SimpleNamespace(object_type="SHELL")
    assert pin_follow.pin_refusal(shell, "MESH", False) == ""
    assert pin_follow.pin_refusal(shell, "CURVES", False) == ""
    assert "Hair Curves" in pin_follow.pin_refusal(shell, "CURVE", False)
    assert "already moves" in pin_follow.pin_refusal(shell, "MESH", True)
    assert "PDRD" in pin_follow.pin_refusal(types.SimpleNamespace(object_type="PDRD"), "MESH", False)


def test_nothing_else_moves_a_pin_that_follows():
    profile = load_addon_module("core.profile")
    following = _pin(follow_name="Figure", has_captured_anim=False)
    assert "follows a surface" in pin_follow.other_motion_refusal(following)
    assert "follows a surface" in profile.pin_motion_refusal(following, ["SPIN"])
    assert profile.pin_motion_refusal(following, []) is None
    assert pin_follow.other_motion_refusal(_pin()) == ""
    assert profile.pin_motion_refusal(_pin(has_captured_anim=False), ["SPIN"]) is None


def test_a_following_pin_is_not_plain():
    groups = load_addon_module("models.groups")
    shell = types.SimpleNamespace(object_type="SHELL")
    held = {"use_pin_duration": False, "use_pull": False, "allow_intersection": False}
    assert groups.pin_is_plain(shell, _pin(**held))
    assert not groups.pin_is_plain(shell, _pin(follow_name="Figure", **held))
