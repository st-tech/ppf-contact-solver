# File: _angle_maps_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# The maths of the Rest Angle Maps (``core/angle_maps.py``).

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "blender_addon" / "core" / "angle_maps.py"
_SPEC = importlib.util.spec_from_file_location("_angle_maps_core", _PATH)
am = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(am)


def sheet(n, size=1.0):
    """A flat square, front up, of ``n`` by ``n`` squares cut in two."""
    x, y = np.meshgrid(np.linspace(0.0, size, n + 1), np.linspace(0.0, size, n + 1), indexing="ij")
    points = np.stack([x.ravel(), y.ravel(), np.zeros(x.size)], axis=1)
    i, j = (k.ravel() for k in np.meshgrid(np.arange(n), np.arange(n), indexing="ij"))
    a = i * (n + 1) + j
    b, c, d = a + n + 1, a + n + 2, a + 1
    return points, np.concatenate([np.stack([a, b, c], axis=1), np.stack([a, c, d], axis=1)])


def curvature(n):
    """Of a wave along x of height 0.01 and length 0.5, on the sheet: the angle
    of the edges across x at the crest, per length."""
    points, tri = sheet(n)
    edges, faces = am.interior_edges(tri)
    height = 0.01 * np.cos(4.0 * np.pi * points[:, 0])
    angles = am.raised_angles(points, tri, edges, faces, height)
    at = points[edges]
    across = (np.abs(at[:, 0, 0] - at[:, 1, 0]) < 1e-9) & (np.abs(at[:, 0, 0] - 0.5) < 1e-9)
    return np.radians(angles[across]) * n


def test_edges_are_the_shared_ones_once():
    points, tri = sheet(3)
    edges, faces = am.interior_edges(tri)
    assert len(edges) == 21 == len({tuple(sorted(e)) for e in edges.tolist()})
    for (a, b), (f, g) in zip(edges.tolist(), faces.tolist()):
        assert {a, b} <= set(tri[f]) & set(tri[g])


def test_edges_without_two_agreeing_faces_have_no_angle():
    pair = [[0, 1, 2], [2, 1, 3]]
    assert len(am.interior_edges(pair)[0]) == 1
    assert len(am.interior_edges([pair[0], [1, 2, 3]])[0]) == 0, "turned over"
    assert len(am.interior_edges([*pair, [1, 2, 4]])[0]) == 0, "crowded"
    assert len(am.interior_edges(np.empty((0, 3)))[0]) == 0


def test_turned_faces_are_counted():
    _, tri = sheet(4)
    assert am.opposed_winding_edges(tri) == 0 == am.opposed_winding_edges(np.empty((0, 3)))
    tri[0] = tri[0][::-1]
    assert am.opposed_winding_edges(tri) == 2, "a corner's lower face has two neighbors"


def test_a_fold_toward_the_front_is_positive():
    points = np.array([[0, 0, 0], [0, 1, 0], [-1, 0, 0], [1, 0, 1]], float)  # The right side goes up.
    tri = np.array([[0, 1, 2], [1, 0, 3]])
    assert (np.cross(points[1] - points[0], points[2] - points[0])[2]) > 0.0
    edges, faces = am.interior_edges(tri)
    assert am.fold_angles(points, tri, edges, faces) == pytest.approx([45.0])
    points[3, 2] = -1.0
    assert am.fold_angles(points, tri, edges, faces) == pytest.approx([-45.0])


def test_a_wave_has_its_curvature_on_every_mesh():
    # A crest folds to the back, by height * (2 pi / length)^2 per length.
    known = -0.01 * (4.0 * np.pi) ** 2
    for n in (20, 40, 80):
        found = curvature(n)
        assert len(found) == n and found == pytest.approx(known, rel=0.05)


def test_random_heights_repeat_and_have_their_size():
    points, _ = sheet(120, size=4.0)
    first = am.random_heights(points, 0.02, 0.3, 7)
    assert np.array_equal(first, am.random_heights(points, 0.02, 0.3, 7))
    assert not np.allclose(first, am.random_heights(points, 0.02, 0.3, 8))
    assert first.std() == pytest.approx(0.02 / (2.0 * np.sqrt(2.0)), rel=0.25)
    assert np.allclose(am.random_heights(2.0 * points, 0.02, 0.6, 7), first), "scaled with its size"


def test_no_height_no_angle():
    points, tri = sheet(10)
    edges, faces = am.interior_edges(tri)
    height = am.random_heights(points, 0.02, 0.3, 1) * (points[:, 0] < 0.45)
    angles = am.raised_angles(points, tri, edges, faces, height)
    far = points[edges][:, :, 0].min(axis=1) > 0.65
    assert far.any() and np.abs(angles[far]).max() == 0.0
    assert np.abs(angles).max() > 1.0


def test_attribute_values_follow_the_edge_whichever_way():
    got = am.attribute_angles([[4, 1], [2, 3]], [10.0, -5.0], [[1, 4], [2, 3], [0, 1]], 5)
    assert got.tolist() == [10.0, -5.0, 0.0]


def test_a_steady_strength_is_one_key_and_a_ramp_two():
    edges = np.array([[0, 1], [1, 2], [2, 3]])
    layers = [[10.0, 0.0, 0.0], [0.0, 0.0, 20.0]]
    times = np.arange(11) / 10.0
    e, t, v = am.combined(edges, layers, times, np.ones((11, 2)))
    assert e.tolist() == [[0, 1], [2, 3]] and t.tolist() == [0.0] and v.tolist() == [[10.0, 20.0]]
    fade = np.stack([1.0 - times, times], axis=1)
    e, t, v = am.combined(edges, layers, times, fade)
    assert t.tolist() == [0.0, 1.0] and v.tolist() == [[10.0, 0.0], [0.0, 20.0]]
    assert e.dtype == np.uint32 and t.dtype == v.dtype == np.float32


def test_a_smooth_curve_keeps_few_keys_near_it():
    times = np.arange(300) / 30.0
    curve = 0.5 - 0.5 * np.cos(times)
    _, t, v = am.combined([[0, 1]], [[30.0]], times, curve[:, None])
    assert len(t) < 80
    assert np.abs(np.interp(times, t, v[:, 0]) - 30.0 * curve).max() < 1.5 * am.KEY_SLACK


def test_nothing_bent_sends_nothing():
    for layers, strength in (([[0.0]], 1.0), ([[5.0]], 0.0)):
        e, t, v = am.combined([[0, 1]], layers, [0.0], [[strength]])
        assert not len(e) and not len(t) and not v.size


def crest_gaps(points, height, way):
    """The mean distance between zero crossings along *way* on a square sheet."""
    n = int(round(len(points) ** 0.5))
    grid = height.reshape(n, n)
    rows = grid if way == "y" else grid.T
    crossings = (np.signbit(rows[:, 1:]) != np.signbit(rows[:, :-1])).sum()
    return n / max(1, crossings)


@pytest.mark.parametrize("scale", [(1.0, 1.0), (0.2, 3.0)])
def test_long_wrinkles_run_along_their_direction_at_their_size(scale):
    """The size is a length on the cloth, however the UV map is scaled."""
    points, tri = sheet(96, 2.0)
    uv = points[:, :2] * scale
    for seed in range(4):
        even = am.directed_heights(points, tri, uv[tri], 0.02, 0.2, seed, 1.0, 0.0)
        along_u = am.directed_heights(points, tri, uv[tri], 0.02, 0.2, seed, 4.0, 0.0)
        along_v = am.directed_heights(points, tri, uv[tri], 0.02, 0.2, seed, 4.0, 90.0)
        assert crest_gaps(points, even, "x") == pytest.approx(crest_gaps(points, even, "y"), rel=0.35)
        assert crest_gaps(points, along_u, "x") > 2.5 * crest_gaps(points, along_u, "y")
        assert crest_gaps(points, along_v, "y") > 2.5 * crest_gaps(points, along_v, "x")
        assert crest_gaps(points, along_u, "y") == pytest.approx(crest_gaps(points, even, "y"), rel=0.35)
        assert along_u.std() == pytest.approx(even.std(), rel=0.4)


def test_long_wrinkles_measure_each_island_and_join_at_its_border():
    points, tri = sheet(48, 2.0)
    uv = points[tri][:, :, :2].copy()
    right = points[tri][:, :, 0].mean(axis=1) > 1.0
    uv[right] = uv[right] * 0.1 + 5.0
    height = am.directed_heights(points, tri, uv, 0.02, 0.2, 3, 4.0, 0.0).reshape(49, 49)
    for half in (height[:24], height[25:]):
        along = (np.signbit(half[1:]) != np.signbit(half[:-1])).mean()
        across = (np.signbit(half[:, 1:]) != np.signbit(half[:, :-1])).mean()
        assert across > 2.0 * along
    assert np.isfinite(height).all()


def test_long_wrinkles_need_a_map_with_area():
    points, tri = sheet(4)
    assert am.directed_heights(points, tri, np.zeros((len(tri), 3, 2)), 0.02, 0.2, 0, 3.0, 0.0) is None
    none = np.empty((0, 3)), np.empty((0, 3, 2))
    assert am.directed_heights(points, *none, 0.02, 0.2, 0, 3.0, 0.0) is None
