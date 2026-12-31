# File: _flatten_to_pattern_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/flatten.py, the pure maths of laying a curved piece flat.

import numpy as np
import pytest

from conftest import load_addon_module

F = load_addon_module("core.flatten")


def _grid(n, m, place):
    """An n x m face grid of triangles, vertex (i, j) at place(i / n, j / m)."""
    points = np.array([place(i / n, j / m) for j in range(m + 1) for i in range(n + 1)])
    tri = []
    for j in range(m):
        for i in range(n):
            a = j * (n + 1) + i
            b, c, d = a + 1, a + n + 2, a + n + 1
            tri += [(a, b, c), (a, c, d)]
    return points, np.array(tri)


def _edge_lengths_both(points, flat, tri):
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    return (np.linalg.norm(points[e[:, 0]] - points[e[:, 1]], axis=1),
            np.linalg.norm(flat[e[:, 0]] - flat[e[:, 1]], axis=1))


def test_a_flat_piece_keeps_every_length_and_stands_upright():
    points, tri = _grid(6, 4, lambda u, v: (0.6 * u, 0.0, 0.4 * v))
    flat, worst = F.flatten(points, tri)
    assert worst < 0.01
    assert np.allclose(flat, points[:, [0, 2]], atol=1e-4)


def test_a_half_cylinder_unrolls():
    r = 0.2
    points, tri = _grid(16, 8, lambda u, v: (r * np.cos(np.pi * (1 - u)), -r * np.sin(np.pi * u), 0.3 * v))
    flat, worst = F.flatten(points, tri)
    assert worst < 0.05
    was, now = _edge_lengths_both(points, flat, tri)
    assert np.allclose(now, was, rtol=1e-3)
    assert np.allclose(np.ptp(flat, axis=0), [16 * 2 * r * np.sin(np.pi / 32), 0.3], atol=1e-4)


def _eighth_of_a_sphere(n):
    def place(u, v):
        lon, lat = 0.5 * np.pi * u, 0.45 * np.pi * v
        return (0.3 * np.cos(lat) * np.cos(lon), 0.3 * np.cos(lat) * np.sin(lon), 0.3 * np.sin(lat))
    return _grid(n, n, place)


def test_a_curved_piece_shares_out_its_stretch():
    points, tri = _eighth_of_a_sphere(20)
    flat, worst = F.flatten(points, tri)
    assert 1.0 < worst < 25.0
    was, now = _edge_lengths_both(points, flat, tri)
    assert abs(now.sum() / was.sum() - 1.0) < 0.02
    u, v = flat[tri[:, 1]] - flat[tri[:, 0]], flat[tri[:, 2]] - flat[tri[:, 0]]
    assert (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0] > 0).all()


@pytest.mark.parametrize("why, points, tri", [
    ("empty", np.zeros((0, 3)), np.zeros((0, 3), int)),
    ("parts", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 0], [4, 0, 0], [3, 1, 0]]),
     np.array([[0, 1, 2], [3, 4, 5]])),
    ("orientation", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]]),
     np.array([[0, 1, 2], [1, 2, 3]])),
    ("not_a_disk", np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]),
     np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])),
])
def test_what_cannot_be_laid_flat_is_refused(why, points, tri):
    with pytest.raises(F.FlattenError) as found:
        F.flatten(points, tri)
    assert found.value.why == why


@pytest.mark.parametrize("span, n", [(3.0, 80), (4.0, 120)])
def test_a_long_curved_band_lies_as_it_was_drawn(span, n):
    def place(u, v):
        r, at = 0.34 - 0.04 * v, span * u
        return (r * np.cos(at), 0.0, r * np.sin(at))
    points, tri = _grid(n, 3, place)
    flat, worst = F.flatten(points, tri)
    assert worst < 0.05
    was, now = _edge_lengths_both(points, flat, tri)
    assert np.allclose(now, was, rtol=1e-3)


def test_a_sliver_the_pattern_cannot_read_is_refused():
    points = np.array([[0, 0, 0], [1, 0, 0], [1, 0, 0.006], [0, 0, 0.006]], dtype=float)
    with pytest.raises(F.FlattenError) as found:
        F.flatten(points, np.array([[0, 1, 2], [0, 2, 3]]))
    assert found.value.why == "degenerate"


def _bumps(n):
    return _grid(n, n, lambda u, v: (0.6 * u, 0.6 * v, 0.1 * np.sin(2.4 * u) * np.cos(1.8 * v)))


def test_the_factored_matrix_solves_the_system():
    points, tri = _bumps(12)
    count = len(points)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    rng = np.random.default_rng(1)
    rows, cols, values = F._laplacian(edges, rng.uniform(0.1, 2.0, len(edges)))
    held = np.array([5, 40])
    # Skew, imaginary and small, as the area of the outline is.
    twist = 1e-3j * np.ones(len(edges))
    for more in ((), (edges[:, 0], edges[:, 1], twist, -twist)):
        r, c, v = rows, cols, values
        if more:
            r, c = np.concatenate([rows, more[0], more[1]]), np.concatenate([cols, more[1], more[0]])
            v = np.concatenate([values, more[2], more[3]])
        full = np.zeros((count, count), dtype=v.dtype)
        np.add.at(full, (r, c), v)
        rhs = rng.normal(size=(count, 2)).astype(v.dtype)
        given = rng.normal(size=(count, 2)).astype(v.dtype)
        got = F.drain(F._Direct.steps(F._levels(tri, count, 0), r, c, v, held)).solve(rhs, given)
        assert np.allclose(got[held], given[held])
        free = np.setdiff1d(np.arange(count), held)
        assert np.allclose((full @ got)[free], rhs[free], atol=1e-9)


def test_what_is_kept_between_two_blocks_grows_with_the_piece():
    # Dense, it was the length of one block times the other: 8 times as much
    # for 4 times the vertices, and 56 s on 40000 of them.
    for n in (20, 40):
        points, tri = _bumps(n)
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        system = F.drain(F._Direct.steps(F._levels(tri, len(points), 0), *F._laplacian(edges, np.ones(len(edges))),
                                         np.array([0])))
        assert sum(len(part) for side in system.side for part in side) < 40 * len(points)


def test_it_hands_back_between_the_blocks_and_the_rounds():
    points, tri = _bumps(20)
    steps = sum(1 for _ in F.flatten_steps(points, tri))
    assert steps > 2 * len(F._levels(tri, len(points), 0))
