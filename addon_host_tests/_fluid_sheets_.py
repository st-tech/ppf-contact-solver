# File: _fluid_sheets_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
"""Triangles that move, and points that must not pass them (``core.fluid_sheets``)."""

import numpy as np
import pytest

from conftest import load_addon_module

sh = load_addon_module("core.fluid_sheets")


def ball(n=12):
    """A closed ball of radius 1 with outward triangles."""
    u, v = np.meshgrid(np.arange(n) * 2 * np.pi / n, np.arange(1, n) * np.pi / n)
    ring = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3)
    points = np.concatenate([ring, [[0, 0, 1], [0, 0, -1]]])
    tri = []
    for i in range(n):
        j = (i + 1) % n
        tri.append([len(ring), i, j])
        tri.append([len(ring) + 1, (n - 2) * n + j, (n - 2) * n + i])
        for k in range(n - 2):
            a, b, c, d = k * n + i, k * n + j, (k + 1) * n + i, (k + 1) * n + j
            tri += [[a, c, d], [a, d, b]]
    return points, np.array(tri)


def test_the_pairs_are_those_of_brute_force():
    rng = np.random.default_rng(1)
    size = 10.0 ** rng.uniform(-3, 0, (300, 1, 1))
    before = rng.uniform(-1, 1, (300, 1, 3)) + size * rng.normal(size=(300, 3, 3))
    after = before + size * rng.normal(size=(300, 1, 3))
    s = sh.Sheets(before, after, 0.01)
    low = rng.uniform(-2, 2, (200, 3))
    high = low + rng.uniform(0, 0.4, (200, 3))
    p, t = s.pairs(low, high)
    want = ((s.low[None] <= high[:, None]) & (s.high[None] >= low[:, None])).all(-1)
    got = np.zeros_like(want)
    got[p, t] = True
    assert len(p) == want.sum() and np.array_equal(got, want)


def test_the_nearest_triangle_is_that_of_brute_force():
    rng = np.random.default_rng(2)
    before = rng.uniform(-1, 1, (60, 1, 3)) + 0.3 * rng.normal(size=(60, 3, 3))
    s = sh.Sheets(before, before + 0.1 * rng.normal(size=(60, 3, 3)), 0.01)
    points, time = rng.uniform(-1, 1, (80, 3)), rng.uniform(0, 1, 80)
    p, t = map(np.ravel, np.meshgrid(np.arange(80), np.arange(60), indexing="ij"))
    row, tri, w, d = s.nearest(points, time, p, t)
    # Many points of every triangle.
    bary = rng.dirichlet([0.5] * 3, 4000)
    at = s.before[None] + time[:, None, None, None] * s.step[None]
    cloud = np.einsum("bk,ptkc->ptbc", bary, at)
    near = np.linalg.norm(cloud - points[:, None, None], axis=-1).min(axis=(1, 2))
    assert row.tolist() == list(range(80))
    assert (d <= near + 1e-12).all() and (near - d < 0.03).all()
    assert (w >= -1e-12).all() and np.allclose(w.sum(axis=1), 1)


def test_a_crossing_is_found_where_it_is():
    flat = np.array([[[-1, -1, 0], [1, -1, 0], [0, 1, 0]]], dtype=float)
    s = sh.Sheets(flat, flat + [0, 0, 1], 0.1)      # rises by 1
    start = np.array([[0, 0, 0.5], [0, 0, 0.5], [0, 0, 2.0], [3, 0, 0.5]])
    end = np.array([[0, 0, 0.5], [0, 0, 1.75], [0, 0, 1.5], [3, 0, 0.5]])
    share, t = s.first_crossing(start, end, np.zeros(4), np.ones(4))
    # A point at rest is met half way; one that flees faster is not.
    assert t.tolist() == [0, -1, -1, -1] and share[0] == pytest.approx(0.5, abs=1e-12)
    share, t = s.first_crossing(start[:1], start[:1], np.array([0.6]), np.array([1.0]))
    assert t[0] == -1, "it had passed before"


def test_nothing_leaves_a_ball_that_turns_and_moves_through_an_edge():
    """Every way out of a closed moving mesh is met, those aimed at the edges
    and corners its triangles share too."""
    points, tri = ball()
    c, si = np.cos(0.7), np.sin(0.7)
    after = points @ np.array([[c, -si, 0], [si, c, 0], [0, 0, 1]]) * 1.2 + [0.3, 0.1, -0.2]
    s = sh.Sheets(points[tri], after[tri], 0.05)
    mid = 0.5 * (after[tri] + np.roll(after[tri], 1, axis=1)).reshape(-1, 3)
    aim = np.concatenate([after, mid, after[tri].mean(axis=1)])
    middle = np.array([0.3, 0.1, -0.2])
    end = middle + 1.7 * (aim - middle)
    rng = np.random.default_rng(3)
    for start in (np.zeros_like(end), rng.uniform(-0.4, 0.4, end.shape)):
        share, t = s.first_crossing(start, end, np.zeros(len(end)), np.ones(len(end)))
        assert (t >= 0).all() and (share < 1).all()


def test_the_cubic_finds_every_sign_change():
    rng = np.random.default_rng(4)
    roots = rng.uniform(-0.5, 1.5, (3000, 3))
    a, b, c = roots.T
    k = rng.choice([-1, 1], 3000) * 10.0 ** rng.uniform(-9, 9, 3000)
    rows, got = sh._cubic_roots(np.stack([-a * b * c, a * b + b * c + c * a, -(a + b + c), np.ones(3000)], 1) * k[:, None])
    apart = np.diff(np.sort(roots, axis=1), axis=1).min(axis=1) > 1e-3
    apart &= (np.abs(roots) > 1e-6).all(axis=1) & (np.abs(roots - 1) > 1e-6).all(axis=1)
    count = np.bincount(rows, minlength=3000)
    assert (count == ((roots > 0) & (roots < 1)).sum(axis=1))[apart].all()
    near = np.abs(roots[rows] - got[:, None]).min(axis=1)
    assert near[apart[rows]].max() < 1e-9
    # Straight lines and squares, which a sheet at rest gives.
    rows, got = sh._cubic_roots(np.array([[-0.5, 1, 0, 0], [0.25, 0, -1, 0], [1, 0, 0, 0], [0, 0, 0, 0.0]]))
    assert sorted(rows) == [0, 1] and got == pytest.approx([0.5, 0.5])


def test_what_is_closed_and_what_is_inside():
    points, tri = ball()
    sheet = np.array([[5, 0, 0], [6, 0, 0], [5, 1, 0.0]])
    both = np.concatenate([points, points[:, ::-1] + [0, 0, 9], sheet])     # mirrored: inward
    all_tri = np.concatenate([tri, tri + len(points), [[2 * len(points) + k for k in range(3)]]])
    way = sh.outward(both, all_tri)
    assert way.tolist() == [1] * len(tri) + [-1] * len(tri) + [0]
    rng = np.random.default_rng(5)
    x = rng.uniform(-1.2, 1.2, (2000, 3))
    r = np.linalg.norm(x, axis=1)
    got = sh.inside(x, points[tri], np.ones(len(tri)))
    assert got[r < 0.93].all() and not got[r > 1].any()
    # In two solids at once is inside too, and a mirrored one works the same.
    two = np.concatenate([points, 0.8 * points])
    pair = np.concatenate([tri, tri[:, ::-1] + len(points)])
    assert sh.inside(np.zeros((1, 3)), two[pair], sh.outward(two, pair)).all()
    assert sh.outward(np.zeros((0, 3)), np.zeros((0, 3), int)).shape == (0,)
