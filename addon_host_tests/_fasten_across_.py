# File: _fasten_across_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/fasten_across.py: which points of a trimming lie on the cloth.

import tracemalloc

import numpy as np

from conftest import load_addon_module

A = load_addon_module("core.fasten_across")


def _grid(n):
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    co = np.stack([x.ravel(), y.ravel()], axis=1)
    a = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    return co[np.concatenate([np.stack([a, a + 1, a + n + 1], 1), np.stack([a, a + n + 1, a + n], 1)])]


def _asked_of_all(points, tri, slack=1e-4):
    """The same question put to every triangle."""
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    off = points[:, None] - a[None]
    u = (off[..., 0] * e2[:, 1] - off[..., 1] * e2[:, 0]) / area
    v = (e1[:, 0] * off[..., 1] - e1[:, 1] * off[..., 0]) / area
    return ((u >= -slack) & (v >= -slack) & (u + v <= 1 + slack)).any(axis=1)


def test_points_on_the_cloth_are_found_as_by_asking_every_triangle():
    rng, tri = np.random.default_rng(0), _grid(12)
    corners = tri.reshape(-1, 2)
    near = corners[rng.integers(0, len(corners), 900)] + rng.normal(size=(900, 2)) * 1e-5
    for points in (rng.uniform(-0.3, 1.3, (900, 2)), near, near[:1], np.full((300, 2), 0.5),
                   np.stack([np.linspace(-0.1, 1.1, 700), np.full(700, 0.3)], axis=1)):
        assert np.array_equal(A.inside(points, tri), _asked_of_all(points, tri))


def test_a_point_is_asked_only_of_the_triangles_near_it():
    # The largest table is points by triangles. A long row of stitches over a
    # fine cloth asked of the whole cloth would make one of 256 by all of them.
    tri = _grid(120)
    points = np.random.default_rng(0).uniform(0, 1, (4000, 2))
    tracemalloc.start()
    try:
        assert A.inside(points, tri).all()
        _now, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 0.25 * 256 * len(tri) * 8
