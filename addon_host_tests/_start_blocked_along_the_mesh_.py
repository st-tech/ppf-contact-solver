# File: _start_blocked_along_the_mesh_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/start_blocked.py: which triangles are far along the mesh from the ends
# of a stitch. The answer is that of a shortest path search from each stitch,
# and the work in Python does not grow with the vertices reached.

import heapq
import sys

import numpy as np

from conftest import load_addon_module

B = load_addon_module("core.start_blocked")


def _searched(points, welded, stitch, triangle, vertex, weight, label, radius):
    """The shortest paths from one stitch after the other, vertex by vertex."""
    near = {}
    for t in welded.tolist():
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            long = float(np.linalg.norm(points[a] - points[b]))
            near.setdefault(a, {})[b] = long
            near.setdefault(b, {})[a] = long
    keep = []
    for s, t in zip(stitch.tolist(), triangle.tolist()):
        reached = {int(v): 0.0 for v in label[vertex[s]][np.abs(weight[s]) > 1e-6]}
        queue = [(0.0, v) for v in reached]
        while queue:
            gone, v = heapq.heappop(queue)
            if gone > reached[v]:
                continue
            for w, long in near.get(v, {}).items():
                if gone + long <= radius[s] and gone + long < reached.get(w, np.inf):
                    reached[w] = gone + long
                    heapq.heappush(queue, (gone + long, w))
        keep.append(not any(int(v) in reached for v in welded[t]))
    return np.array(keep)


def _stitched_grid(n, stitches, seed=0):
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    points = np.stack([x.ravel(), y.ravel(), 0.05 * rng.random(n * n)], axis=1)
    a = (np.arange(n * n).reshape(n, n)[:-1, :-1]).ravel()
    tri = np.concatenate([np.stack([a, a + 1, a + n + 1], 1), np.stack([a, a + n + 1, a + n], 1)])
    label = np.arange(n * n)
    label[n * n - 1] = 0                # two corners welded
    vertex = rng.integers(0, n * n, (stitches, 6))
    weight = np.tile([1.0, 0.0, 0.0, 0.5, 0.5, 0.0], (stitches, 1))
    stitch = rng.integers(0, stitches, 40 * stitches)
    triangle = rng.integers(0, len(tri), len(stitch))
    return points, label[tri], stitch, triangle, vertex, weight, label, rng.uniform(0.0, 0.4, stitches)


def test_the_answer_is_that_of_a_search_from_each_stitch(monkeypatch):
    for cells in (B._CELLS, 700):       # all stitches at once, and one at a time
        monkeypatch.setattr(B, "_CELLS", cells)
        for seed in range(4):
            case = _stitched_grid(14, 9, seed)
            got, want = B._far_along_the_mesh(*case), _searched(*case)
            assert np.array_equal(got, want)
            assert want.any() and not want.all()


def test_no_pair_and_no_way():
    points, welded, _s, _t, vertex, weight, label, radius = _stitched_grid(6, 2)
    none = np.zeros(0, dtype=np.int64)
    assert B._far_along_the_mesh(points, welded, none, none, vertex, weight, label, radius).shape == (0,)
    own = np.array([vertex[0, 0]])
    at = np.flatnonzero((welded == label[own[0]]).any(axis=1))[:1]
    assert not B._far_along_the_mesh(points, welded, np.array([0]), at, vertex, weight, label, 0 * radius)[0]


def _calls(case):
    count = [0]

    def seen(_frame, event, _arg):
        count[0] += event in ("call", "c_call")

    sys.setprofile(seen)
    try:
        B._far_along_the_mesh(*case)
    finally:
        sys.setprofile(None)
    return count[0]


def test_the_calls_do_not_grow_with_the_vertices_reached():
    # Vertex by vertex it was 2 s of Python for 60 stitches on 7200 vertices,
    # in one call or holding the interface back from a thread.
    small, large = _stitched_grid(12, 6), _stitched_grid(36, 6)
    assert _calls(large) < 5 * _calls(small)
    assert _calls(large) < 5000
