# File: _tailor_seam_pick_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/seam_pick.py, the pure pick logic of Tailor mode.

import numpy as np
import pytest

from conftest import load_addon_module

P = load_addon_module("core.seam_pick")


def _grid(n):
    """n x n quads, (n+1)^2 vertices; returns positions, edges, kinds."""
    idx = lambda i, j: j * (n + 1) + i
    pos = np.array([[i, j, 0.0] for j in range(n + 1) for i in range(n + 1)])
    edges, fc = [], []
    for j in range(n + 1):
        for i in range(n + 1):
            if i < n:
                edges.append((idx(i, j), idx(i + 1, j)))
                fc.append(1 if j in (0, n) else 2)
            if j < n:
                edges.append((idx(i, j), idx(i, j + 1)))
                fc.append(1 if i in (0, n) else 2)
    edges = np.array(edges)
    z = np.zeros(len(edges), dtype=bool)
    return pos, edges, P.edge_kinds(fc, z, z), idx


def _find(edges, a, b):
    for k, (i, j) in enumerate(edges):
        if {int(i), int(j)} == {a, b}:
            return k
    raise KeyError


# ---- on the screen ---------------------------------------------------

def test_screen_distances():
    dist, s = P.screen_distances([(0, 0), (10, 0), (5, 5)], [(10, 0), (10, 10), (5, 5)], (4, 3))
    assert np.allclose(dist, (3.0, 6.0, np.sqrt(5.0))) and np.allclose(s[:2], (0.4, 0.3))


def test_depth_correct_finds_the_point_seen():
    a, b, wa, wb = np.array([0.0, 1.0]), np.array([6.0, 1.0]), 1.0, 3.0
    for u in (0.0, 0.25, 0.7, 1.0):
        w = wa + u * (wb - wa)
        seen = (a + u * (b - a)) / w
        s = (seen[0] - a[0] / wa) / (b[0] / wb - a[0] / wa)
        assert P.depth_correct(s, wa, wb) == pytest.approx(u)


# ---- nearest edge -----------------------------------------------------

def test_nearest_edge_on_a_quad():
    fv = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)]
    fe = [(0, 1), (1, 2), (2, 3), (3, 0)]
    assert P.nearest_edge_on_face((0.5, 0.1, 0.3), fv, fe) == 0
    assert P.nearest_edge_on_face((0.9, 0.5, 0.0), fv, fe) == 1
    assert P.nearest_edge_on_face((0.5, 0.95, 0.0), fv, fe) == 2
    assert P.nearest_edge_on_face((0.05, 0.4, 0.0), fv, fe) == 3


def test_closest_point_clamps_to_the_segment():
    q, t = P.closest_point_on_segment((5, 1, 0), (0, 0, 0), (1, 0, 0))
    assert np.allclose(q, (1, 0, 0)) and t == 1.0
    q, t = P.closest_point_on_segment((0.25, 3, 0), (0, 0, 0), (1, 0, 0))
    assert np.allclose(q, (0.25, 0, 0)) and t == pytest.approx(0.25)
    q, t = P.closest_point_on_segment((1, 1, 1), (2, 2, 2), (2, 2, 2))
    assert np.allclose(q, (2, 2, 2)) and t == 0.0


def test_edge_kinds():
    k = P.edge_kinds([1, 2, 2, 2, 0], [0, 0, 1, 0, 0], [0, 0, 0, 1, 0])
    assert list(k) == [1, 0, 2, 2, 1]
    # boundary wins over a mark
    assert list(P.edge_kinds([1], [1], [1])) == [1]


# ---- grow_run ---------------------------------------------------------

def test_grid_boundary_run_stops_at_corners():
    pos, edges, kinds, idx = _grid(4)
    k = _find(edges, idx(1, 0), idx(2, 0))
    verts, closed = P.grow_run(k, edges, kinds, pos)
    assert not closed
    assert verts[0] in (idx(0, 0), idx(4, 0)) and verts[-1] in (idx(0, 0), idx(4, 0))
    assert sorted(verts) == [idx(i, 0) for i in range(5)]


def test_grid_boundary_loop_with_loose_threshold_is_closed():
    pos, edges, kinds, idx = _grid(3)
    k = _find(edges, idx(1, 0), idx(2, 0))
    verts, closed = P.grow_run(k, edges, kinds, pos, corner_deg=100.0)
    assert closed and len(verts) == 12 and len(set(verts)) == 12


def test_disc_boundary_loop_is_closed():
    n = 24
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.vstack([[0, 0, 0], np.stack([np.cos(th), np.sin(th), 0 * th], 1)])
    edges = [(1 + i, 1 + (i + 1) % n) for i in range(n)] + [(0, 1 + i) for i in range(n)]
    fc = [1] * n + [2] * n
    z = np.zeros(2 * n, dtype=bool)
    kinds = P.edge_kinds(fc, z, z)
    verts, closed = P.grow_run(5, np.array(edges), kinds, pos)
    assert closed
    assert sorted(verts) == list(range(1, n + 1))
    # consecutive vertices are neighbours on the rim
    for a, b in zip(verts, verts[1:] + verts[:1]):
        assert (b - a) % n in (1, n - 1)


def test_kinds_do_not_mix():
    # a boundary line with a marked edge continuing straight on
    pos = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
    edges = np.array([(0, 1), (1, 2), (2, 3)])
    kinds = np.array([1, 1, 2])
    assert P.grow_run(0, edges, kinds, pos) == ([0, 1, 2], False)
    assert P.grow_run(2, edges, kinds, pos) == ([2, 3], False)


def test_marked_run_grows_through_degree_two_only():
    pos = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0], [2, 1, 0]], float)
    edges = np.array([(0, 1), (1, 2), (2, 3), (2, 4)])
    kinds = np.full(4, P.MARKED)
    # vertex 2 has three marked edges: fork, run stops
    assert P.grow_run(0, edges, kinds, pos) == ([0, 1, 2], False)
    assert P.grow_run(2, edges, kinds, pos) == ([2, 3], False)


def _bent(deg):
    r = np.radians(deg)
    pos = np.array([[0, 0, 0], [1, 0, 0], [1 + np.cos(r), np.sin(r), 0]], float)
    return pos, np.array([(0, 1), (1, 2)]), np.array([1, 1])


def test_corner_threshold_both_sides():
    pos, edges, kinds = _bent(39.0)
    assert P.grow_run(0, edges, kinds, pos)[0] == [0, 1, 2]
    pos, edges, kinds = _bent(41.0)
    assert P.grow_run(0, edges, kinds, pos)[0] == [0, 1]
    pos, edges, kinds = _bent(41.0)
    assert P.grow_run(0, edges, kinds, pos, corner_deg=45.0)[0] == [0, 1, 2]


def test_interior_run_follows_grid_line_straight():
    pos, edges, kinds, idx = _grid(4)
    k = _find(edges, idx(1, 2), idx(2, 2))
    assert kinds[k] == P.INTERIOR
    verts, closed = P.grow_run(k, edges, kinds, pos)
    assert not closed
    # runs along the whole row 2, across crossing vertices, to the rim
    assert sorted(verts) == [idx(i, 2) for i in range(5)]


def test_interior_run_through_a_mark_is_not_crossed():
    pos, edges, kinds, idx = _grid(4)
    z = np.zeros(len(edges), dtype=bool)
    sharp = z.copy()
    sharp[_find(edges, idx(2, 2), idx(3, 2))] = True
    kinds = P.edge_kinds([2] * len(edges), z, sharp)
    k = _find(edges, idx(1, 2), idx(2, 2))
    verts, _ = P.grow_run(k, edges, kinds, pos)
    assert idx(3, 2) not in verts


# ---- extend_run -------------------------------------------------------

def test_extend_at_both_ends_and_rejects():
    edges = np.array([(0, 1), (1, 2), (2, 3), (3, 4), (2, 9), (7, 8)])
    run = ([1, 2, 3], False)
    assert P.extend_run(*run, 3, edges) == ([1, 2, 3, 4], False)
    assert P.extend_run(*run, 0, edges) == ([0, 1, 2, 3], False)
    assert P.extend_run(*run, (3, 4), edges) == ([1, 2, 3, 4], False)
    assert P.extend_run(*run, 4, edges) is None      # branches off the middle
    assert P.extend_run(*run, 5, edges) is None      # touches nothing
    assert P.extend_run(*run, 1, edges) is None      # already inside
    assert P.extend_run([1, 2, 3], True, 3, edges) is None


def test_extend_joining_both_ends_closes():
    edges = np.array([(3, 0)])
    assert P.extend_run([0, 1, 2, 3], False, 0, edges) == ([0, 1, 2, 3], True)


# ---- preview ----------------------------------------------------------

def _on_polyline(p, poly, tol=1e-9):
    return min(np.linalg.norm(p - P.closest_point_on_segment(p, a, b)[0])
               for a, b in zip(poly, poly[1:])) < tol


def test_preview_endpoints_lie_on_b_and_start_on_a():
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], float)
    b = np.array([[0, 1, 0], [1.5, 1, 0], [2, 1.5, 0]], float)
    out = P.ordered_ties_preview(a, b, (), 1)
    seg = out["segments"]
    assert seg.shape == (4, 2, 3)
    assert np.allclose(seg[:, 0], a)
    assert all(_on_polyline(p, b) for p in seg[:, 1])
    assert np.allclose(seg[0, 1], b[0]) and np.allclose(seg[-1, 1], b[-1])
    assert out["length_a"] == pytest.approx(3.0)
    assert out["ease_percent"] > 0
    assert not out["reverse"]


def test_preview_auto_reverses_a_crossed_b():
    a = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], float)
    b = np.array([[2, 1, 0], [1, 1, 0], [0, 1, 0]], float)
    out = P.ordered_ties_preview(a, b, (), 1)
    assert out["reverse"]
    assert np.allclose(out["segments"][:, 1], b[::-1])
    forced = P.ordered_ties_preview(a, b, (), 1, reverse=False)
    assert not forced["reverse"]
    assert np.allclose(forced["segments"][0, 1], b[0])


def test_preview_stride_and_notch():
    a = np.array([[i, 0, 0] for i in range(5)], float)
    b = np.array([[i, 1, 0] for i in range(5)], float)
    out = P.ordered_ties_preview(a, b, (), 2)
    assert list(out["source"]) == [0, 2, 4]
    out = P.ordered_ties_preview(a, b, [(1, 3)], 1)
    assert np.allclose(out["segments"][1, 1], b[3])
    # reversed B: notch positions refer to B as passed in
    out = P.ordered_ties_preview(a, b[::-1], [(1, 1)], 1)
    assert out["reverse"] and np.allclose(out["segments"][1, 1], b[3])


def test_a_pleated_preview_away_from_the_band_shows_the_ties_it_sews():
    # Forward to 6 cm, back to 3 and forward to 11, laid 40 cm below a band of 11 cm
    # that is given the other way round.
    x = np.array([0.0, 0.03, 0.06, 0.045, 0.03, 0.055, 0.08, 0.11])
    edge = np.stack([x, np.full(8, -0.4), np.zeros(8)], axis=1)
    run = np.stack([np.linspace(0.11, 0.0, 12), np.zeros(12), np.zeros(12)], axis=1)
    at, reverse = P.pleated_places(edge, run)
    assert reverse and np.allclose(at, x / 0.11, atol=1e-6)
    shown = P.ordered_ties_preview(edge, run, pleated=True)
    assert shown["reverse"] and np.allclose(shown["segments"][:, 1, 0], x, atol=1e-6)
    with pytest.raises(ValueError, match="11.0 cm long and the run on the band 5.0 cm. Pick the run"):
        P.pleated_places(edge, run[:6])
