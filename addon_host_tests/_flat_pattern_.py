# File: _flat_pattern_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/pattern.py: reading a flat pattern out of UV coordinates, what is refused
# as one, and how far a placed piece starts from it. And the seam maths measured
# on the pattern (core/seam_pick.py, core/seam_suggest.py).

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import load_addon_module

P = load_addon_module("core.pattern")
K = load_addon_module("core.seam_pick")
G = load_addon_module("core.seam_suggest")

QUAD = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
TRI = np.array([[0, 1, 2], [0, 2, 3]])


def _parts(uv, tri=TRI):
    return P.signed_areas(uv, tri), P.pattern_islands(tri, len(uv))


def test_a_vertex_at_one_place_is_read_and_a_split_one_is_named():
    corners = TRI.ravel()
    uv, split = P.split_vertices(corners, QUAD[corners], 5)
    assert np.allclose(uv[:4], QUAD) and np.isnan(uv[4]).all() and not len(split)
    cut = QUAD[corners].copy()
    cut[3] += 0.5          # vertex 0 in the second triangle
    _, split = P.split_vertices(corners, cut, 5)
    assert split.tolist() == [0]


def test_rounding_between_corners_is_no_cut():
    corners = TRI.ravel()
    noisy = QUAD[corners].astype(np.float32) + np.float32(1e-7) * np.arange(6)[:, None]
    assert not len(P.split_vertices(corners, noisy, 4)[1])


def test_flat_and_folded_triangles_are_found():
    assert not len(P.thin_triangles(QUAD, TRI))
    line = QUAD.copy()
    line[2] = (2.0, 0.0)
    assert P.thin_triangles(line, TRI).tolist() == [0]
    fold = QUAD.copy()
    fold[3] = (0.9, 0.1)       # the second triangle turned over the diagonal
    area, part = _parts(fold)
    assert len(P.folded_triangles(area, part)) == 1


def test_a_piece_lying_face_down_is_turned_over_as_a_whole():
    down = QUAD * (-1.0, 1.0)
    area, part = _parts(down)
    assert not len(P.folded_triangles(area, part))
    flat = P.flat_positions(down, TRI, area, part, 2.0)
    assert np.allclose(flat[:, :2], 2.0 * QUAD) and (P.signed_areas(flat[:, :2], TRI) > 0).all()


def test_parts_share_no_vertex():
    tri = np.array([[4, 5, 6], [0, 1, 2], [2, 3, 0], [6, 7, 4]])
    part = P.pattern_islands(tri, 8)
    assert part[0] == part[3] != part[1] == part[2]


def test_a_start_near_the_pattern_passes_and_reports_its_worst_edge():
    rest = np.c_[QUAD, np.zeros(4)]
    start = rest * (1.1, 1.0, 1.0)
    a, b, ratio = P.refuse_overstretched_start(SimpleNamespace(name="Sleeve"), start, rest, TRI)
    assert ratio == pytest.approx(1.1) and {a, b} in ({0, 1}, {2, 3})


@pytest.mark.parametrize("factor", (0.3, 3.0))
def test_a_start_at_the_wrong_scale_is_refused(factor):
    rest = np.c_[QUAD, np.zeros(4)]
    with pytest.raises(P.PatternError, match="'Sleeve' starts far"):
        P.refuse_overstretched_start(SimpleNamespace(name="Sleeve"), factor * rest, rest, TRI)


def test_a_shear_past_the_strain_limit_is_refused_though_no_edge_is_that_long():
    rest = np.c_[QUAD, np.zeros(4)]
    start = rest.copy()
    start[2:, 0] += 0.2
    stretch = P.principal_stretch(start, rest, TRI)
    assert stretch.max() == pytest.approx(1.105, abs=1e-3)
    piece = SimpleNamespace(name="Sleeve")
    P.refuse_overstretched_start(piece, start, rest, TRI, 0.12)
    with pytest.raises(P.PatternError, match="Strain Limit"):
        P.refuse_overstretched_start(piece, start, rest, TRI, 0.08)


def test_seam_lengths_and_ties_come_from_the_pattern():
    y = np.linspace(0.0, 1.0, 5)
    placed = np.c_[np.zeros(5), y, np.zeros(5)]
    # The same run cut 10% longer, with its slack in the first edge.
    cut = placed.copy()
    cut[1:, 1] += 0.1
    other = placed + (0.3, 0.0, 0.0)
    ties = K.ordered_ties_preview(placed, other, cut_a=cut)
    assert ties["length_a"] == pytest.approx(1.1) and ties["length_b"] == pytest.approx(1.0)
    assert ties["ease_percent"] == pytest.approx(10.0)
    assert np.allclose(ties["segments"][:, 0], placed)
    assert ties["segments"][1, 1, 1] == pytest.approx(0.35 / 1.1)
    assert G.score_pair(placed, other, cut_a=cut)[1] == pytest.approx(10.0)
    assert G.score_pair(placed, other)[1] == pytest.approx(0.0, abs=1e-9)


def test_a_small_thing_lies_on_the_triangle_under_it_not_on_the_nearest():
    # From a coarse mesh: the middle of the second is nearest, and it ends just beside.
    uv = np.array([[(0.3999, 1.1180), (0.4069, 1.1180), (0.3950, 1.0900)],
                   [(0.4081, 1.1012), (0.4069, 1.1180), (0.39995, 1.1180)]])
    assert P.touches(uv, np.array([0.3983, 1.1170]), np.array([0.0016, 0.0011])).tolist() == [True, False]
    # A box of its own does not make a triangle lie under: here it passes a corner of it.
    uv = np.array([[(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)]])
    half = np.array([0.1, 0.1])
    assert not P.touches(uv, np.array([0.7, 0.7]), half)[0] and P.touches(uv, np.array([0.58, 0.58]), half)[0]
    assert P.touches(uv, np.array([0.3, 0.3]), half)[0] and P.touches(uv, np.array([0.3, 0.3]), 9.0 * half)[0]


def test_what_touches_agrees_with_spots_laid_on_it():
    rng = np.random.default_rng(1)
    uv, half = rng.random((400, 3, 2)), np.array([0.12, 0.05])
    middle = np.array([0.5, 0.5])
    share = rng.dirichlet((0.5, 0.5, 0.5), 20000)
    laid = (np.abs(np.einsum("kj,njd->nkd", share, uv) - middle) <= half).all(axis=2).any(axis=1)
    told = P.touches(uv, middle, half)
    assert not (laid & ~told).any() and (told & ~laid).sum() <= 4 and 50 < told.sum() < 350


def test_the_triangles_a_rectangle_touches_are_those_no_line_keeps_apart():
    rng = np.random.default_rng(5)
    for k in range(40):
        uv = rng.random((60, 1, 2)) + rng.normal(size=(60, 3, 2)) * (0.02 if k % 2 else 0.4)
        middle, half = rng.random(2), rng.random(2) * (0.05 if k % 3 else 0.5)
        box = middle + half * np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])
        want = []
        for corners in uv:
            sides = np.roll(corners, -1, axis=0) - corners
            apart = False
            for way in [(1.0, 0.0), (0.0, 1.0), *np.stack([-sides[:, 1], sides[:, 0]], axis=1)]:
                a, b = corners @ way, box @ way
                apart |= a.max() < b.min() or b.max() < a.min()
            want.append(not apart)
        assert P.touches(uv, middle, half).tolist() == want
    assert P.touches(np.zeros((0, 3, 2)), middle, half).tolist() == []


def test_only_the_triangles_whose_box_is_met_are_looked_at_closely(monkeypatch):
    looked = []

    class Counting:
        def __getattr__(self, name):
            return getattr(np, name)

        def einsum(self, how, *arrays):
            looked.append(len(arrays[0]))
            return np.einsum(how, *arrays)

    monkeypatch.setattr(P, "np", Counting())
    x, y = np.meshgrid(np.arange(50) / 50, np.arange(50) / 50)
    at = np.stack([x.ravel(), y.ravel()], axis=1)[:, None]
    uv = at + np.array([[0.0, 0.0], [0.02, 0.0], [0.0, 0.02]])
    assert P.touches(uv, np.array([0.5, 0.5]), np.array([0.03, 0.03])).sum() > 4
    assert max(looked) < len(uv) / 50
