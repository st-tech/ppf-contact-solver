# File: _sewn_pleats_stay_behind_the_band_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/seam_clear.py: a pleated edge is several layers of cloth sewn to the same
# stretch of a band. The triangles that meet in that seam are held to the same as
# all others: where none cross in the solver's frame, none do in the closed one.

import numpy as np
import pytest

from conftest import load_addon_module

S = load_addon_module("core.seam_close")
C = load_addon_module("core.seam_clear")

REACH = 0.002
CELL = 0.01


def _grid(points, columns, rows):
    at = np.arange(rows * columns).reshape(rows, columns)
    a, b, c, d = (p.ravel() for p in (at[:-1, :-1], at[:-1, 1:], at[1:, 1:], at[1:, :-1]))
    return points, np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])


def _pleated(seed):
    """A band, and cloth in one box pleat behind its lower edge, as solved: the
    edge of the cloth reaches a little up behind the band, which leans over it."""
    rng = np.random.default_rng(seed)
    wide, up = np.meshgrid(np.arange(11) * CELL, np.arange(4) * CELL)
    lean = rng.uniform(-0.25, 0.25)
    band, band_tri = _grid(np.stack([wide, up, lean * up + 3e-4 * rng.standard_normal(wide.shape)], -1).reshape(-1, 3), 11, 4)
    # Along the cloth: to the right, back behind it, and on to the right.
    along = np.concatenate([np.linspace(0.0, 0.06, 8), np.linspace(0.058, 0.032, 5), np.linspace(0.034, 0.1, 9)])
    behind = np.concatenate([np.full(8, 1.0), np.full(5, 2.0), np.full(9, 3.0)]) * -1.1 * REACH
    n = len(along)
    down = np.arange(4) * CELL
    tilt = rng.uniform(-0.2, 0.2)
    cloth = np.array([(along[i], 0.0006 - y, behind[i] + tilt * y) for y in down for i in range(n)])
    cloth, cloth_tri = _grid(cloth + 1e-4 * rng.standard_normal(cloth.shape), n, 4)
    points, tri = np.concatenate([band, cloth]), np.concatenate([band_tri, cloth_tri + len(band)])
    sources = np.arange(n) + len(band)
    left = np.minimum((along / CELL).astype(int), 9)
    share = along / CELL - left
    corners, weights = np.stack([left, left + 1, left], 1), np.stack([1.0 - share, share, 0.0 * share], 1)
    reach = REACH * 1.2 * np.concatenate([np.full(8, 1.0), np.full(5, 2.0), np.full(9, 3.0)])
    edges = np.unique(np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0)
    return points, (sources, corners, weights, reach, edges, np.zeros(len(points), dtype=bool), tri)


def _deepest(points, tri):
    corner = points[tri]
    pairs = C._box_pairs(corner.min(axis=1), corner.max(axis=1), np.ones(len(tri), dtype=bool))
    pairs = pairs[~(tri[pairs[:, 0]][:, :, None] == tri[pairs[:, 1]][:, None, :]).any(axis=(1, 2))]
    return float(C._depth(corner[pairs[:, 0]], corner[pairs[:, 1]]).max(initial=0.0))


@pytest.mark.parametrize("seed", range(6))
def test_no_layer_of_a_pleat_goes_through_the_band(seed):
    points, sewn = _pleated(seed)
    assert _deepest(points, sewn[-1]) == 0.0
    closed = S.close_seams(points, *sewn)
    assert _deepest(closed, sewn[-1]) < 1.5e-6
    # It is closed for the most part all the same.
    sources, corners, weights = sewn[:3]
    gap = lambda p: np.linalg.norm(p[sources] - (weights[:, :, None] * p[corners]).sum(axis=1), axis=1)
    assert np.median(gap(closed)) < 0.25 * np.median(gap(points))
