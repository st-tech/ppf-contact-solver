# File: fluid_sheets.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Triangles that move from one frame to the next, for points that must not
pass through them: which are near, which is met first, and what is in sight.

Between two frames every vertex moves on a straight line at a steady speed. A
time is a fraction 0..1 of the way from one frame to the other. All numpy, in
double precision, no Blender.
"""

from __future__ import annotations

import numpy as np

_BIAS = 1 << 19
# How far outside of a triangle a crossing still counts, as a share of its
# size: a path through an edge two triangles share must meet one of them.
_EDGE = 1e-7


def _dot(a, b):
    return np.einsum("...k,...k->...", a, b)


def _norm(a):
    return np.sqrt(_dot(a, a))


# Over a short axis these are many times faster than ``min(axis=1)``.
def corner_low(tri):
    return np.minimum(np.minimum(tri[:, 0], tri[:, 1]), tri[:, 2])


def corner_high(tri):
    return np.maximum(np.maximum(tri[:, 0], tri[:, 1]), tri[:, 2])


def _all3(m):
    return m[:, 0] & m[:, 1] & m[:, 2]


def _spread(start, count):
    """``(owner, index)`` of every entry of the ranges *start*, *count*."""
    owner = np.repeat(np.arange(len(count)), count)
    first = np.repeat(start - np.concatenate([[0], np.cumsum(count)[:-1]]), count)
    return owner, first + np.arange(len(owner))


class Sheets:
    """The triangles from *before* to *after*, ``(n, 3, 3)`` corners each."""

    def __init__(self, before, after, finest: float):
        self.before = np.asarray(before, dtype=np.float64).reshape(-1, 3, 3)
        after = np.asarray(after, dtype=np.float64).reshape(-1, 3, 3)
        self.step = after - self.before
        n = len(self.before)
        self.low = np.minimum(corner_low(self.before), corner_low(after))
        self.high = np.maximum(corner_high(self.before), corner_high(after))
        # By size, each on a grid no triangle's box is larger than a cell of:
        # a box is filed under its lower corner alone.
        size = np.maximum((self.high - self.low).max(axis=1), 2.0 * finest) if n else np.zeros(0)
        kind = np.ceil(np.log2(size)).astype(int)
        self._grids = []
        self._middle = None
        for k in np.unique(kind):
            rows = np.flatnonzero(kind == k)
            edge = 2.0 ** int(k)
            key = self._key(np.floor(self.low[rows] / edge).astype(np.int64))
            order = np.argsort(key, kind="stable")
            self._grids.append((edge, key[order], rows[order]))

    def __len__(self):
        return len(self.before)

    @staticmethod
    def _key(place):
        p = np.clip(place, 1 - _BIAS, _BIAS - 1) + _BIAS
        return (p[..., 0] << 40) | (p[..., 1] << 20) | p[..., 2]

    def pairs(self, low, high):
        """``(point, triangle)`` of every triangle whose box, over its whole
        way, meets the box *low*..*high* of a point."""
        points, triangles = [np.zeros(0, np.int64)], [np.zeros(0, np.int64)]
        if len(low):
            for edge, keys, rows in self._grids:
                first = np.floor(low / edge).astype(np.int64) - 1
                last = np.floor(high / edge).astype(np.int64)
                span = (last - first).max(axis=0) + 1
                steps = np.stack(np.meshgrid(*map(np.arange, span), indexing="ij"), -1).reshape(-1, 3)
                for d in steps:
                    place = first + d
                    use = np.flatnonzero(_all3(place <= last))
                    key = self._key(place[use])
                    a = np.searchsorted(keys, key, "left")
                    owner, index = _spread(a, np.searchsorted(keys, key, "right") - a)
                    points.append(use[owner])
                    triangles.append(rows[index])
        p, t = np.concatenate(points), np.concatenate(triangles)
        for axis in range(3):
            meet = np.flatnonzero((self.low[t, axis] <= high[p, axis]) & (self.high[t, axis] >= low[p, axis]))
            p, t = p[meet], t[meet]
        return p, t

    def corners(self, t, time):
        """Triangles *t* at *time* (one for each)."""
        return self.before[t] + self.step[t] * np.asarray(time, dtype=np.float64)[:, None, None]

    def _middles(self):
        """The middle of each triangle, how it moves, and the farthest a
        corner is from it on the way."""
        if self._middle is None:
            middle, move = self.before.mean(axis=1), self.step.mean(axis=1)
            a = self.before - middle[:, None]
            b = a + self.step - move[:, None]
            reach = np.maximum(_norm(a), _norm(b))
            self._middle = middle, move, np.maximum(np.maximum(reach[:, 0], reach[:, 1]), reach[:, 2])
        return self._middle

    def nearest(self, points, time, p, t):
        """Of the pairs *p*, *t*, the triangle nearest to each point:
        ``(row, triangle, weights, distance)`` for the points with any."""
        if not len(p):
            return p, t, np.zeros((0, 3)), np.zeros(0)
        middle, move, reach = self._middles()
        to = _norm(points[p] - middle[t] - move[t] * time[p][:, None])
        best = np.full(len(points), np.inf)
        np.minimum.at(best, p, to)
        m = np.flatnonzero(to - reach[t] <= best[p])
        p, t = p[m], t[m]
        tri = self.corners(t, time[p])
        w = closest(points[p], tri)
        d = _norm(points[p] - np.einsum("mk,mkc->mc", w, tri))
        order = np.lexsort((t, d, p))
        keep = order[np.concatenate([[True], np.diff(p[order]) > 0])]
        return p[keep], t[keep], w[keep], d[keep]

    def first_crossing(self, start, end, t0, t1, p=None, t=None):
        """The first triangle each point meets on its straight way from *start*
        at time *t0* to *end* at *t1*: ``(share of the way, triangle)``, the
        triangle -1 for a free way."""
        share, found = np.ones(len(start)), np.full(len(start), -1, dtype=np.int64)
        if p is None:
            p, t = self.pairs(np.minimum(start, end), np.maximum(start, end))
        if not len(p):
            return share, found
        from_low, from_high = np.minimum(start, end), np.maximum(start, end)
        for axis in range(3):
            m = np.flatnonzero((self.low[t, axis] <= from_high[p, axis])
                               & (self.high[t, axis] >= from_low[p, axis]))
            p, t = p[m], t[m]
        # Seen from the starting point, for the digits.
        a = self.corners(t, t0[p]) - start[p][:, None]
        b = self.corners(t, t1[p]) - start[p][:, None]
        way = (end - start)[p]
        low = np.minimum(corner_low(a), corner_low(b))
        high = np.maximum(corner_high(a), corner_high(b))
        m = np.flatnonzero(_all3((low <= np.maximum(way, 0.0)) & (high >= np.minimum(way, 0.0))))
        p, t, a, b, way = p[m], t[m], a[m], b[m], way[m]
        # The volume between the point and the triangle, a cubic of the share s.
        u0, du = -a[:, 0], way - (b[:, 0] - a[:, 0])
        e0, de = a[:, 1] - a[:, 0], (b[:, 1] - b[:, 0]) - (a[:, 1] - a[:, 0])
        g0, dg = a[:, 2] - a[:, 0], (b[:, 2] - b[:, 0]) - (a[:, 2] - a[:, 0])
        n0, n2 = np.cross(e0, g0), np.cross(de, dg)
        n1 = np.cross(e0, dg) + np.cross(de, g0)
        c = np.stack([_dot(u0, n0), _dot(du, n0) + _dot(u0, n1),
                      _dot(du, n1) + _dot(u0, n2), _dot(du, n2)], axis=1)
        rows, roots = _cubic_roots(c)
        if not len(rows):
            return share, found
        # Where the plane is met, whether that is inside of the triangle.
        s = roots[:, None]
        u, e, g = u0[rows] + s * du[rows], e0[rows] + s * de[rows], g0[rows] + s * dg[rows]
        ee, eg, gg = _dot(e, e), _dot(e, g), _dot(g, g)
        det = ee * gg - eg * eg
        v = gg * _dot(u, e) - eg * _dot(u, g)
        w = ee * _dot(u, g) - eg * _dot(u, e)
        slack = _EDGE * det
        hit = np.flatnonzero((det > 0) & (v >= -slack) & (w >= -slack) & (v + w <= det + slack))
        rows, roots = rows[hit], roots[hit]
        order = np.lexsort((t[rows], roots, p[rows]))
        who = p[rows][order]
        keep = order[np.concatenate([[True], np.diff(who) > 0])] if len(who) else order
        share[p[rows[keep]]] = roots[keep]
        found[p[rows[keep]]] = t[rows[keep]]
        return share, found


def _cubic_roots(c):
    """``(row, s)`` of every sign change of ``c0 + c1 s + c2 s^2 + c3 s^3`` on
    0..1. A touch that does not change sign is no crossing."""
    def f(row, s):
        k = c[row]
        return ((k[:, 3] * s + k[:, 2]) * s + k[:, 1]) * s + k[:, 0]

    # Between its turning points it only rises or only falls.
    A, B, C = 3.0 * c[:, 3], 2.0 * c[:, 2], c[:, 1]
    q = -0.5 * (B + np.copysign(np.sqrt(np.maximum(B * B - 4.0 * A * C, 0.0)), B))
    with np.errstate(divide="ignore", invalid="ignore"):
        turns = np.stack([q / A, C / q], axis=1)
    turns = np.clip(np.nan_to_num(turns, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
    turns.sort(axis=1)
    ends = np.concatenate([np.zeros((len(c), 1)), turns, np.ones((len(c), 1))], axis=1)
    rows, roots = [], []
    every = np.arange(len(c))
    for k in range(3):
        lo, hi = ends[:, k], ends[:, k + 1]
        flo, fhi = f(every, lo), f(every, hi)
        m = np.flatnonzero(((flo < 0) & (fhi >= 0)) | ((flo > 0) & (fhi <= 0)))
        lo, hi, up = lo[m].copy(), hi[m].copy(), fhi[m] > flo[m]
        for _ in range(54):
            mid = 0.5 * (lo + hi)
            below = (f(m, mid) < 0) == up
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        rows.append(m)
        roots.append(lo)
    return np.concatenate(rows), np.concatenate(roots)


def closest(points, tri):
    """Weights of the corners at the point of each triangle nearest to each of
    *points*."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    ab, ac, ap = b - a, c - a, points - a
    d1, d2 = _dot(ab, ap), _dot(ac, ap)
    d3, d4 = d1 - _dot(ab, ab), d2 - _dot(ab, ac)
    d5, d6 = d1 - _dot(ab, ac), d2 - _dot(ac, ac)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    with np.errstate(divide="ignore", invalid="ignore"):
        total = va + vb + vc
        w = np.stack([va / total, vb / total, vc / total], axis=1)
        zero, one = np.zeros(len(tri)), np.ones(len(tri))
        t = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        w = np.where(((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[:, None],
                     np.stack([zero, 1 - t, t], axis=1), w)
        t = d2 / (d2 - d6)
        w = np.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[:, None],
                     np.stack([1 - t, zero, t], axis=1), w)
        t = d1 / (d1 - d3)
        w = np.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[:, None],
                     np.stack([1 - t, t, zero], axis=1), w)
    w = np.where(((d6 >= 0) & (d5 <= d6))[:, None], np.stack([zero, zero, one], axis=1), w)
    w = np.where(((d3 >= 0) & (d4 <= d3))[:, None], np.stack([zero, one, zero], axis=1), w)
    w = np.where(((d1 <= 0) & (d2 <= 0))[:, None], np.stack([one, zero, zero], axis=1), w)
    # A triangle without area.
    return np.where(np.isfinite(w).all(axis=1)[:, None], w, [1.0, 0.0, 0.0])


def crossed(start, end, tri):
    """Whether the segment from *start* to *end* passes each triangle."""
    e, g, way = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0], end - start
    n = np.cross(e, g)
    a, b = _dot(start - tri[:, 0], n), _dot(end - tri[:, 0], n)
    with np.errstate(divide="ignore", invalid="ignore"):
        u = start + way * np.nan_to_num(a / (a - b))[:, None] - tri[:, 0]
    ee, eg, gg = _dot(e, e), _dot(e, g), _dot(g, g)
    det = ee * gg - eg * eg
    v, w = gg * _dot(u, e) - eg * _dot(u, g), ee * _dot(u, g) - eg * _dot(u, e)
    slack = _EDGE * det
    return ((a > 0) != (b > 0)) & (det > 0) & (v >= -slack) & (w >= -slack) & (v + w <= det + slack)


def outward(points, triangles) -> np.ndarray:
    """1 or -1 for each triangle of a closed piece of the mesh, by whether its
    normal points out of it or into it, and 0 for a triangle of an open one."""
    n = len(triangles)
    if not n:
        return np.zeros(0, dtype=int)
    label = np.arange(len(points))
    while True:
        low = label[triangles].min(axis=1)
        new = label.copy()
        np.minimum.at(new, triangles.ravel(), np.repeat(low, 3))
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    piece = label[triangles[:, 0]]
    edge = np.sort(triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2), axis=1)
    _, back, times = np.unique(edge, axis=0, return_inverse=True, return_counts=True)
    odd = np.zeros(len(points), dtype=bool)
    odd[np.repeat(piece, 3)[times[back.ravel()] != 2]] = True
    tri = points[triangles]
    middle = points[piece]
    volume = np.zeros(len(points))
    np.add.at(volume, piece, _dot(tri[:, 0] - middle, np.cross(tri[:, 1] - middle, tri[:, 2] - middle)))
    return np.where(odd[piece], 0, np.where(volume[piece] >= 0, 1, -1))


def inside(points, tri, way) -> np.ndarray:
    """Whether each of *points* is inside a closed surface of *tri*, by what a
    ray along X leaves and enters. *way* is `outward` of each triangle."""
    out = np.zeros(len(points), dtype=bool)
    if not len(tri):
        return out
    far = tri[:, :, 0].max() + 1.0
    low, high = tri.min(axis=1), tri.max(axis=1)
    leaves = way * np.sign(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])[:, 0])
    many = max(1, 4_000_000 // len(tri))
    for k in range(0, len(points), many):
        part = points[k:k + many]
        p, t = np.nonzero((part[:, None, 1] >= low[None, :, 1]) & (part[:, None, 1] <= high[None, :, 1])
                          & (part[:, None, 2] >= low[None, :, 2]) & (part[:, None, 2] <= high[None, :, 2])
                          & (part[:, None, 0] <= high[None, :, 0]))
        end = part[p].copy()
        end[:, 0] = far
        hit = crossed(part[p], end, tri[t])
        out[k:k + many] = np.bincount(p[hit], leaves[t[hit]], minlength=len(part)) > 0.5
    return out
