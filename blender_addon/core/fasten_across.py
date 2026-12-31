# File: fasten_across.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A trimming that bends goes on over a seam onto the piece sewn there. Each
# piece has a flat pattern of its own, so the neighbour's is laid against this
# one along the sewn edge: turned, moved and, where one is drawn from the other
# side, mirrored.

from __future__ import annotations

import math

import numpy as np


def lay_against(own, other, own_in, other_in, mirrored=None):
    """``(angle, mirror, shift)`` that takes the sewn points *other* ``(N, 2)``
    of the neighbour onto the same stitches *own* of this pattern: *mirror* (1
    or -1) on y, then a turn by *angle*, then *shift*. *own_in* and *other_in*
    are the ways into each piece from those points: the neighbour is laid on
    the far side of the edge. A patch is sewn to cloth that goes on under it, so
    no side is the far one: *mirrored* then says whether the neighbour is drawn
    from the other side. Both sets are in the same lengths."""
    own, other = np.asarray(own, float), np.asarray(other, float)
    own_in, other_in = np.asarray(own_in, float), np.asarray(other_in, float)
    best = None
    for mirror in (1.0, -1.0) if mirrored is None else (-1.0 if mirrored else 1.0,):
        flip = np.array([1.0, mirror])
        p, q = other * flip, own
        a, b = p - p.mean(axis=0), q - q.mean(axis=0)
        angle = math.atan2(float((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum()), float((a * b).sum()))
        c, s = math.cos(angle), math.sin(angle)
        turn = np.array([[c, -s], [s, c]])
        shift = q.mean(axis=0) - turn @ p.mean(axis=0)
        miss = float(np.linalg.norm(p @ turn.T + shift - q, axis=1).mean())
        # Below zero where the two insides point away from each other.
        side = float((own_in * ((other_in * flip) @ turn.T)).sum(axis=1).mean())
        rank = (side >= 0.0, miss, side)
        if best is None or rank < best[0]:
            best = rank, (angle, mirror, shift)
    return best[1]


def laid(points, angle, mirror, scale, shift):
    """*points* ``(N, 2)`` of a neighbour's pattern, on this pattern."""
    c, s = math.cos(angle), math.sin(angle)
    return (np.asarray(points, float) * (scale, scale * mirror)) @ np.array([[c, s], [-s, c]]) + shift


def inside(points, tri, slack=1e-4) -> np.ndarray:
    """Which of *points* ``(N, 2)`` lie on the triangles *tri* ``(T, 3, 2)``."""
    points, tri = np.asarray(points, float), np.asarray(tri, float)
    found = np.zeros(len(points), dtype=bool)
    if not len(tri):
        return found
    low, high = points.min(axis=0) - slack, points.max(axis=0) + slack
    tri = tri[np.all((tri.max(axis=1) >= low) & (tri.min(axis=1) <= high), axis=1)]
    a, e1, e2 = tri[:, 0], tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    keep = np.abs(area) > 1e-20
    a, e1, e2, area = a[keep], e1[keep], e2[keep], area[keep]
    # Points near each other go together, and are asked only of the triangles
    # that reach their box: *slack* lets a triangle reach past its own box by
    # that part of its size.
    corners = np.stack([a, a + e1, a + e2], axis=1)
    reach = 4.0 * slack * np.ptp(corners, axis=1)
    least, most = corners.min(axis=1) - reach, corners.max(axis=1) + reach
    across = math.ceil(math.sqrt(len(points) / 32))
    cells = (np.floor((points - low) / (high - low) * across) @ np.array([1.0, across])).astype(np.int64)
    order = np.argsort(cells, kind="stable")
    ends = np.flatnonzero(np.diff(cells[order])) + 1
    for near in np.split(order, ends):
        spots = points[near]
        k = np.flatnonzero(np.all((most >= spots.min(axis=0)) & (least <= spots.max(axis=0)), axis=1))
        for start in range(0, len(near), 256):
            off = spots[start:start + 256, None, :] - a[k][None]
            u = (off[..., 0] * e2[k, 1] - off[..., 1] * e2[k, 0]) / area[k]
            v = (e1[k, 0] * off[..., 1] - e1[k, 1] * off[..., 0]) / area[k]
            found[near[start:start + 256]] = ((u >= -slack) & (v >= -slack) & (u + v <= 1.0 + slack)).any(axis=1)
    return found
