# File: fluid_cut.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Where the Flow View's slice cuts the objects in the air.

No ``bpy`` here. Points are in Blender's axes; a slice is ``axis = at``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Surface:
    """One object's triangles in the world at the frame shown."""

    points: np.ndarray      # (n, 3)
    triangles: np.ndarray   # (m, 3)
    # Whether a closed mesh is filled with matter: a solid or a collider is, a
    # balloon of cloth holds air.
    solid: bool = False


@dataclass
class Cut:
    """The slice through every object."""

    lines: np.ndarray       # (n, 2, 3), the outline's segments
    solids: list            # for each solid cut, the segments around its inside


def _segments(surface: Surface, axis: int, at: float):
    """The segments the slice cuts the triangles in, ``(n, 2, 3)``, and the
    mesh edge each end lies on, ``(n, 2)``."""
    points = np.asarray(surface.points, dtype=np.float64)
    tri = np.asarray(surface.triangles, dtype=np.int64)
    height = points[:, axis] - at
    above = height > 0.0
    up = above[tri]
    count = up.sum(axis=1)
    hit = np.flatnonzero((count == 1) | (count == 2))
    tri, up, count = tri[hit], up[hit], count[hit]
    # The corner that is alone on its side: both ends lie on its edges.
    alone = np.argmax(up == (count == 1)[:, None], axis=1)
    row = np.arange(len(tri))
    a = tri[row, alone]
    ends, edges = [], []
    for k in (1, 2):
        b = tri[row, (alone + k) % 3]
        # From the lower number, so both triangles of an edge give one point.
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        t = (height[lo] / (height[lo] - height[hi]))[:, None]
        p = points[lo] + t * (points[hi] - points[lo])
        p[:, axis] = at
        ends.append(p)
        edges.append(lo * len(points) + hi)
    return np.stack(ends, axis=1), np.stack(edges, axis=1)


def _closed(surface: Surface) -> bool:
    """Whether every edge of the mesh lies between two triangles."""
    tri = np.asarray(surface.triangles, dtype=np.int64)
    a, b = tri.ravel(), np.roll(tri, -1, axis=1).ravel()
    _, count = np.unique(
        np.minimum(a, b) * len(surface.points) + np.maximum(a, b), return_counts=True)
    return bool((count % 2 == 0).all())


def cut(surfaces, axis: int, at: float) -> Cut:
    """Where the slice cuts *surfaces*. A closed collider with a whole other
    object in it is a room, whose inside is air."""
    parts, solids = [], []
    for s in surfaces:
        segments, edges = _segments(s, axis, at)
        parts.append(segments)
        if (s.solid and len(segments) and _closed(s)
                and (np.unique(edges, return_counts=True)[1] % 2 == 0).all()):
            solids.append(len(parts) - 1)

    def is_room(k):
        return any(holds(parts[k], other[:, 0], axis).all()
                   for j, other in enumerate(parts) if j != k and len(other))

    return Cut(lines=np.concatenate([np.zeros((0, 2, 3)), *parts]),
               solids=[parts[k] for k in solids if not is_room(k)])


def _plane_axes(axis: int):
    return [a for a in range(3) if a != axis]


def holds(segments, points, axis: int) -> np.ndarray:
    """Whether the outline *segments* encloses each of *points* on the slice."""
    out = np.zeros(len(points), dtype=bool)
    if not len(segments):
        return out
    u, v = _plane_axes(axis)
    a, b = segments[:, 0], segments[:, 1]
    rise = b[:, v] - a[:, v]
    slope = (b[:, u] - a[:, u]) / np.where(rise == 0.0, 1.0, rise)
    # In parts, so that many points by many segments stay small in memory.
    for first in range(0, len(points), 1024):
        p = points[first:first + 1024, None]
        crossed = ((a[:, v] > p[..., v]) != (b[:, v] > p[..., v])) & (
            p[..., u] < a[:, u] + (p[..., v] - a[:, v]) * slope)
        out[first:first + 1024] = crossed.sum(axis=1) % 2 == 1
    return out


def fill(segments, axis: int) -> np.ndarray:
    """Triangles ``(3 n, 3)`` over what the outline *segments* encloses: a strip
    between every two neighboring heights of its corners, cut where it meets
    the outline."""
    if not len(segments):
        return np.zeros((0, 3))
    u, v = _plane_axes(axis)
    height, at = np.unique(segments[..., v], return_inverse=True)
    at = at.reshape(-1, 2)
    first, last = at.min(axis=1), at.max(axis=1)
    spans = last - first
    edge = np.repeat(np.arange(len(segments)), spans)
    if not len(edge):
        return np.zeros((0, 3))
    start = np.cumsum(spans) - spans
    strip = first[edge] + np.arange(len(edge)) - start[edge]
    a, b = segments[edge, 0], segments[edge, 1]
    slope = (b[:, u] - a[:, u]) / (b[:, v] - a[:, v])
    low = a[:, u] + (height[strip] - a[:, v]) * slope
    high = a[:, u] + (height[strip + 1] - a[:, v]) * slope
    order = np.lexsort((low + high, strip))
    strip, low, high = strip[order], low[order], high[order]
    # A closed outline crosses each strip an even number of times.
    left, right = slice(0, None, 2), slice(1, None, 2)
    bottom, top = height[strip[left]], height[strip[left] + 1]

    def corner(across, up):
        p = np.empty((len(across), 3))
        p[:, axis], p[:, u], p[:, v] = segments[0, 0, axis], across, up
        return p

    p, q = corner(low[left], bottom), corner(low[right], bottom)
    r, s = corner(high[right], top), corner(high[left], top)
    return np.stack([p, q, r, p, r, s], axis=1).reshape(-1, 3)
