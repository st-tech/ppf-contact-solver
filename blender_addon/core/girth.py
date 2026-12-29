# File: girth.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How far down a body an opening of the cloth goes before the body fills it: a
# tape laid round the body at one height after another. No bpy here.
#
# A garment asks for hundreds of heights, so a height is measured with numpy
# only. The check of the start pose and the panel ask for the same garment on
# the same body again and again, so an answer is kept under a digest of all it
# is made of.

import hashlib

import numpy as np

# How far one step down the body is, as a part of its size.
STEP = 0.003
# Answers kept, the oldest dropped first: far more than the openings of a scene.
KEPT = 64

_ways: dict = {}


def _hull(points) -> np.ndarray:
    """The convex hull of flat *points*, in order."""
    points = sorted(set(map(tuple, np.round(points, 6).tolist())))
    if len(points) < 3:
        return np.array(points).reshape(-1, 2)
    halves = []
    for row in (points, points[::-1]):
        half = []
        for p in row:
            while len(half) > 1 and ((half[-1][0] - half[-2][0]) * (p[1] - half[-2][1])
                                     - (half[-1][1] - half[-2][1]) * (p[0] - half[-2][0])) <= 0.0:
                half.pop()
            half.append(p)
        halves += half[:-1]
    return np.array(halves)


def _within(hull, points) -> np.ndarray:
    """Which of the flat *points* lie in the convex *hull*."""
    side = np.roll(hull, -1, axis=0) - hull
    off = points[:, None] - hull[None]
    return (side[None, :, 0] * off[..., 1] - side[None, :, 1] * off[..., 0] >= 0.0).all(axis=1)


class _Body:
    """What every height of one body shares."""

    def __init__(self, points, tri):
        self.points, self.tri = points, tri
        z = points[tri][:, :, 2]
        self.low, self.high = z.min(axis=1), z.max(axis=1)
        sides = np.sort(tri[:, [[0, 1], [1, 2], [2, 0]]], axis=2).astype(np.int64)
        # The number of each face's three edges, an edge two faces share having one.
        self.edges = np.unique(sides[..., 0] * len(points) + sides[..., 1], return_inverse=True)[1].reshape(-1, 3)


def _loops(pairs, count) -> np.ndarray:
    """A number for each of *count* points, one for all that the segments
    *pairs* join."""
    label = np.arange(count)
    while True:
        a, b = label[pairs[:, 0]], label[pairs[:, 1]]
        if np.array_equal(a, b):
            return label
        low = np.minimum(a, b)
        np.minimum.at(label, a, low)
        np.minimum.at(label, b, low)
        while True:
            up = label[label]
            if np.array_equal(up, label):
                break
            label = up


def _girth(body, height, hull) -> float:
    """The length of a tape round the parts of the body that stand in *hull* at
    *height*, 0 where there are none. An arm beside the waist is another part."""
    cut = np.flatnonzero((body.low - height < 0.0) & (body.high - height >= 0.0))
    if not len(cut):
        return 0.0
    points, start = body.points, body.tri[cut]
    end = start[:, [1, 2, 0]]
    low, high = points[start, 2] - height, points[end, 2] - height
    crossed = (low < 0.0) != (high < 0.0)        # two edges of each face cut
    a, b, low, high = start[crossed], end[crossed], low[crossed], high[crossed]
    found, key = np.unique(body.edges[cut][crossed], return_inverse=True)
    at = np.empty((len(found), 2))
    at[key] = points[a, :2] + (points[b, :2] - points[a, :2]) * (low / (low - high))[:, None]
    label = np.unique(_loops(key.reshape(-1, 2), len(found)), return_inverse=True)[1]
    lower = np.full((label.max() + 1, 2), np.inf)
    upper = -lower
    np.minimum.at(lower, label, at)
    np.maximum.at(upper, label, at)
    inside = _within(hull, (lower + upper) / 2.0)[label]
    if not inside.any():
        return 0.0
    tape = _hull(at[inside])
    return float(np.linalg.norm(np.roll(tape, -1, axis=0) - tape, axis=1).sum())


def _measure(body, ring, length, size):
    top, hull = float(ring[:, 2].mean()), _hull(ring[:, :2])
    if len(hull) < 3 or not _girth(body, top, hull):
        return 0.0
    ground = float(body.points[:, 2].min())
    down = 0.0
    while top - down > ground:
        yield
        if _girth(body, top - down, hull) >= length:
            return down
        down += STEP * size
    return top - ground


def _digest(*arrays) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    for a in arrays:
        digest.update(f"{a.dtype.str}{a.shape}".encode())
        digest.update(np.ascontiguousarray(a))
    return digest.digest()


class Tape:
    """One body, to lay openings on."""

    def __init__(self, points, tri):
        self.points, self.tri = points, tri
        self.size = float(np.ptp(points, axis=0).max())
        self._key = _digest(points, tri)
        self._body = None

    def way_down(self, ring, length):
        """How far an opening *length* round goes down from the points *ring*
        until the body fills it. 0 for one that is not round a body; one that
        nothing stops comes down to the ground. A generator, one height a
        step."""
        key = (self._key, _digest(ring), length, STEP)
        down = _ways.get(key)
        if down is None:
            if self._body is None:
                self._body = _Body(self.points, self.tri)
            down = yield from _measure(self._body, ring, length, self.size)
            if len(_ways) >= KEPT:
                del _ways[next(iter(_ways))]
            _ways[key] = down
        return down
