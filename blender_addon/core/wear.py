# File: core/wear.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Where cloth wears: how far each point stands out of its surroundings, over the
# solved frames. Rubbed cloth pales on the ridge of a crease and stays dark in its
# valley, so the whiskers at a lap come from how the garment was worn.
#
# A point stands out by the difference of two smoothings of the cloth, one over
# ``FINE`` meters and one over ``WIDE``. Both are lengths on the cut cloth, so a
# finer mesh gives the same wear. Smoothing is the heat equation on the mesh, as a
# sum of Chebyshev polynomials: its steps grow with the length, not its square, and
# both smoothings come out of the same steps. Pure numpy.

import numpy as np

# In meters. A crease narrower than FINE is noise of the mesh, and one wider than
# WIDE is the shape of the body.
FINE, WIDE = 0.006, 0.0156
# In meters: from how far out a point begins to pale and is pale, and from how far
# in it begins to stay dark and is dark.
RIDGE, VALLEY = (0.0004, 0.003), (0.0004, 0.0022)
# In meters: a crease has to be deeper to count in the mean over the frames, which
# weighs each frame by how deep it is there.
SHALLOW = 0.0003
_REST = 1e-3                      # what the sum leaves out, as a share


class Cloth:
    """The mesh of a garment, for :func:`stands_out`. *edges*: ``(E, 2)`` points, none
    twice, with their *lengths* on the cut cloth in meters. *triangles*: ``(T, 3)``,
    all facing out. *parts*: the piece of each point, from 0. Every point has an edge."""

    def __init__(self, edges, lengths, triangles, parts):
        count = len(parts)
        both = np.concatenate([edges, edges[:, ::-1]])
        order = np.argsort(both[:, 0], kind="stable")
        self.near, degree = both[order, 1], np.bincount(both[:, 0], minlength=count)
        if not degree.all():
            raise ValueError("a point without an edge has no surroundings")
        self.first = np.concatenate([[0], np.cumsum(degree)[:-1]])
        # The mean over the ring is off by its mean squared length / 4 times the Laplacian.
        square = np.bincount(both[:, 0], np.concatenate([lengths, lengths]) ** 2, count) / degree
        square = np.maximum(square, 0.1 * np.median(square))         # a sliver would ask for many steps
        self.top = 8.0 / float(square.min())
        self.degree = degree[:, None].astype(np.float32)
        self.rate = (4.0 / square / degree)[:, None].astype(np.float32)
        self.triangles, self.parts = triangles, parts
        self.weights = [_series(0.25 * self.top * size * size) for size in (FINE, WIDE)]

    def smoothed(self, points) -> tuple:
        """*points*, ``(N, K)``, spread over ``FINE`` and over ``WIDE``."""
        def step(x):               # the operator, brought to between -1 and 1
            return x + (2.0 / self.top) * self.rate * (np.add.reduceat(x[self.near], self.first) - self.degree * x)

        last, now = points, step(points)
        out = [w[0] * last + (w[1] * now if len(w) > 1 else 0.0) for w in self.weights]
        for k in range(2, max(map(len, self.weights))):
            last, now = now, 2.0 * step(now) - last
            for each, w in zip(out, self.weights):
                if k < len(w):
                    each += w[k] * now
        return tuple(out)


def _series(z) -> np.ndarray:
    """The Chebyshev coefficients of ``exp(z (x - 1))``."""
    count = int(np.ceil(np.sqrt(2.0 * z * np.log(1.0 / _REST)) + np.log(1.0 / _REST) / 3.0)) + 2
    at = (np.arange(4 * count) + 0.5) * np.pi / (4 * count)
    value = np.exp(z * (np.cos(at) - 1.0))
    out = np.cos(np.arange(count)[:, None] * at) @ value * 2.0 / len(at)
    out[0] *= 0.5
    return out.astype(np.float32)


def stands_out(cloth, points) -> np.ndarray:
    """In meters, how far each of *points*, ``(N, 3)``, stands out of the cloth round
    it, less the middle of its piece: a sleeve is round and stands out everywhere."""
    points = np.asarray(points, dtype=np.float32)
    fine, wide = cloth.smoothed(points - points.mean(axis=0))
    a, b, c = (wide[cloth.triangles[:, k]] for k in range(3))
    normal = np.cross(b - a, c - a)
    normal = np.stack([sum(np.bincount(cloth.triangles[:, k], normal[:, x], len(points)) for k in range(3)) for x in range(3)], axis=1)
    normal /= np.maximum(np.linalg.norm(normal, axis=1), 1e-30)[:, None]
    out = ((fine - wide) * normal).sum(axis=1)
    for part in range(cloth.parts.max() + 1):
        here = cloth.parts == part
        if here.any():
            out[here] -= np.median(out[here])
    return out


def worn(frames) -> np.ndarray:
    """From 1, pale, to -1, dark: the wear by the heights of each of *frames*
    (:func:`stands_out`). The deeper a point is creased, the more its frame counts."""
    total = weight = 0.0
    count = 0
    for height in frames:
        total, weight, count = total + np.abs(height) * height, weight + np.abs(height), count + 1
    if not count:
        raise ValueError("no frame to measure the wear on")
    height = total / (weight + SHALLOW * count)
    return (_rise(height, *RIDGE) - _rise(-height, *VALLEY)).astype(np.float32)


def _rise(x, low, high) -> np.ndarray:
    t = np.clip((x - low) / (high - low), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def chosen(count, most) -> np.ndarray:
    """At most *most* of *count* frames, evenly spread, the first and the last among them."""
    return np.unique(np.linspace(0, count - 1, min(count, most)).round().astype(int)) if count else np.zeros(0, dtype=int)
