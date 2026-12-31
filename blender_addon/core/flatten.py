# File: flatten.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Lay a curved piece of cloth flat with as little stretch as possible, for a
# flat pattern.
#
# As rigid as possible (Liu et al. 2008): every triangle wants to keep its own
# shape and is only turned. Two steps take turns, the best turn of each
# triangle for the flat positions, then the flat positions for those turns.
# The start is the conformal map (Levy et al. 2002), which is already the
# answer for a piece that unrolls, and Anderson acceleration shortens the rest.
#
# Pure numpy, no Blender. The linear systems are solved directly: taken level
# by level from one side, the vertices make a block tridiagonal matrix.

from __future__ import annotations

import numpy as np

from .numpy_mesh_utils import unique_pairs
from .pattern import thin_triangles
from .stepped import drain

_MAX_ROUNDS = 3000
# The rounds stop once no point moves by this fraction of the piece's size.
_STILL = 1e-6
# Rounds the acceleration looks back on.
_MEMORY = 8
# Levels are put together into blocks of at least this many vertices.
_BLOCK = 32
# Cotangent weights are held in this range: a weight below zero, of an obtuse
# corner, would let the system have no least value.
_WEIGHT = (0.05, 6.0)


class FlattenError(ValueError):
    """Why a piece cannot be laid flat. ``why`` is one of ``"empty"``,
    ``"nonmanifold"``, ``"orientation"``, ``"parts"``, ``"not_a_disk"``,
    ``"degenerate"``, ``"folds"`` and ``"unsettled"``."""

    def __init__(self, why, count=0):
        super().__init__(why)
        self.why = why
        self.count = count


def _boundary_ring(tri, count):
    """The vertices around the edge of the disk *tri*, in order. Raises
    FlattenError for a surface that is not one disk."""
    half = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = half[:, 0] * count + half[:, 1]
    if len(np.unique(key)) != len(key):
        # Two faces run along one edge the same way.
        _, n = unique_pairs(np.sort(half, axis=1), return_counts=True)
        raise FlattenError("nonmanifold" if (n > 2).any() else "orientation")
    lone = half[~np.isin(half[:, 1] * count + half[:, 0], key)]
    label = np.arange(count)
    while True:
        low = np.minimum(label[half[:, 0]], label[half[:, 1]])
        spread = label.copy()
        np.minimum.at(spread, half[:, 0], low)
        np.minimum.at(spread, half[:, 1], low)
        spread = spread[spread]
        if np.array_equal(spread, label):
            break
        label = spread
    if len(np.unique(label)) != 1:
        raise FlattenError("parts", len(np.unique(label)))
    edges = len(unique_pairs(np.sort(half, axis=1)))
    if not len(lone) or count - edges + len(tri) != 1:
        raise FlattenError("not_a_disk")
    after = dict(zip(lone[:, 0].tolist(), lone[:, 1].tolist()))
    if len(after) != len(lone):
        raise FlattenError("nonmanifold")
    ring = [int(lone[0, 0])]
    while after[ring[-1]] != ring[0]:
        ring.append(after[ring[-1]])
    if len(ring) != len(lone):
        raise FlattenError("not_a_disk")
    return np.array(ring)


def _levels(tri, count, seed):
    """The blocks of vertices, in order: an edge only joins a block to itself
    or to the next."""
    half = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    a = np.concatenate([half[:, 0], half[:, 1]])
    b = np.concatenate([half[:, 1], half[:, 0]])[np.argsort(a, kind="stable")]
    many = np.bincount(a, minlength=count)
    start = np.cumsum(many) - many
    level = np.full(count, -1)
    level[seed] = 0
    front, last = 0, np.array([seed])
    while True:
        n = many[last]
        reached = b[np.repeat(start[last] - (np.cumsum(n) - n), n) + np.arange(n.sum())]
        last = np.unique(reached[level[reached] < 0])
        if not len(last):
            break
        front += 1
        level[last] = front
    order = np.argsort(level, kind="stable")
    ends = np.searchsorted(level[order], np.arange(front + 1), side="right")
    blocks, start = [], 0
    for end in ends:
        if end - start >= _BLOCK or end == count:
            blocks.append(order[start:end])
            start = end
    return blocks


def _rows_joined(rows, parts, count):
    """The sum of the rows *parts* of each number in *rows*, which is sorted,
    as ``(numbers, sums)``."""
    first = np.flatnonzero(np.r_[True, rows[1:] != rows[:-1]]) if len(rows) else rows
    return rows[first], np.add.reduceat(parts, first, axis=0) if len(first) else np.zeros((0, count), parts.dtype)


class _Direct:
    """A Hermitian positive definite matrix, block tridiagonal in the order
    *blocks*, factored once. *rows*, *cols*, *values*: its entries, summed.
    The unknowns *held* keep the value given to :meth:`solve`.

    What joins a block to the one before has a few entries a row and is never
    made dense: the product of two dense blocks is what takes the time, numpy
    as Blender ships it having no fast one."""

    @classmethod
    def steps(cls, blocks, rows, cols, values, held):
        """The matrix, yielding after each block."""
        made = cls()
        made.blocks, made.held = blocks, held
        yield from made._factor(rows, cols, values)
        return made

    def _factor(self, rows, cols, values):
        size = sum(len(k) for k in self.blocks)
        block, place = np.empty(size, dtype=np.int64), np.empty(size, dtype=np.int64)
        for n, members in enumerate(self.blocks):
            block[members], place[members] = n, np.arange(len(members))
        free = np.ones(size, dtype=bool)
        free[self.held] = False
        pull = free[rows] & ~free[cols]
        self.pull = rows[pull], cols[pull], values[pull]
        keep = free[rows] & free[cols]
        rows = np.concatenate([rows[keep], self.held])
        cols = np.concatenate([cols[keep], self.held])
        values = np.concatenate([values[keep], np.ones(len(self.held))])
        # The entries within a block and those that join it to the one before,
        # each with those of one block together.
        within, before = (np.flatnonzero(block[rows] - block[cols] == k) for k in (0, 1))
        within, before = (k[np.argsort(block[rows[k]], kind="stable")] for k in (within, before))
        marks = np.arange(len(self.blocks) + 1)
        own_ends, side_ends = (np.searchsorted(block[rows[k]], marks) for k in (within, before))
        # Per block the inverse of what is left of it, and its entries with the
        # one before as ``(rows, columns, values)``, by row.
        self.inverse, self.side = [], []
        for n, members in enumerate(self.blocks):
            k, width = within[own_ends[n]:own_ends[n + 1]], len(members)
            own = np.zeros((width, width), dtype=values.dtype)
            np.add.at(own, (place[rows[k]], place[cols[k]]), values[k])
            k = before[side_ends[n]:side_ends[n + 1]]
            k = k[np.argsort(place[rows[k]], kind="stable")]
            r, c, v = place[rows[k]], place[cols[k]], values[k]
            self.side.append((r, c, v))
            if len(r):
                there, half = _rows_joined(r, v[:, None] * self.inverse[n - 1][c], len(self.blocks[n - 1]))
                there, whole = _rows_joined(r, v.conj()[:, None] * half.T[c], len(there))
                own[np.ix_(there, there)] -= whole.T
            self.inverse.append(np.linalg.inv(own))
            yield

    def solve(self, rhs, given):
        """*rhs* and *given* ``(size, k)``."""
        rows, cols, values = self.pull
        rhs = rhs.copy()
        np.add.at(rhs, rows, -values[:, None] * given[cols])
        rhs[self.held] = given[self.held]
        half = []
        for n, members in enumerate(self.blocks):
            part = rhs[members]
            r, c, v = self.side[n]
            if len(r):
                np.subtract.at(part, r, v[:, None] * half[n - 1][c])
            half.append(self.inverse[n] @ part)
        out = np.empty_like(rhs)
        for n in range(len(self.blocks) - 1, -1, -1):
            out[self.blocks[n]] = half[n]
            if n + 1 < len(self.blocks):
                r, c, v = self.side[n + 1]
                part = np.zeros_like(half[n])
                np.add.at(part, c, v.conj()[:, None] * out[self.blocks[n + 1]][r])
                out[self.blocks[n]] -= self.inverse[n] @ part
        return out


def _laplacian(edges, weights):
    a, b = edges[:, 0], edges[:, 1]
    return (np.concatenate([a, b, a, b]), np.concatenate([a, b, b, a]),
            np.concatenate([weights, weights, -weights, -weights]))


def _conformal(points, tri, ring, blocks, edges, weights):
    """The map that keeps angles best: two vertices of the outline far apart
    are held, and it comes out at any size."""
    count = len(points)
    first = ring[np.argmax(np.linalg.norm(points[ring] - points[ring[0]], axis=1))]
    second = ring[np.argmax(np.linalg.norm(points[ring] - points[first], axis=1))]
    # The unknown of a vertex is u + i v. The energy is that of u and of v
    # less the area inside the outline.
    rows, cols, values = _laplacian(edges, weights)
    i, j = ring, np.roll(ring, -1)
    half = np.full(len(ring), 0.5j)
    held = np.array([first, second])
    given = np.zeros((count, 1), dtype=complex)
    given[second] = np.linalg.norm(points[second] - points[first])
    system = yield from _Direct.steps(blocks, np.concatenate([rows, i, j]), np.concatenate([cols, j, i]),
                                      np.concatenate([values, half, -half]), held)
    flat = system.solve(np.zeros((count, 1), dtype=complex), given)[:, 0]
    return np.stack([flat.real, flat.imag], axis=1)


def _own_shapes(points, tri):
    """Each triangle in its own plane, ``(T, 3, 2)``, corners in order, and
    the two axes of that plane in space."""
    e1 = points[tri[:, 1]] - points[tri[:, 0]]
    e2 = points[tri[:, 2]] - points[tri[:, 0]]
    l1 = np.linalg.norm(e1, axis=1)
    x = e1 / np.maximum(l1, 1e-30)[:, None]
    up = e2 - (e2 * x).sum(axis=1)[:, None] * x
    h = np.linalg.norm(up, axis=1)
    y = up / np.maximum(h, 1e-30)[:, None]
    local = np.zeros((len(tri), 3, 2))
    local[:, 1, 0] = l1
    local[:, 2, 0] = (e2 * x).sum(axis=1)
    local[:, 2, 1] = h
    return local, x, y


def flatten(points, tri, up=(0.0, 0.0, 1.0)):
    """:func:`flatten_steps` run to its end."""
    return drain(flatten_steps(points, tri, up))


def flatten_steps(points, tri, up=(0.0, 0.0, 1.0)):
    """Lay the disk of triangles *tri* over *points* ``(N, 3)`` flat.

    Every vertex is in some triangle. Returns ``(flat, worst)``: ``(N, 2)``
    positions in the units of *points*, from (0, 0) up, seen from the front of
    the triangles with *up* pointing up; and the most, in percent, that the
    curved piece is longer or shorter than the flat one anywhere. Raises
    FlattenError. It yields between pieces of work of some milliseconds.
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    count = len(points)
    if not len(tri):
        raise FlattenError("empty")
    ring = _boundary_ring(tri, count)
    local, ex, ey = _own_shapes(points, tri)
    size = float(np.ptp(points, axis=0).max())
    area = local[:, 1, 0] * local[:, 2, 1]
    # A triangle the pattern would read as having no area.
    thin = area <= 1e-12 * size * size
    thin[thin_triangles(local.reshape(-1, 2), np.arange(3 * len(tri)).reshape(-1, 3))] = True
    if thin.any():
        raise FlattenError("degenerate", int(thin.sum()))

    # Edge k of a triangle runs from corner k to corner k + 1; its weight is
    # half the cotangent of the corner across.
    ends, sides, cot, true = [], [], [], []
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        a, b = local[:, i] - local[:, k], local[:, j] - local[:, k]
        cross = np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
        true.append(0.5 * (a * b).sum(axis=1) / cross)
        cot.append(np.clip(true[-1], *_WEIGHT))
        ends.append(tri[:, [i, j]])
        sides.append(local[:, i] - local[:, j])
    edges, weights = np.concatenate(ends), np.concatenate(cot)

    blocks = _levels(tri, count, ring[0])
    flat = yield from _conformal(points, tri, ring, blocks, edges, np.concatenate(true))
    u, v = flat[tri[:, 1]] - flat[tri[:, 0]], flat[tri[:, 2]] - flat[tri[:, 0]]
    made = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    flat *= np.sqrt(area.sum() / made)

    # One vertex is held: the flat piece may otherwise drift as a whole.
    held = np.array([ring[0]])
    system = yield from _Direct.steps(blocks, *_laplacian(edges, weights), held)

    def step(flat):
        """``(next positions, energy of these)``."""
        rhs = np.zeros((count, 2))
        energy = 0.0
        dot = np.zeros(len(tri))
        twist = np.zeros(len(tri))
        for (end, side, w) in zip(ends, sides, cot):
            now = flat[end[:, 0]] - flat[end[:, 1]]
            dot += w * (side * now).sum(axis=1)
            twist += w * (side[:, 0] * now[:, 1] - side[:, 1] * now[:, 0])
            energy += float((w * ((now * now).sum(axis=1) + (side * side).sum(axis=1))).sum())
        turn = np.arctan2(twist, dot)
        c, s = np.cos(turn), np.sin(turn)
        energy -= 2.0 * float(np.hypot(dot, twist).sum())
        for (end, side, w) in zip(ends, sides, cot):
            d = np.stack([w * (c * side[:, 0] - s * side[:, 1]),
                          w * (s * side[:, 0] + c * side[:, 1])], axis=1)
            np.add.at(rhs, end[:, 0], d)
            np.add.at(rhs, end[:, 1], -d)
        return system.solve(rhs, flat), energy

    changes, results, last, plain, lowest = [], [], None, flat, np.inf
    for _ in range(_MAX_ROUNDS):
        yield
        new, energy = step(flat)
        if energy > lowest and flat is not plain:
            # The jump went uphill: take the plain round and forget the past.
            flat, changes, results, last = plain, [], [], None
            continue
        lowest = energy
        change = (new - flat).ravel()
        if np.abs(change).max() <= _STILL * size:
            flat = new
            break
        if last is not None:
            changes.append(change - last[0])
            results.append(new.ravel() - last[1])
            del changes[:-_MEMORY], results[:-_MEMORY]
        last = change, new.ravel()
        plain = flat = new
        if changes:
            mix = np.linalg.lstsq(np.array(changes).T, change, rcond=None)[0]
            flat = (new.ravel() - np.array(results).T @ mix).reshape(count, 2)
    else:
        raise FlattenError("unsettled")

    # The map of each triangle from its own plane to the flat one.
    own = np.stack([local[:, 1], local[:, 2]], axis=2)
    out = np.stack([flat[tri[:, 1]] - flat[tri[:, 0]], flat[tri[:, 2]] - flat[tri[:, 0]]], axis=2)
    j = out @ np.linalg.inv(own)
    turned = np.linalg.det(j) <= 0.0
    if turned.any():
        raise FlattenError("folds", int(turned.sum()))
    stretch = np.linalg.svd(j, compute_uv=False)
    squashed = thin_triangles(flat, tri)
    if len(squashed):
        raise FlattenError("folds", len(squashed))
    worst = 100.0 * float(np.abs(1.0 / stretch - 1.0).max())

    # Turn the piece so that *up* points up.
    up = np.asarray(up, dtype=np.float64)
    for axis in (up, np.array([0.0, 1.0, 0.0])):
        seen = np.stack([ex @ axis, ey @ axis], axis=1)
        mean = (np.einsum("nij,nj->ni", j, seen) * area[:, None]).sum(axis=0) / area.sum()
        if np.linalg.norm(mean) > 0.05:
            tilt = 0.5 * np.pi - np.arctan2(mean[1], mean[0])
            rotate = np.array([[np.cos(tilt), -np.sin(tilt)], [np.sin(tilt), np.cos(tilt)]])
            flat = flat @ rotate.T
            break
    return flat - flat.min(axis=0), worst
