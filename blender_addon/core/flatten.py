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

from .pattern import thin_triangles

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
        undirected = np.sort(half, axis=1)
        _, n = np.unique(undirected, axis=0, return_counts=True)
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
    edges = len(np.unique(np.sort(half, axis=1), axis=0))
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
    b = np.concatenate([half[:, 1], half[:, 0]])
    level = np.full(count, -1)
    level[seed] = 0
    front = 0
    while True:
        reached = b[level[a] == front]
        reached = reached[level[reached] < 0]
        if not len(reached):
            break
        front += 1
        level[reached] = front
    order = np.argsort(level, kind="stable")
    ends = np.searchsorted(level[order], np.arange(front + 1), side="right")
    blocks, start = [], 0
    for end in ends:
        if end - start >= _BLOCK or end == count:
            blocks.append(order[start:end])
            start = end
    return blocks


class _Direct:
    """A symmetric positive definite matrix, block tridiagonal in the order
    *blocks*, factored once. *rows*, *cols*, *values*: its entries, summed.
    The unknowns *held* keep the value given to :meth:`solve`."""

    def __init__(self, blocks, rows, cols, values, held):
        size = sum(len(k) for k in blocks)
        block, place = np.empty(size, dtype=np.int64), np.empty(size, dtype=np.int64)
        for n, members in enumerate(blocks):
            block[members], place[members] = n, np.arange(len(members))
        self.blocks, self.held = blocks, held
        free = np.ones(size, dtype=bool)
        free[held] = False
        pull = free[rows] & ~free[cols]
        self.pull = rows[pull], cols[pull], values[pull]
        keep = free[rows] & free[cols]
        rows, cols, values = rows[keep], cols[keep], values[keep]
        rows = np.concatenate([rows, held])
        cols = np.concatenate([cols, held])
        values = np.concatenate([values, np.ones(len(held))])
        self.low, self.side = [], []
        for n, members in enumerate(blocks):
            def part(other):
                here = (block[rows] == n) & (block[cols] == other)
                out = np.zeros((len(members), len(blocks[other])))
                np.add.at(out, (place[rows[here]], place[cols[here]]), values[here])
                return out

            own = part(n)
            if n:
                side = part(n - 1) @ self.low[n - 1].T
                own -= side @ side.T
            else:
                side = None
            self.side.append(side)
            self.low.append(np.linalg.inv(np.linalg.cholesky(own)))

    def solve(self, rhs, given):
        """*rhs* and *given* ``(size, k)``."""
        rows, cols, values = self.pull
        rhs = rhs.copy()
        np.add.at(rhs, rows, -values[:, None] * given[cols])
        rhs[self.held] = given[self.held]
        half = []
        for n, members in enumerate(self.blocks):
            part = rhs[members]
            if n:
                part = part - self.side[n] @ half[n - 1]
            half.append(self.low[n] @ part)
        out = np.empty_like(rhs)
        for n in range(len(self.blocks) - 1, -1, -1):
            part = half[n]
            if n + 1 < len(self.blocks):
                part = part - self.side[n + 1].T @ out[self.blocks[n + 1]]
            out[self.blocks[n]] = self.low[n].T @ part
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
    # u of vertex i is unknown 2 i, v is 2 i + 1. The energy is that of u and
    # of v less the area inside the outline.
    rows, cols, values = _laplacian(edges, weights)
    i, j = ring, np.roll(ring, -1)
    half = np.full(len(ring), 0.5)
    ar = np.concatenate([2 * i, 2 * j])
    ac = np.concatenate([2 * j + 1, 2 * i + 1])
    av = np.concatenate([-half, half])
    rows = np.concatenate([2 * rows, 2 * rows + 1, ar, ac])
    cols = np.concatenate([2 * cols, 2 * cols + 1, ac, ar])
    values = np.concatenate([values, values, av, av])
    held = np.array([2 * first, 2 * first + 1, 2 * second, 2 * second + 1])
    given = np.zeros((2 * count, 1))
    given[2 * second] = np.linalg.norm(points[second] - points[first])
    pairs = [np.stack([2 * k, 2 * k + 1], axis=1).ravel() for k in blocks]
    system = _Direct(pairs, rows, cols, values, held)
    return system.solve(np.zeros((2 * count, 1)), given).reshape(count, 2)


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
    """Lay the disk of triangles *tri* over *points* ``(N, 3)`` flat.

    Every vertex is in some triangle. Returns ``(flat, worst)``: ``(N, 2)``
    positions in the units of *points*, from (0, 0) up, seen from the front of
    the triangles with *up* pointing up; and the most, in percent, that the
    curved piece is longer or shorter than the flat one anywhere. Raises
    FlattenError.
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
    flat = _conformal(points, tri, ring, blocks, edges, np.concatenate(true))
    u, v = flat[tri[:, 1]] - flat[tri[:, 0]], flat[tri[:, 2]] - flat[tri[:, 0]]
    made = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]).sum()
    flat *= np.sqrt(area.sum() / made)

    # One vertex is held: the flat piece may otherwise drift as a whole.
    held = np.array([ring[0]])
    system = _Direct(blocks, *_laplacian(edges, weights), held)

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
