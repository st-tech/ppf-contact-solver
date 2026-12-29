# File: _refine_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

"""Cut a cloth mesh finer where a run of it was not resolved.

:func:`measure` reads the elastic energy of a finished run, triangle by
triangle, and says how much of it the mesh cannot be right about. It compares
the run with nothing but itself: another run, finer or not, folds elsewhere.

- Compression. Cloth gives way to it by buckling. What is still compressed did
  not buckle, because the triangle is too large for the wrinkle.
- Bending that the smooth curvature around a hinge does not explain (after
  Zienkiewicz and Zhu 1987): a crease narrower than the triangles, a zigzag.

:func:`refine` then divides the source mesh, always the triangle that the runs
before predict the most of this energy in. It starts from the source each time,
so triangles that turned out not to be needed are gone again.

A fold does not come back at the very same place, so what is measured is spread
a little around, and all the runs so far count, the last one most.

Triangles are divided in halves across their longest edge and kept well shaped.
On thin, slanted ones the bending energy of the solver is many times too large,
even where they follow the folds, and the cloth turns stiff.

The refinement is nested: the vertices of the source keep their numbers and
their place, every source edge is still there as a chain of edges, and every
triangle lies in one source triangle. So the refined surface is the source
surface, and what is held on vertices, on edges or on corners carries over.

Pure numpy, no solver and no Blender: the add-on carries a copy
(``blender_addon/core/refine.py``), identical but for its license line.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# How many times the triangles of the source the last pass may have.
INCREASE = 3.0
# How far a demand is spread, in parts of the side of the cloth: about how far
# the folds of two runs of one scene lie apart.
_SPREAD = 0.0175
# What the run before counts beside the last one.
_FADE = 0.5
# `BEND_SCALE` of the solver (`shell_bend_stiffness.kernel.cpp`).
_BEND_SCALE = 1.28e-5
# Compression below this strain asks for nothing.
_LEAST_STRAIN = 1e-4
# A triangle is told by the triangle it was cut from as much as by runs that
# cover this part of it.
_INHERIT = 0.1
# An edge is not cut below 0.71 of the shortest asked for.
_CUT_OVER = np.sqrt(2.0)
_MAX_ROUNDS = 64


def _cross(a, b):
    return np.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        axis=-1,
    )


def _dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def _unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-300)


def _normals(x, tri):
    return _unit(_cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]))


def _eigen(m):
    """Eigenvalues ``(n, 2)`` and eigenvectors, as columns, of symmetric 2x2."""
    a, b, d = m[:, 0, 0], m[:, 0, 1], m[:, 1, 1]
    turn = 0.5 * np.arctan2(2.0 * b, a - d)
    mean, radius = 0.5 * (a + d), np.hypot(0.5 * (a - d), b)
    c, s = np.cos(turn), np.sin(turn)
    vectors = np.empty_like(m)
    vectors[:, 0, 0], vectors[:, 1, 0] = c, s
    vectors[:, 0, 1], vectors[:, 1, 1] = -s, c
    return np.stack((mean + radius, mean - radius), axis=1), vectors


def edge_table(tri):
    """``(edges, of)``: the edges of the triangles as sorted vertex pairs, and
    the edge at each side of each triangle; side ``k`` joins corners ``k`` and
    ``k + 1``."""
    tri = np.asarray(tri, dtype=np.int64)
    a, b = tri, np.roll(tri, -1, axis=1)
    low, high = np.minimum(a, b).ravel(), np.maximum(a, b).ravel()
    count = int(tri.max()) + 1 if tri.size else 1
    keys, of = np.unique(low * count + high, return_inverse=True)
    return np.stack((keys // count, keys % count), axis=1), of.reshape(-1, 3)


def _edge_ids(edges, pairs):
    """The row of *edges*, sorted as ``edge_table`` returns them, holding each
    of *pairs*, or -1."""
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    if not len(edges) or not len(pairs):
        return np.full(len(pairs), -1, dtype=np.int64)
    count = int(max(edges.max(), pairs.max())) + 1
    keys = edges[:, 0] * count + edges[:, 1]
    asked = pairs.min(axis=1) * count + pairs.max(axis=1)
    at = np.minimum(np.searchsorted(keys, asked), len(keys) - 1)
    return np.where(keys[at] == asked, at, -1)


def _two_sided(edges, of):
    """``(ids, face, side)`` of the edges with exactly two triangles."""
    order = np.argsort(of.ravel(), kind="stable")
    used = np.bincount(of.ravel(), minlength=len(edges))
    first = np.cumsum(used) - used
    ids = np.flatnonzero(used == 2)
    slots = np.stack((order[first[ids]], order[first[ids] + 1]), axis=1)
    return ids, slots // 3, slots % 3


class _Elastic:
    """The elastic energy of the triangles and hinges of a mesh."""

    def __init__(self, rest, tri, young, bend, density):
        self.tri, count = tri, len(rest)
        x = rest[tri]
        weighted = _cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
        self.area = 0.5 * np.linalg.norm(weighted, axis=1)
        normal = _unit(weighted)
        first = _unit(x[:, 1] - x[:, 0])
        axes = np.stack((first, _cross(normal, first)), axis=2)
        sides = np.stack((x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=2)
        self.inverse = np.linalg.inv(np.einsum("fji,fjk->fik", axes, sides))
        self.stretch = 0.5 * young * density * self.area

        edges, of = edge_table(tri)
        _, face, side = _two_sided(edges, of)
        ends = np.stack(
            (tri[face[:, 0], side[:, 0]], tri[face[:, 0], (side[:, 0] + 1) % 3]), axis=1
        )
        # Two triangles that go round the same way pass their edge in opposite
        # directions; where they do not, no signed angle exists.
        ok = tri[face[:, 1], side[:, 1]] == ends[:, 1]
        self.face, self.ends = face, ends = face[ok], ends[ok]
        edge = rest[ends[:, 1]] - rest[ends[:, 0]]
        area = self.area[face].sum(axis=1)
        self.bend = (
            0.5 * _BEND_SCALE * _dot(edge, edge) / area * (bend * density)[face].mean(axis=1)
        )
        self.rest_angle = self._angles(rest, normal)

        # From middle to middle of the two triangles, laid flat about the edge.
        along = _unit(edge)
        across = _unit(_cross(along, normal[face[:, 0]] + normal[face[:, 1]]))
        off = x.mean(axis=1)[face] - rest[ends[:, 0]][:, None]
        run = np.einsum("hki,hi->hk", off, along)
        wide = np.linalg.norm(off - run[..., None] * along[:, None], axis=2).sum(axis=1)
        step = (run[:, 1] - run[:, 0])[:, None] * along + wide[:, None] * across

        # Where the cloth curves by S, the normal turns by S . step, and the
        # hinge shows the part across its edge. S is fitted at each vertex to
        # the hinges of the triangles around it.
        normal_at = np.zeros((count, 3))
        for k in range(3):
            np.add.at(normal_at, tri[:, k], weighted)
        normal_at = _unit(normal_at)
        first = _unit(_cross(normal_at, np.eye(3)[np.argmin(np.abs(normal_at), axis=1)]))
        axes = np.stack((first, _cross(normal_at, first)), axis=2)
        many = max(len(face), 1)
        pairs = np.unique(tri[face].reshape(-1) * many + np.repeat(np.arange(len(face)), 6))
        self.vertex, self.hinge = np.divmod(pairs, many)
        a = np.einsum("pi,pij->pj", across[self.hinge], axes[self.vertex])
        b = np.einsum("pi,pij->pj", step[self.hinge], axes[self.vertex])
        self.row = np.stack(
            (a[:, 0] * b[:, 0], a[:, 0] * b[:, 1] + a[:, 1] * b[:, 0], a[:, 1] * b[:, 1]), axis=1
        )
        # Equal weights where nothing bends at a cost.
        weight = np.maximum(self.bend, 1e-12 * max(float(self.bend.max(initial=0.0)), 1e-300))
        self.weighted = self.row * weight[self.hinge][:, None]
        matrix = np.zeros((count, 3, 3))
        for i in range(3):
            for j in range(3):
                matrix[:, i, j] = np.bincount(
                    self.vertex, self.weighted[:, i] * self.row[:, j], minlength=count
                )
        self.solve = np.linalg.pinv(matrix, rcond=1e-3, hermitian=True)
        self.count = count
        self.share = np.maximum(np.bincount(self.hinge, minlength=len(face)), 1)

    def _angles(self, x, normal):
        a, b = normal[self.face[:, 0]], normal[self.face[:, 1]]
        along = _unit(x[self.ends[:, 1]] - x[self.ends[:, 0]])
        return np.arctan2(_dot(_cross(a, b), along), _dot(a, b))

    def frame(self, x):
        """``(wrong, all)``: the energy of the shape *x* the mesh cannot be
        right about, per triangle, and the whole elastic energy."""
        tri = self.tri
        d = np.stack((x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), axis=2)
        f = d @ self.inverse
        values, _ = _eigen(np.einsum("fki,fkj->fij", f, f))
        strain = np.sqrt(np.maximum(values, 0.0)) - 1.0
        wrong = self.stretch * (np.minimum(strain, 0.0) ** 2).sum(axis=1)
        total = float((self.stretch * (strain**2).sum(axis=1)).sum())
        if not len(self.face):
            return wrong, total
        turn = self._angles(x, _normals(x, tri)) - self.rest_angle
        turn = (turn + np.pi) % (2.0 * np.pi) - np.pi
        s = np.stack([
            np.bincount(self.vertex, self.weighted[:, k] * turn[self.hinge], minlength=self.count)
            for k in range(3)
        ], axis=1)
        s = np.einsum("nij,nj->ni", self.solve, s)
        smooth = np.bincount(
            self.hinge, (s[self.vertex] * self.row).sum(axis=1), minlength=len(turn)
        ) / self.share
        half = 0.5 * self.bend * (turn - smooth) ** 2
        for k in range(2):
            wrong = wrong + np.bincount(self.face[:, k], half, minlength=len(tri))
        return wrong, total + float((self.bend * turn**2).sum())


@dataclass
class Energy:
    """What :func:`measure` found in a run, the mean over its frames.

    Attributes:
        wrong: ``(m,)`` the elastic energy the mesh cannot be right about, in
            each triangle.
        total: The whole elastic energy.
        need: ``(m,)`` what the run asks for, spread around. A triangle of area
            ``A`` is expected to hold ``need * A**2`` of such energy.
    """

    wrong: np.ndarray
    total: float
    need: np.ndarray

    @property
    def share(self) -> float:
        """The part of the elastic energy the mesh cannot be right about."""
        return float(self.wrong.sum() / self.total) if self.total > 0.0 else 0.0


def _checked(rest, tri):
    rest = np.asarray(rest, dtype=np.float64)
    tri = np.asarray(tri, dtype=np.int64)
    if rest.ndim != 2 or rest.shape[1] != 3 or tri.ndim != 2 or tri.shape[1] != 3:
        raise ValueError(
            f"expected vertices (n, 3) and triangles (m, 3), got {rest.shape} and {tri.shape}"
        )
    if not len(tri):
        raise ValueError("a mesh without triangles cannot be refined")
    if tri.min() < 0 or tri.max() >= len(rest):
        raise ValueError("a triangle names a vertex the mesh does not have")
    if not np.isfinite(rest).all():
        raise ValueError("a vertex of the undeformed shape is not finite")
    x = rest[tri]
    area = np.linalg.norm(_cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    if (area <= 0.0).any():
        raise ValueError(
            f"triangle {int(np.argmin(area))} has no area in the undeformed shape"
        )
    return rest, tri


def _spread_out(rest, tri, area, density, distance):
    """A value per triangle, diffused over *distance* (one implicit step)."""
    count = len(rest)
    third = np.repeat(area / 3.0, 3)
    mass = np.maximum(np.bincount(tri.ravel(), third, minlength=count), 1e-300)
    b = np.bincount(tri.ravel(), third * np.repeat(density, 3), minlength=count)
    x = rest[tri]
    i, j, w = [], [], []
    for k in range(3):
        p, q = x[:, (k + 1) % 3] - x[:, k], x[:, (k + 2) % 3] - x[:, k]
        # An obtuse angle would let a value overshoot.
        cot = np.maximum(_dot(p, q) / (2.0 * area), 0.0)
        i.append(tri[:, (k + 1) % 3])
        j.append(tri[:, (k + 2) % 3])
        w.append(0.25 * cot * distance**2)
    i, j, w = np.concatenate(i), np.concatenate(j), np.concatenate(w)
    diagonal = mass + np.bincount(i, w, minlength=count) + np.bincount(j, w, minlength=count)

    def times(u):
        return (
            diagonal * u
            - np.bincount(i, w * u[j], minlength=count)
            - np.bincount(j, w * u[i], minlength=count)
        )

    u = b / mass
    r = b - times(u)
    z = r / diagonal
    p, rz = z.copy(), float(r @ z)
    stop = 1e-12 * float(b @ (b / diagonal))
    for _ in range(500):
        if rz <= stop:
            break
        ap = times(p)
        step = rz / float(p @ ap)
        u, r = u + step * p, r - step * ap
        z = r / diagonal
        before, rz = rz, float(r @ z)
        p = z + rz / before * p
    return np.maximum(u, 0.0)[tri].mean(axis=1)


def _per_triangle(value, count, what):
    value = np.broadcast_to(np.asarray(value, dtype=np.float64), count)
    if not (np.isfinite(value) & (value >= 0.0)).all():
        raise ValueError(f"the {what} must be finite and not negative")
    return value


def measure(rest, tri, frames, young=1000.0, bend=1.0, density=1.0, side=None) -> Energy:
    """Find the elastic energy of a run that its mesh cannot be right about.

    Args:
        rest: ``(n, 3)`` the undeformed cloth.
        tri: ``(m, 3)`` its triangles.
        frames: An iterable of ``(n, 3)`` arrays, the simulated shapes.
        young: ``young-mod``, one or one a triangle.
        bend: ``bend``, likewise.
        density: ``density``, likewise.
        side: The side of the piece of cloth, one or one a triangle, that says
            how far a demand is spread. None takes the root of the whole area.
    """
    rest, tri = _checked(rest, tri)
    young, bend, density = (
        _per_triangle(v, len(tri), name)
        for v, name in ((young, "stiffness"), (bend, "bending stiffness"), (density, "density"))
    )
    elastic = _Elastic(rest, tri, young, bend, density)
    area = elastic.area
    side = _per_triangle(np.sqrt(area.sum()) if side is None else side, len(tri), "side")
    wrong, total, taken = np.zeros(len(tri)), 0.0, 0
    for k, x in enumerate(frames):
        x = np.asarray(x, dtype=np.float64)
        if x.shape != rest.shape:
            raise ValueError(f"frame {k} has the shape {x.shape}, the mesh {rest.shape}")
        if not np.isfinite(x).all():
            raise ValueError(f"frame {k} holds a vertex that is not finite")
        w, t = elastic.frame(x)
        wrong, total, taken = wrong + w, total + t, taken + 1
    if not taken:
        raise ValueError("there is no frame to measure")
    wrong, total = wrong / taken, total / taken
    per_area = wrong / area
    per_area = np.where(per_area > 0.5 * young * density * _LEAST_STRAIN**2, per_area, 0.0)
    need = _spread_out(rest, tri, area, per_area / area, _SPREAD * side)
    return Energy(wrong=wrong, total=total, need=need)


@dataclass
class Refined:
    """A refined mesh and where everything in it came from.

    Attributes:
        tri: ``(m', 3)`` the triangles. Vertices below ``source_count`` are
            those of the source, in place.
        source_count: How many vertices the source has.
        parent: ``(n', 3)`` the source vertices each vertex lies between.
        weight: ``(n', 3)`` how much it takes of each; a row sums to 1.
        corner_face: ``(m', 3)`` the source triangle each corner is read from.
        corner_weight: ``(m', 3, 3)`` its weights over that triangle's corners.
        edge: ``(k, 2)`` the edges that lie on an edge of the source.
        edge_source: ``(k, 2)`` that source edge, as a sorted vertex pair.
        link: ``(l, 2, 2)`` the pairs of edges held together, as given and
            divided with the edges they name.
    """

    tri: np.ndarray
    source_count: int
    parent: np.ndarray
    weight: np.ndarray
    corner_face: np.ndarray
    corner_weight: np.ndarray
    edge: np.ndarray
    edge_source: np.ndarray
    link: np.ndarray

    @property
    def added(self) -> int:
        """How many vertices were added."""
        return len(self.parent) - self.source_count

    @property
    def face_source(self) -> np.ndarray:
        """The source triangle each triangle takes its settings from."""
        return self.corner_face[:, 0]

    def part(self, vertex, face):
        """``(refined, number)`` of one piece of a mesh of several: the piece
        as a mesh of its own, and the number each vertex has in it, -1 for one
        of another piece. *vertex* and *face* are the ranges ``(start, stop)``
        the piece has in the source. The links, which may join pieces, stay
        with the whole."""
        start, stop = vertex
        inside = (self.parent[:, 0] >= start) & (self.parent[:, 0] < stop)
        number = np.where(inside, np.cumsum(inside) - 1, -1)
        mine = (self.corner_face[:, 0] >= face[0]) & (self.corner_face[:, 0] < face[1])
        on = inside[self.edge[:, 0]]
        return Refined(
            tri=number[self.tri[mine]],
            source_count=stop - start,
            parent=self.parent[inside] - start,
            weight=self.weight[inside],
            corner_face=self.corner_face[mine] - face[0],
            corner_weight=self.corner_weight[mine],
            edge=number[self.edge[on]],
            edge_source=self.edge_source[on] - start,
            link=np.zeros((0, 2, 2), dtype=np.int64),
        ), number

    def on_vertices(self, values) -> np.ndarray:
        """Values held on the source vertices, for every vertex. Those of the
        source come back as they were."""
        values = np.asarray(values)
        kind = values.dtype if values.dtype.kind == "f" else np.float64
        new = np.einsum(
            "nk,nk...->n...",
            self.weight[self.source_count:],
            values[self.parent[self.source_count:]].astype(np.float64),
        )
        return np.concatenate((values.astype(kind), new.astype(kind)))

    def on_corners(self, values) -> np.ndarray:
        """Values held on the corners of the source triangles, ``(m, 3, ...)``,
        for every corner."""
        values = np.asarray(values)
        kind = values.dtype if values.dtype.kind == "f" else np.float64
        return np.einsum(
            "fck,fck...->fc...",
            self.corner_weight,
            values[self.corner_face].astype(np.float64),
        ).astype(kind)

    def wholly_among(self, chosen) -> np.ndarray:
        """Which vertices lie wholly among the *chosen* source vertices: an
        added vertex does when every vertex it lies between is one."""
        chosen = np.asarray(chosen, dtype=bool)
        return (chosen[self.parent] | (self.weight == 0.0)).all(axis=1)

    def split_edges(self, pairs):
        """``(edges, row)``: the edges now lying on the source edges *pairs*,
        each in the direction its pair is given, and the pair each is of."""
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        if not len(pairs):
            return np.zeros((0, 2), dtype=np.int64), np.zeros(0, dtype=np.int64)
        count = self.source_count
        keys = pairs.min(axis=1) * count + pairs.max(axis=1)
        order = np.argsort(keys, kind="stable")
        have = self.edge_source[:, 0] * count + self.edge_source[:, 1]
        low = np.searchsorted(keys[order], have, "left")
        high = np.searchsorted(keys[order], have, "right")
        piece = np.repeat(np.arange(len(have)), high - low)
        start = np.repeat(low, high - low)
        run = np.arange(len(piece)) - np.repeat(np.cumsum(high - low) - (high - low), high - low)
        row = order[start + run]
        edges = self.edge[piece]
        # How far each end is along its pair decides the direction.
        end = pairs[row, 1]
        far = np.where(self.parent[edges] == end[:, None, None], self.weight[edges], 0.0).sum(axis=2)
        edges = np.where((far[:, 0] > far[:, 1])[:, None], edges[:, ::-1], edges)
        order = np.lexsort((far.min(axis=1), row))
        return edges[order], row[order]


@dataclass
class Evidence:
    """What a run asked for, told on the source mesh, so that it outlives the
    mesh it was measured on.

    Attributes:
        face: ``(k,)`` the source triangle of each sample.
        weight: ``(k, 3)`` where it lies in it.
        area: ``(k,)`` the area it stands for.
        need: ``(k,)`` ``Energy.need`` there.
    """

    face: np.ndarray
    weight: np.ndarray
    area: np.ndarray
    need: np.ndarray


def evidence(rest, tri, energy: Energy, mesh: Refined | None = None) -> Evidence:
    """*energy*, measured on the mesh *rest*, *tri*, told on the source: that
    *mesh* was refined from, or, without one, on *tri* itself."""
    x = np.asarray(rest, dtype=np.float64)[np.asarray(tri, dtype=np.int64)]
    area = 0.5 * np.linalg.norm(_cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
    if mesh is None:
        face, weight = np.arange(len(area)), np.full((len(area), 3), 1.0 / 3.0)
    else:
        face, weight = mesh.face_source, mesh.corner_weight.mean(axis=1)
    return Evidence(face=face, weight=weight, area=area, need=energy.need)


def _side_of(p, q, at):
    """On which side of the lines from *p* to *q* the points *at* lie, all
    given by their weights over one triangle."""
    d, e = q - p, at - p
    return d[:, 0] * e[:, 1] - d[:, 1] * e[:, 0]


def _segment_gap(p, q, r, s):
    """Squared distance between the segments p-q and r-s."""
    d, e, f = q - p, s - r, p - r
    a, b, c = _dot(d, d), _dot(d, e), _dot(e, e)
    g, h = _dot(d, f), _dot(e, f)
    a, c = np.maximum(a, 1e-300), np.maximum(c, 1e-300)
    det = a * c - b * b
    u = np.where(det > 1e-12 * a * c, (b * h - c * g) / np.where(det > 0.0, det, 1.0), 0.0)
    v = (b * np.clip(u, 0.0, 1.0) + h) / c
    v = np.clip(v, 0.0, 1.0)
    u = np.clip((b * v - g) / a, 0.0, 1.0)
    gap = f + u[:, None] * d - v[:, None] * e
    return _dot(gap, gap)


def _triangle_gap(a, b):
    """Squared distance between triangles, ``(k, 3, 3)`` each, that do not
    cross."""
    best = np.full(len(a), np.inf)
    for i in range(3):
        for j in range(3):
            best = np.minimum(best, _segment_gap(a[:, i], a[:, i - 1], b[:, j], b[:, j - 1]))
    for s, t in ((a, b), (b, a)):
        x, y = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        normal = _cross(x, y)
        size = np.maximum(_dot(normal, normal), 1e-300)
        for i in range(3):
            to = s[:, i] - t[:, 0]
            v, w = _dot(_cross(to, y), normal), _dot(_cross(x, to), normal)
            over = (v >= 0.0) & (w >= 0.0) & (v + w <= size)
            best = np.where(over, np.minimum(best, _dot(to, normal) ** 2 / size), best)
    return best


def _spread(low, high):
    """``(row, item)``: every item of the ranges ``low[row]:high[row]``."""
    many = high - low
    row = np.repeat(np.arange(len(low)), many)
    return row, low[row] + np.arange(len(row)) - np.repeat(np.cumsum(many) - many, many)


class _Room:
    """Whether the triangles have room in the shape the next run starts in.

    A run is refused when two triangles that share no vertex are closer than
    their contact offsets. Cutting leaves the surface where it is, so only the
    parts of triangles that do share one in the source mesh, as at a fold or a
    weld, can come to that."""

    # Rounding on the way to the solver must not bring a pair below.
    _MARGIN = 1.01

    def __init__(self, start, offset, tri):
        self.start, self.offset = start, offset[tri].max(axis=1) * self._MARGIN
        self.same = 1e-3 * float(offset[offset > 0.0].min())
        # Vertices at one place, as those of a weld are, count as one.
        along = start @ (0.5377, 0.6180, 0.5735)
        order = np.argsort(along, kind="stable")
        ranked = along[order]
        a, b = _spread(np.searchsorted(ranked, along - self.same), np.searchsorted(ranked, along + self.same, "right"))
        b = order[b]
        near = _dot(start[a] - start[b], start[a] - start[b]) <= self.same**2
        a, b = a[near], b[near]
        # The faces that have a vertex in common, each with itself too.
        corner = np.argsort(tri.ravel(), kind="stable")
        ends = np.cumsum(np.bincount(tri.ravel(), minlength=len(start)))
        starts = np.concatenate(([0], ends[:-1]))
        row, one = _spread(starts[a], ends[a])
        pick, two = _spread(starts[b[row]], ends[b[row]])
        keys = np.unique(corner[one[pick]] // 3 * len(tri) + corner[two] // 3)
        self.face, self.beside = keys // len(tri), keys % len(tri)
        self.first = np.searchsorted(self.face, np.arange(len(tri) + 1))

    def crowded(self, tri, face, parent, weight, changed):
        """The pairs of triangles too close, one of each among *changed*."""
        x = np.einsum("nk,nki->ni", weight, self.start[parent])[tri]
        low, high = x.min(axis=1), x.max(axis=1)
        order = np.argsort(face, kind="stable")
        first = np.searchsorted(face[order], np.arange(len(self.offset) + 1))
        flow = np.minimum.reduceat(low[order], first[:-1])
        fhigh = np.maximum.reduceat(high[order], first[:-1])
        found = [np.zeros((0, 2), dtype=np.int64)]
        for part in np.array_split(changed, len(changed) // 4000 + 1):
            row, at = _spread(self.first[face[part]], self.first[face[part] + 1])
            i, g = part[row], self.beside[at]
            reach = (self.offset[face[i]] + self.offset[g])[:, None]
            near = ((low[i] <= fhigh[g] + reach) & (flow[g] <= high[i] + reach)).all(axis=1)
            i, g = i[near], g[near]
            row, at = _spread(first[g], first[g + 1])
            i, j = i[row], order[at]
            need = self.offset[face[i]] + self.offset[face[j]]
            near = (i != j) & (need > 0.0)
            near &= ((low[i] <= high[j] + need[:, None]) & (low[j] <= high[i] + need[:, None])).all(axis=1)
            i, j, need = i[near], j[near], need[near]
            apart = x[i][:, :, None] - x[j][:, None]
            free = (np.einsum("nabk,nabk->nab", apart, apart) > self.same**2).all(axis=(1, 2))
            i, j, need = i[free], j[free], need[free]
            close = _triangle_gap(x[i], x[j]) < need**2
            found.append(np.stack((i[close], j[close]), axis=1))
        return np.concatenate(found)


class _CutMesh:
    """The mesh while it is cut."""

    def __init__(self, rest, tri, samples, link, fixed, min_edge):
        self.source, self.source_count = tri, len(rest)
        self.rest, self.tri = rest, tri.copy()
        self.min_edge = min_edge
        self.parent = np.repeat(np.arange(len(rest))[:, None], 3, axis=1)
        self.weight = np.tile([1.0, 0.0, 0.0], (len(rest), 1))
        self.face = np.arange(len(tri))
        self.corner_weight = np.tile(np.eye(3), (len(tri), 1, 1))
        self.edge, _ = edge_table(tri)
        self.edge_source = self.edge.copy()
        self.link, self.fixed = link, fixed
        # Edges there is no room to cut.
        self.barred = np.zeros((0, 2), dtype=np.int64)
        # The samples: the triangle each lies in, where, and what it says.
        self.at = np.concatenate([e.face for e in samples])
        self.where = np.concatenate([e.weight for e in samples])
        self.covers = np.concatenate([
            e.area * _FADE ** (len(samples) - 1 - k) for k, e in enumerate(samples)
        ])
        need = []
        for e in samples:
            # Runs of different meshes are compared by where they ask, not by
            # how much.
            level = float((e.area * np.sqrt(e.need)).sum() / e.area.sum()) ** 2
            need.append(e.need / level if level > 0.0 else e.need)
        self.says = np.concatenate(need)
        self.area = self._area(self.tri)
        self.need = np.zeros(len(tri))
        self._ask(np.arange(len(tri)))

    def step(self, most, room) -> bool:
        """One round of cuts, without those that would leave triangles too
        close to each other where *room* says how the next run starts."""
        while True:
            count, faces = len(self.rest), len(self.tri)
            kept = dict(vars(self))
            # What a round changes in place.
            for name in ("at", "tri", "corner_weight", "need", "area"):
                kept[name] = kept[name].copy()
            if not self.cut(most):
                return False
            self.shape()
            if room is None:
                return True
            changed = np.flatnonzero((self.tri[:faces] != kept["tri"]).any(axis=1))
            changed = np.concatenate((changed, np.arange(faces, len(self.tri))))
            pairs = room.crowded(self.tri, self.face, self.parent, self.weight, changed)
            if not len(pairs):
                return True
            new = self.tri[pairs].reshape(len(pairs), 6)
            # Exchanged diagonals can leave no new vertex in a pair: then every
            # cut in its two source triangles is undone.
            bare = np.isin(self.face, self.face[pairs[(new < count).all(axis=1)]])
            new = np.unique(np.concatenate((new.ravel(), self.tri[bare].ravel())))
            stay = self.halved[new[new >= count] - count]
            assert len(stay), "triangles are too close that no cut made"
            vars(self).update(kept)
            self.barred = np.concatenate((self.barred, stay))

    def _area(self, tri):
        x = self.rest[tri]
        return 0.5 * np.linalg.norm(_cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)

    def _ask(self, changed):
        """Take the mean of the samples in each of the *changed* triangles, and
        what it had where there are few."""
        covers = np.bincount(self.at, self.covers, minlength=len(self.tri))[changed]
        says = np.bincount(self.at, self.covers * self.says, minlength=len(self.tri))[changed]
        own = _INHERIT * self.area[changed]
        self.need[changed] = (says + own * self.need[changed]) / (covers + own)

    def cut(self, most) -> bool:
        """Halve the triangles expected to hold the most wrong energy, and
        those that have to be before them, as far as *most* triangles allow."""
        edges, of = edge_table(self.tri)
        length = np.linalg.norm(self.rest[edges[:, 1]] - self.rest[edges[:, 0]], axis=1)
        held = length <= _CUT_OVER * self.min_edge[edges].max(axis=1)
        if len(self.fixed):
            held[_edge_ids(edges, self.fixed)] = True
        if len(self.barred):
            held[_edge_ids(edges, self.barred)] = True
        # Linked edges are cut together or not at all: one name for each set.
        name = np.arange(len(edges))
        if len(self.link):
            a, b = _edge_ids(edges, self.link[:, 0]), _edge_ids(edges, self.link[:, 1])
            while True:
                low = np.minimum(name[a], name[b])
                before = name.copy()
                np.minimum.at(name, a, low)
                np.minimum.at(name, b, low)
                if (name == before).all():
                    break
            longest, whole = np.zeros(len(edges)), np.zeros(len(edges), dtype=bool)
            np.maximum.at(longest, name, length)
            np.logical_or.at(whole, name, held)
            # A set with two sides in one triangle cannot be cut at once.
            side = np.sort(name[of], axis=1)
            whole[side[:, 1:][side[:, 1:] == side[:, :-1]]] = True
            length, held = longest[name], whole[name]
        # The longest edge of each triangle that may be cut; equal ones in one
        # order everywhere, so that waiting for one another ends.
        rank = np.empty(len(edges), dtype=np.int64)
        rank[np.lexsort((-name, np.round(length / length.max(), 9)))] = np.arange(len(edges))
        top = np.full(len(edges), -1, dtype=np.int64)
        np.maximum.at(top, name, rank)
        rank = top[name]
        # A triangle whose longest edge is held stays whole: cut across the
        # others again and again it would go flat against that edge, and thin
        # triangles are stiff.
        longest = name[of[np.arange(len(of)), np.argmax(rank[of], axis=1)]]
        while True:
            more = held.copy()
            more[name[of[held[longest]]]] = True
            more = more[name]
            if (more == held).all():
                break
            held = more
        rank = np.where(held, -1, rank)
        best = np.argmax(rank[of], axis=1)
        mine = of[np.arange(len(of)), best]
        may = rank[mine] >= 0
        mine = name[mine]

        expected = np.where(may, self.need * self.area**2, 0.0)
        largest = float(expected.max(initial=0.0))
        if not largest > 0.0:
            return False
        marked = expected > 0.25 * largest
        want = np.zeros(len(edges))
        while True:
            # A triangle cut across another edge than its longest goes thin, so
            # it is cut across that one first.
            wanted = np.zeros(len(edges), dtype=bool)
            wanted[mine[marked]] = True
            more = marked | (wanted[name[of]].any(axis=1) & may)
            if (more == marked).all():
                break
            marked = more
        blocked = np.zeros(len(edges), dtype=bool)
        other = name[of] != mine[:, None]
        blocked[name[of][other]] = True
        chosen = wanted & ~blocked
        cost = np.bincount(name[of].ravel(), minlength=len(edges))
        np.maximum.at(want, mine, expected)
        sets = np.flatnonzero(chosen)
        sets = sets[np.argsort(-want[sets], kind="stable")]
        sets = sets[np.cumsum(cost[sets]) <= most - len(self.tri)]
        if not len(sets):
            return False
        chosen = np.zeros(len(edges), dtype=bool)
        chosen[sets] = True
        self._halve(edges, of, chosen[name])
        return True

    def _halve(self, edges, of, chosen):
        new = np.full(len(edges), -1, dtype=np.int64)
        new[chosen] = len(self.rest) + np.arange(int(chosen.sum()))
        self.halved = edges[chosen]

        def halves(pairs):
            """The new vertex on each of *pairs*, -1 where it stays whole."""
            return new[_edge_ids(edges, pairs)]

        middle = halves(self.edge)
        cut, whole = middle >= 0, middle < 0
        self.edge, self.edge_source = (
            np.concatenate((
                self.edge[whole],
                np.stack((self.edge[cut, 0], middle[cut]), axis=1),
                np.stack((middle[cut], self.edge[cut, 1]), axis=1),
            )),
            np.concatenate((self.edge_source[whole], self.edge_source[cut], self.edge_source[cut])),
        )
        if len(self.link):
            a, b = halves(self.link[:, 0]), halves(self.link[:, 1])
            cut = a >= 0
            middle = np.stack((a, b), axis=1)[cut]
            old = self.link[cut]
            self.link = np.concatenate((
                self.link[~cut],
                np.stack((old[:, :, 0], middle), axis=2),
                np.stack((middle, old[:, :, 1]), axis=2),
            ))

        at, side = np.nonzero(chosen[of])
        turn = (side[:, None] + np.arange(3)) % 3
        t = np.take_along_axis(self.tri[at], turn, axis=1)
        weight = np.take_along_axis(self.corner_weight[at], turn[:, :, None], axis=1)
        middle = new[of[at, side]]
        between = 0.5 * (weight[:, 0] + weight[:, 1])

        # The new vertices, read from any one triangle beside them.
        count, total = len(self.rest), int(chosen.sum())
        pick = np.zeros(total, dtype=np.int64)
        pick[middle - count] = np.arange(len(middle))
        parent, share = self.source[self.face[at[pick]]], between[pick]
        self.parent = np.concatenate((self.parent, parent))
        self.weight = np.concatenate((self.weight, share))
        self.rest = np.concatenate((
            self.rest, np.einsum("nk,nki->ni", share, self.rest[parent])
        ))
        self.min_edge = np.concatenate((
            self.min_edge, (share * self.min_edge[parent]).sum(axis=1)
        ))

        # a-b-c with m between a and b: a-m-c stays in place, m-b-c is added.
        first = len(self.tri)
        row = np.full(first, -1, dtype=np.int64)
        row[at] = np.arange(len(at))
        r = row[self.at]
        inside = np.flatnonzero(r >= 0)
        r = r[inside]
        beyond = _side_of(between[r], weight[r, 2], self.where[inside]) < 0.0
        self.at[inside[beyond]] = first + r[beyond]
        self.tri[at] = np.stack((t[:, 0], middle, t[:, 2]), axis=1)
        self.corner_weight[at] = np.stack((weight[:, 0], between, weight[:, 2]), axis=1)
        self.tri = np.concatenate((self.tri, np.stack((middle, t[:, 1], t[:, 2]), axis=1)))
        self.corner_weight = np.concatenate((
            self.corner_weight, np.stack((between, weight[:, 1], weight[:, 2]), axis=1)
        ))
        self.face = np.concatenate((self.face, self.face[at]))
        self.need = np.concatenate((self.need, self.need[at]))
        changed = np.concatenate((at, np.arange(first, len(self.tri))))
        self.area = np.concatenate((self.area, np.zeros(len(at))))
        self.area[changed] = self._area(self.tri[changed])
        self._ask(changed)

    def shape(self):
        """Exchange the diagonal of two triangles in one source triangle where
        their opposite angles are over 180 degrees together (Delaunay)."""
        for _ in range(_MAX_ROUNDS):
            edges, of = edge_table(self.tri)
            _, face, side = _two_sided(edges, of)
            f, g = face.T
            i = self.tri[f, side[:, 0]]
            j = self.tri[f, (side[:, 0] + 1) % 3]
            k = self.tri[f, (side[:, 0] + 2) % 3]
            o = self.tri[g, (side[:, 1] + 2) % 3]
            x = self.rest
            p, q, r, s = x[i] - x[k], x[j] - x[k], x[i] - x[o], x[j] - x[o]
            sine = np.linalg.norm(_cross(p, q), axis=1), np.linalg.norm(_cross(r, s), axis=1)
            wrong = sine[0] * _dot(r, s) + _dot(p, q) * sine[1]
            size = np.sqrt(_dot(p, p) * _dot(q, q) * _dot(r, r) * _dot(s, s))
            swap = np.flatnonzero((self.face[f] == self.face[g]) & (wrong < -1e-6 * size))
            if not len(swap):
                return
            # One exchange a triangle: the first asked for in both.
            first = np.full(len(self.tri), len(face), dtype=np.int64)
            np.minimum.at(first, face[swap].ravel(), np.repeat(swap, 2))
            swap = swap[(first[face[swap]] == swap[:, None]).all(axis=1)]
            f, g = f[swap], g[swap]
            a, b = side[swap].T
            corner = ((f, a), (f, (a + 1) % 3), (f, (a + 2) % 3), (g, (b + 2) % 3))  # i, j, k, o
            tri = [self.tri[c] for c in corner]
            weight = [self.corner_weight[c] for c in corner]
            for into, order in ((f, (0, 3, 2)), (g, (3, 1, 2))):
                self.tri[into] = np.stack([tri[c] for c in order], axis=1)
                self.corner_weight[into] = np.stack([weight[c] for c in order], axis=1)
            # The samples of both, on either side of the new diagonal.
            row = np.full(len(self.tri), -1, dtype=np.int64)
            row[f] = row[g] = np.arange(len(f))
            r = row[self.at]
            inside = np.flatnonzero(r >= 0)
            r = r[inside]
            beyond = _side_of(weight[3][r], weight[2][r], self.where[inside]) < 0.0
            self.at[inside] = np.where(beyond, g[r], f[r])
            both = np.concatenate((f, g))
            mean = 0.5 * (self.need[f] + self.need[g])
            self.need[f] = self.need[g] = mean
            self.area[both] = self._area(self.tri[both])
            self._ask(both)


def refine(
    rest,
    tri,
    runs,
    max_triangles: int,
    link=None,
    fixed=None,
    min_edge=0.0,
    start=None,
    offset=0.0,
) -> Refined:
    """Divide the source mesh where *runs* were not resolved.

    Args:
        rest: ``(n, 3)`` the undeformed source mesh.
        tri: ``(m, 3)`` its triangles.
        runs: The :func:`evidence` of the runs so far, the last one last.
        max_triangles: The most triangles to end with. All are used, unless
            nothing asks for them or *min_edge* is reached.
        link: ``(l, 2, 2)`` pairs of edges ``((a, b), (c, d))`` that are cut
            together, ``a`` with ``c`` and ``b`` with ``d``, as the two sides
            of a seam are.
        fixed: ``(k, 2)`` edges that must not be cut.
        min_edge: The shortest edge to aim for: one number, or one a vertex.
        start: ``(n, 3)`` the source mesh as the next run starts, *rest* by
            default.
        offset: The contact offset, one number or one a vertex. No cut is made
            that would leave two triangles without a common vertex closer than
            their offsets in *start*; the triangles go elsewhere.
    """
    rest, tri = _checked(rest, tri)
    runs = list(runs)
    if not runs:
        raise ValueError("there is no run to refine by")
    for run in runs:
        if len(run.face) and int(run.face.max()) >= len(tri):
            raise ValueError("a run was measured on another source mesh")
    if max_triangles < len(tri):
        raise ValueError(
            f"at most {max_triangles} triangles were allowed and the mesh has {len(tri)}"
        )
    min_edge = np.broadcast_to(np.asarray(min_edge, dtype=np.float64), len(rest))
    if not (np.isfinite(min_edge) & (min_edge >= 0.0)).all():
        raise ValueError("the shortest edge must be finite and not negative")
    start = rest if start is None else np.asarray(start, dtype=np.float64)
    if start.shape != rest.shape or not np.isfinite(start).all():
        raise ValueError("the start must have a finite place for every vertex")
    offset = np.broadcast_to(np.asarray(offset, dtype=np.float64), len(rest))
    if not (np.isfinite(offset) & (offset >= 0.0)).all():
        raise ValueError("the contact offset must be finite and not negative")
    edges, _ = edge_table(tri)

    def rows(pairs, shape, what):
        pairs = np.asarray(() if pairs is None else pairs, dtype=np.int64).reshape(shape)
        if len(pairs) and (_edge_ids(edges, pairs) < 0).any():
            bad = pairs.reshape(-1, 2)[int(np.argmin(_edge_ids(edges, pairs)))]
            raise ValueError(f"{what} names {bad.tolist()}, which is no edge of the mesh")
        return pairs

    mesh = _CutMesh(
        rest, tri, runs, rows(link, (-1, 2, 2), "link"), rows(fixed, (-1, 2), "fixed"), min_edge
    )
    room = _Room(start, offset, tri) if offset.any() else None
    while mesh.step(max_triangles, room):
        pass
    order = np.lexsort((mesh.edge.max(axis=1), mesh.edge.min(axis=1)))
    return Refined(
        tri=mesh.tri,
        source_count=len(rest),
        parent=mesh.parent,
        weight=mesh.weight,
        corner_face=np.repeat(mesh.face[:, None], 3, axis=1),
        corner_weight=mesh.corner_weight,
        edge=np.sort(mesh.edge, axis=1)[order],
        edge_source=mesh.edge_source[order],
        link=mesh.link,
    )


class Seam:
    """The rows of one set of stitches, in the numbering of the joined mesh.

    A row from a vertex to a vertex, where the next one along the edges of both
    sides is one too, makes a pair of edges that are cut together, and each new
    pair of vertices is stitched as the rows beside it are. Where the other side
    is no such edge, the stitched edge stays whole."""

    def __init__(self, ind, w, edges):
        ind, w = np.asarray(ind, dtype=np.int64), np.asarray(w, dtype=np.float64)
        a, b = self._vertex(ind[:, :-3], w[:, :-3]), self._vertex(ind[:, -3:], w[:, -3:])
        self.pairs = np.stack((a, b), axis=1)
        plain = (self.pairs >= 0).all(axis=1)
        rows = np.flatnonzero(plain)
        count = int(edges.max()) + 1

        # Every edge whose two ends are held by this set.
        held = np.zeros(count, dtype=bool)
        held[ind[w != 0.0]] = True
        stitched = edges[held[edges].all(axis=1)]

        # The rows at each vertex of side a, met along an edge on both sides.
        order = rows[np.argsort(self.pairs[rows, 0], kind="stable")]
        at = self.pairs[order, 0]
        found = []
        for this, that in (stitched.T, stitched.T[::-1]):
            low, high = np.searchsorted(at, this, "left"), np.searchsorted(at, this, "right")
            low2, high2 = np.searchsorted(at, that, "left"), np.searchsorted(at, that, "right")
            for e in np.flatnonzero((high > low) & (high2 > low2)):
                for r in order[low[e]:high[e]]:
                    for q in order[low2[e]:high2[e]]:
                        if r < q:
                            found.append((r, q))
        found = np.unique(np.asarray(found, dtype=np.int64).reshape(-1, 2), axis=0)
        across = self.pairs[found][:, :, 1]
        found = found[_edge_ids(edges, across) >= 0]
        self.rows = found
        # ((a, b), (c, d)): a edge of one side, and its partner of the other.
        self.link = self.pairs[found].transpose(0, 2, 1).reshape(-1, 2, 2)
        linked = _edge_ids(stitched, self.link.reshape(-1, 2)) if len(stitched) else ()
        whole = np.ones(len(stitched), dtype=bool)
        whole[np.asarray(linked, dtype=np.int64)] = False
        self.fixed = np.concatenate((stitched[whole], self._tips(rows, edges, held)))

    def _tips(self, rows, edges, held):
        """The last edge on either side of a dart whose tip has no stitch. Cut
        on one side alone they would leave a hole, so they stay whole."""
        ends = rows[np.bincount(self.rows.ravel(), minlength=len(self.pairs))[rows] < 2]
        near = np.concatenate((edges, edges[:, ::-1]))
        near = near[np.argsort(near[:, 0], kind="stable")]
        a, b = self.pairs[ends].T
        low, high = np.searchsorted(near[:, 0], a, "left"), np.searchsorted(near[:, 0], a, "right")
        row = np.repeat(np.arange(len(ends)), high - low)
        step = np.arange(len(row)) - np.repeat(np.cumsum(high - low) - (high - low), high - low)
        tip = near[low[row] + step, 1]
        one, other = np.stack((a[row], tip), axis=1), np.stack((b[row], tip), axis=1)
        found = ~held[tip] & (a[row] != b[row])
        found[found] = _edge_ids(edges, other[found]) >= 0
        return np.sort(np.concatenate((one[found], other[found])), axis=1)

    @staticmethod
    def _vertex(ind, w):
        """The one vertex a side of each row is at, or -1."""
        if ind.shape[1] == 1:
            return ind[:, 0]
        first = np.argmax(np.abs(w), axis=1)
        vertex = ind[np.arange(len(ind)), first]
        return np.where(((w == 0.0) | (ind == vertex[:, None])).all(axis=1), vertex, -1)

    def added(self, mesh: Refined):
        """``(pairs, rows, weight)``: the vertex pairs to stitch besides those
        there are, and the two rows each lies between with its weights."""
        nothing = np.zeros((0, 2), dtype=np.int64)
        if not len(self.link):
            return nothing, nothing, np.zeros((0, 2))
        count = len(mesh.parent)
        near, row = mesh.split_edges(self.link[:, 0])
        far, other = mesh.split_edges(self.link[:, 1])
        assert np.array_equal(row, other), "the two sides of a seam were cut apart"
        pairs = np.stack((near, far), axis=2)[:, 1]
        inner = pairs[:, 0] >= mesh.source_count
        pairs, row = pairs[inner], row[inner]
        _, first = np.unique(pairs[:, 0] * count + pairs[:, 1], return_index=True)
        pairs, row = pairs[first], row[first]
        end = self.link[row, 0, 1]
        at = pairs[:, 0]
        far = np.where(mesh.parent[at] == end[:, None], mesh.weight[at], 0.0).sum(axis=1)
        return pairs, self.rows[row], np.stack((1.0 - far, far), axis=1)
