# File: fluid_tracer.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Points that go with the saved air of a Fluid Simulator, for looking at it.

A tracer goes where the air goes while the air changes (a path line). Between
two saved frames the velocity goes over linearly from one to the other, and
the blocking surfaces move straight at a steady speed. A step is a three-stage
Runge-Kutta step (Ralston) of at most one cell.

A tracer never passes a surface. Every piece of its way is tested against the
moving triangles, and at one it meets it slides along. The velocity is read
from the cells on its own side of a surface alone, and beside a surface that
moves it is read where the air beside it was in either frame.

Given the same frames and settings the tracers are the same, whatever was
looked at before. Solver axes and scene units; no Blender in this module.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import fluid_frame
from .fluid_sheets import Sheets, _dot, _norm, closest, corner_high, corner_low, inside, outward

# Parts of the way between two frames whose places are kept, for the trails.
PARTS = 4
# How far a tracer that slides is held off the surface, in cells.
_GAP = 1e-3
# How far from the objects those released around them start, in cells.
AROUND = 4.0
_SLIDES = 4
MAX_COUNT = 5000

FROM = ("OBJECTS", "SLICE", "BOX")


@dataclass(frozen=True)
class Settings:
    """Where the tracers are released and how long they live."""

    release: str = "OBJECTS"
    count: int = 2000
    life: int = 60                  # frames
    steady: bool = True
    at_frame: int = 0               # of a single release
    # SLICE: (solver axis, position). BOX: a corner and the three edges, 12
    # numbers, solver axes.
    plane: tuple = (1, 0.0)
    box: tuple = ()
    cfl: float = 1.0


@dataclass
class Moment:
    """The tracers at one frame, and on their way to it."""

    frame: int
    place: np.ndarray       # (count, 3) float64, not a number where there is none
    speed: np.ndarray       # (count,) float32
    way: np.ndarray         # (PARTS - 1, count, 3) float32, since the frame before
    held: int = 0           # tracers ended in a pinch so far

    def size(self) -> int:
        return self.place.nbytes + self.speed.nbytes + self.way.nbytes


def _staggered(count: int) -> np.ndarray:
    return (np.random.default_rng([11, count]).permutation(count) + 0.5) / count


def cycles(settings: Settings, first: int, frame: float) -> np.ndarray:
    """Which of its lives each tracer is in at *frame*. In a steady release
    all are there from the *first* frame on and end one after another; before
    and after a single release's life it is -2."""
    s = settings
    if s.steady:
        return np.floor((frame - first) / s.life - _staggered(s.count)).astype(np.int64)
    return np.full(s.count, 0 if s.at_frame <= frame < s.at_frame + s.life else -2)


def born(settings: Settings, first: int, frame: float) -> np.ndarray:
    """The frame the life each tracer is in at *frame* began at."""
    s = settings
    if s.steady:
        return np.maximum(first + (cycles(s, first, frame) + _staggered(s.count)) * s.life, first)
    return np.full(s.count, float(max(s.at_frame, first)))


# ---------------------------------------------------------------------------
# The air
# ---------------------------------------------------------------------------


# The middles of the quarters a block and half of one around it fall into. No
# block that touches it is smaller than one of them.
_PROBES = np.stack(np.meshgrid(*[np.arange(-0.25, 1.5, 0.5)] * 3, indexing="ij"), -1).reshape(-1, 3)


class Air:
    """The velocity of one frame, prepared only in the blocks it is read in."""

    def __init__(self, frame: fluid_frame.SimFrame):
        self.frame = frame
        self.wind = np.asarray(frame.wind, dtype=np.float64)
        self._levels = {}
        for level in np.unique(frame.blocks[:, 3]) if len(frame.blocks) else ():
            rows = np.flatnonzero(frame.blocks[:, 3] == level)
            keys = fluid_frame._pack(frame.blocks[rows, :3])
            order = np.argsort(keys)
            self._levels[int(level)] = keys[order], rows[order]
        self._ready = np.zeros(len(frame.blocks), dtype=bool)
        self._local = np.full(len(frame.blocks), -1, dtype=np.int64)
        self._sampler = None
        self.lower, self.edge = frame.block_lower(), frame.block_size()

    def block(self, points) -> np.ndarray:
        """The block each point is in, or -1."""
        out = np.full(len(points), -1, dtype=np.int64)
        grid = (points - self.frame.origin) / self.frame.cell
        far = ~(np.abs(grid) < 2.0 ** 40).all(axis=1)
        grid[far] = 2.0 ** 40
        for level, (keys, rows) in self._levels.items():
            place = np.floor(grid / (fluid_frame.SIDE << level)).astype(np.int64)
            ok = (np.abs(place) < fluid_frame._BIAS - 2).all(axis=1)
            key = fluid_frame._pack(np.where(ok[:, None], place, 0))
            at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
            hit = ok & (keys[at] == key)
            out[hit] = rows[at[hit]]
        return out

    def _touching(self, rows):
        at = self.lower[rows, None] + _PROBES * self.edge[rows, None, None]
        found = np.unique(self.block(at.reshape(-1, 3)))
        return found[found >= 0]

    def _prepare(self, block):
        """Make the blocks *block* and those around them readable."""
        if self._ready[block].all():
            return
        self._ready[self._touching(np.unique(block[~self._ready[block]]))] = True
        # What is read of a block takes the cells of those that touch it.
        rows = self._touching(np.flatnonzero(self._ready))
        self._local[:] = -1
        self._local[rows] = np.arange(len(rows))
        self._sampler = self.frame.take(rows).sampler("velocity")

    def velocity(self, points, block) -> np.ndarray:
        out = np.tile(self.wind, (len(points), 1))
        m = np.flatnonzero(block >= 0)
        if len(m):
            self._prepare(block[m])
            at = (points[m] - self.lower[block[m]]) / self.edge[block[m], None]
            out[m] = self._sampler._inside(
                self._local[block[m]], np.clip(at, 0.0, 1.0) * fluid_frame.SIDE)
        return out

    def cells(self, points, block):
        """The eight cells each point is read from: ``(middles, velocities,
        weights)``, ``(m, 8, ...)``. After `velocity` of the same points."""
        h = self.edge[block, None] / fluid_frame.SIDE
        p = (points - self.lower[block]) / h + 0.5
        base = np.clip(np.floor(p).astype(np.int64), 0, fluid_frame.SIDE)
        middles = (self.lower[block, None]
                   + (base[:, None] + fluid_frame._CORNERS - 0.5) * h[:, None])
        values = fluid_frame._gather(self._sampler.padded, self._local[block], base)
        return middles, np.moveaxis(values, 0, 1).astype(np.float64), fluid_frame._weights(p - base).T


# ---------------------------------------------------------------------------
# One simulator from frame to frame
# ---------------------------------------------------------------------------


class Tracer:
    """Follows the tracers of one simulator from frame to frame.

    ``read(n)`` gives its air in solver frame *n* and the place of the moving
    vertices of *surfaces* in it. *stop* is asked between steps, and
    :class:`Stopped` raised when it answers true.
    """

    def __init__(self, surfaces, sim: int, settings: Settings, first: int, read, stop=lambda: False):
        self.settings, self.sim, self.first = settings, sim, first
        self._read, self._stop = read, stop
        moving, still = surfaces.of_sim(sim)
        self.used, index = np.unique(moving, return_inverse=True)
        self.moving = index.reshape(-1, 3)
        self.still_points, self.still = surfaces.still_points, still
        self._way = None
        self._at = None
        self._random = {}

    def _draw(self, cycle: int) -> np.ndarray:
        if cycle not in self._random:
            if len(self._random) > 4:
                self._random.clear()
            self._random[cycle] = np.random.default_rng(
                [cycle + 1, self.sim, self.settings.count]).random((self.settings.count, 5))
        return self._random[cycle]

    # -- frames --

    def _load(self, n):
        if self._at is None or self._at[0] != n:
            frame, points = self._read(n)
            points = np.asarray(points, dtype=np.float64).reshape(-1, 3)[self.used]
            self._at = n, Air(frame), points
        return self._at

    def begin(self, n: int) -> Moment:
        """The tracers at the first frame, *n*."""
        count = self.settings.count
        _, air, points = self._load(n)
        place = np.full((count, 3), np.nan)
        self._release(place, None, n, air, points)
        return self._moment(n, place, air, points,
                            np.full((PARTS - 1, count, 3), np.nan, np.float32), 0)

    def advance(self, last: Moment, n: int) -> Moment:
        """The tracers at frame *n*, from *last*, those of the frame before."""
        a, air_a, points_a = self._load(last.frame)
        _, air_b, points_b = self._load(n)
        way = _Way(self, air_a, air_b, points_a, points_b)
        place, held = last.place.copy(), last.held
        kept = np.full((PARTS - 1, len(place), 3), np.nan, np.float32)
        for k in range(PARTS):
            f0, f1 = (a + (n - a) * (k + j) / PARTS for j in (0, 1))
            held += way.go(place, k / PARTS, (k + 1) / PARTS)
            self._release(place, f0, f1, air_b, way.points((k + 1) / PARTS))
            if k < PARTS - 1:
                kept[k] = place
        return self._moment(n, place, air_b, points_b, kept, held)

    def _moment(self, n, place, air, points, way, held):
        speed = np.full(len(place), np.nan, np.float32)
        m = np.flatnonzero(np.isfinite(place[:, 0]))
        if len(m):
            at = _Way(self, air, air, points, points)
            v = at.velocity(place[m], 0.0, at.around(place[m], 0.0, 0.0))
            speed[m] = np.linalg.norm(v, axis=1)
        return Moment(n, place, speed, way, held)

    # -- release --

    def triangles(self, points):
        """All blocking triangles with the moving vertices at *points*."""
        return np.concatenate([points[self.moving], self.still_points[self.still]])

    def _outward(self):
        """`outward` of every blocking triangle, by the first frame, so that a
        trace taken up later has the same."""
        if self._way is None:
            points = np.asarray(self._read(self.first)[1], dtype=np.float64).reshape(-1, 3)[self.used]
            self._way = np.concatenate([outward(points, self.moving),
                                        outward(self.still_points, self.still)])
        return self._way

    def _release(self, place, before, now, air, points):
        """End the lives that are over at frame *now* and begin those that
        came due since *before*, or all at the first frame."""
        cycle = cycles(self.settings, self.first, now)
        old = np.full(len(place), -9) if before is None else cycles(self.settings, self.first, before)
        due = np.flatnonzero(cycle != old)
        if not len(due):
            return
        place[due] = np.nan
        due = due[cycle[due] >= -1]
        box = air.frame.bounds()
        if not len(due) or box is None:
            return
        u = np.empty((len(due), 5))
        for c in np.unique(cycle[due]):
            m = cycle[due] == c
            u[m] = self._draw(int(c))[due[m]]
        tri = self.triangles(points)
        kind = self.settings.release
        if kind == "OBJECTS":
            at = self._around_objects(u, tri, air.frame.cell)
        else:
            if kind == "SLICE":
                corner, edges = self._slice(tri, box)
            else:
                b = np.asarray(self.settings.box, dtype=np.float64).reshape(4, 3)
                corner, edges = b[0], b[1:]
            at = corner + u[:, :3] @ edges
            closed = self._outward()
            m = closed != 0
            at[inside(at, tri[m], closed[m])] = np.nan
        ok = ((at >= box[0]) & (at <= box[1])).all(axis=1)
        place[due[ok]] = at[ok]

    def _slice(self, tri, box):
        """The part of the plane around the objects, as a corner and edges."""
        axis, position = self.settings.plane
        low, high = np.array(box[0]), np.array(box[1])
        if len(tri):
            a = tri[:len(self.moving)] if len(self.moving) else tri
            a_low, a_high = a.min(axis=(0, 1)), a.max(axis=(0, 1))
            more = 0.5 * (a_high - a_low).max()
            low, high = np.maximum(low, a_low - more), np.minimum(high, a_high + more)
        low[axis] = high[axis] = position
        return low, np.diag(high - low)

    def _around_objects(self, u, tri, cell):
        """Places within `AROUND` cells of the objects that move, or of the
        colliders at rest where nothing does; outside of closed ones."""
        n = len(self.moving) or len(self.still)
        if not n:
            return np.full((len(u), 3), np.nan)
        part, way = tri[:n], self._outward()[:n]
        normal = np.cross(part[:, 1] - part[:, 0], part[:, 2] - part[:, 0])
        size = np.linalg.norm(normal, axis=1)
        total = np.cumsum(size)
        t = np.minimum(np.searchsorted(total, u[:, 0] * total[-1], "right"), n - 1)
        r = np.sqrt(u[:, 1])
        w = np.stack([1.0 - r, r * (1.0 - u[:, 2]), r * u[:, 2]], axis=1)
        at = np.einsum("mk,mkc->mc", w, part[t])
        side = np.where(way[t] != 0, way[t], np.where(u[:, 3] < 0.5, -1.0, 1.0))
        off = normal[t] / np.maximum(size[t], 1e-300)[:, None] * side[:, None] * cell
        start, end = at + _GAP * off, at + (_GAP + AROUND * u[:, 4:]) * off
        # Up to half way to whatever else is there.
        zero = np.zeros(len(at))
        share, hit = Sheets(tri, tri, cell).first_crossing(start, end, zero, zero)
        return start + (end - start) * np.where(hit >= 0, 0.5 * share, 1.0)[:, None]


class Stopped(Exception):
    """The trace is not wanted any more."""


class _Near:
    """What a step needs of the surfaces near its tracers."""

    def __init__(self, sheets, p, t, far, shift, distance):
        self.sheets, self.p, self.t = sheets, p, t
        self.far, self.shift, self.distance = far, shift, distance


class _Way:
    """The air and the surfaces between two frames."""

    def __init__(self, tracer, air_a, air_b, points_a, points_b):
        self.tracer, self.a, self.b = tracer, air_a, air_b
        self.points_a, self.points_b = points_a, points_b
        self.dt = air_b.frame.time - air_a.frame.time
        self.tri_a = tracer.triangles(points_a)
        self.tri_b = tracer.triangles(points_b)
        self.finest = min(air_a.frame.cell, air_b.frame.cell)
        step = points_b - points_a
        self.travel = float(np.sqrt(_dot(step, step).max())) if len(step) else 0.0
        self._thin = None
        self.box_a = corner_low(self.tri_a), corner_high(self.tri_a)
        self.box_b = (self.box_a if air_a is air_b
                      else (corner_low(self.tri_b), corner_high(self.tri_b)))

    def points(self, s):
        return self.points_a + (self.points_b - self.points_a) * s

    def _tri(self, rows, s):
        a = self.tri_a[rows]
        return a + (self.tri_b[rows] - a) * s

    # -- the surfaces near a step --

    def around(self, x, s0, s1) -> _Near:
        """The surfaces near *x* from *s0* to *s1*, shares of the way."""
        h = self._cell(x)
        # A step of a cell, and the cells read around its end.
        reach = 2.25 * h[:, None]
        low, high = x - reach, x + reach
        rows = np.zeros(0, dtype=np.int64)
        if len(self.tri_a) and len(x):
            lo, hi = low.min(axis=0), high.max(axis=0)
            rows = np.flatnonzero(((np.minimum(self.box_a[0], self.box_b[0]) <= hi)
                                   & (np.maximum(self.box_a[1], self.box_b[1]) >= lo)).all(axis=1))
            sheets = Sheets(self._tri(rows, s0), self._tri(rows, s1), self.finest)
        else:
            sheets = Sheets(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)), self.finest)
        sheets.rows = rows
        p, t = sheets.pairs(low, high)
        # Farther off, the nearest vertex says how the air there moved along.
        far, shift, distance = np.zeros(0, np.int64), np.zeros((0, 3)), np.zeros(0)
        if 2.0 * self.travel > 3.0 * h.min(initial=np.inf):
            at, step = self._vertices()
            place = at + step * s0
            q = np.flatnonzero(((x >= place.min(axis=0) - 2 * self.travel)
                                & (x <= place.max(axis=0) + 2 * self.travel)).all(axis=1))
            best, best_d = np.zeros(len(q), np.int64), np.zeros(len(q))
            many = max(1, 8_000_000 // len(place))
            norm = _dot(place, place)
            for k in range(0, len(q), many):
                y = x[q[k:k + many]]
                d = norm - 2.0 * (y @ place.T)
                best[k:k + many] = i = d.argmin(axis=1)
                best_d[k:k + many] = _norm(y - place[i])
            m = best_d < 2.0 * _norm(step[best])
            far, shift, distance = q[m], step[best[m]], best_d[m]
        return _Near(sheets, p, t, far, shift, distance)

    def _vertices(self):
        """One moving vertex for each cell they are in: where, and how far
        each goes."""
        if self._thin is None:
            place = np.floor(self.points_a / self.finest).astype(np.int64)
            _, keep = np.unique(place, axis=0, return_index=True)
            self._thin = self.points_a[keep], (self.points_b - self.points_a)[keep]
        return self._thin

    def _cell(self, x):
        """The size of the cell at each point."""
        out = np.full(len(x), np.inf)
        for air in {id(self.a): self.a, id(self.b): self.b}.values():
            block = air.block(x)
            m = block >= 0
            out[m] = np.minimum(out[m], air.edge[block[m]] / fluid_frame.SIDE)
        out[~np.isfinite(out)] = self.finest
        return out

    # -- the velocity --

    def velocity(self, x, s, near: _Near, time=None):
        """The velocity at *x* at the share *s* of the way. *time* is the same
        moment as a share of the step *near* was made for."""
        shift = np.zeros_like(x)
        shift[near.far] = near.shift * np.maximum(
            1.0 - near.distance / (2.0 * _norm(near.shift)), 0.0)[:, None]
        ride = np.zeros_like(x)
        close = np.zeros(len(x), dtype=bool)
        row, t, w, d = near.sheets.nearest(x, np.full(len(x), time or 0.0), near.p, near.t)
        if len(row):
            of = near.sheets.rows[t]
            go = np.einsum("mk,mkc->mc", w, self.tri_b[of] - self.tri_a[of])
            far = _norm(go)
            shift[row] = go * np.maximum(1.0 - d / np.maximum(2.0 * far, 1e-300), 0.0)[:, None]
            if self.dt > 0:
                ride[row] = go / self.dt
            close[row] = True
        a = self._from_state(self.a, self.tri_a, self.box_a, x - s * shift, near, close, ride) if s < 1 else 0.0
        if self.b is self.a:
            return a
        b = self._from_state(self.b, self.tri_b, self.box_b, x + (1.0 - s) * shift, near, close, ride) if s > 0 else 0.0
        return a * (1.0 - s) + b * s

    def _from_state(self, air, tri, box, x, near, close, ride):
        """The velocity of one frame at *x*, from the cells in sight of it."""
        block = air.block(x)
        out = air.velocity(x, block)
        m = np.flatnonzero(close & (block >= 0))
        if not len(m):
            return out
        middles, values, weights = air.cells(x[m], block[m])
        local = np.full(len(x), -1, dtype=np.int64)
        local[m] = np.arange(len(m))
        p, t = local[near.p], near.sheets.rows[near.t]
        keep = np.flatnonzero(p >= 0)
        p, t = p[keep], t[keep]
        low = np.minimum(middles[:, 0], x[m])
        high = np.maximum(middles[:, -1], x[m])
        for axis in range(3):
            keep = np.flatnonzero((box[0][t, axis] <= high[p, axis]) & (box[1][t, axis] >= low[p, axis]))
            p, t = p[keep], t[keep]
        if not len(p):
            return out
        corner = tri[t]
        start = x[m][p] - corner[:, 0]
        e, g = corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0]
        n = np.cross(e, g)
        here = _dot(start, n)
        way = middles[p] - x[m][p][:, None]
        there = here[:, None] + np.einsum("mkc,mc->mk", way, n)
        i, k = np.nonzero((here[:, None] > 0) != (there > 0))
        u = start[i] + way[i, k] * (here[i] / (here[i] - there[i, k]))[:, None]
        e, g = e[i], g[i]
        ee, eg, gg = _dot(e, e), _dot(e, g), _dot(g, g)
        det = ee * gg - eg * eg
        v, w = gg * _dot(u, e) - eg * _dot(u, g), ee * _dot(u, g) - eg * _dot(u, e)
        slack = 1e-7 * det
        hit = (det > 0) & (v >= -slack) & (w >= -slack) & (v + w <= det + slack)
        hidden = np.zeros(weights.shape, dtype=bool)
        hidden[p[i[hit]], k[hit]] = True
        some = np.flatnonzero(hidden.any(axis=1))
        if len(some):
            weight = np.where(hidden[some], 0.0, weights[some])
            total = weight.sum(axis=1)
            seen = total > 1e-6
            read = np.einsum("mk,mkc->mc", weight, values[some])
            # With no cell in sight, in a pinch, it goes with the surface.
            out[m[some]] = np.where(
                seen[:, None], read / np.where(seen, total, 1.0)[:, None], ride[m[some]])
        return out

    # -- the way --

    def go(self, place, s0, s1) -> int:
        """Take *place* from *s0* to *s1*. How many ended in a pinch."""
        live = np.flatnonzero(np.isfinite(place[:, 0]))
        x, s, held = place[live], s0, 0
        lows, highs = zip(*(b for b in (self.a.frame.bounds(), self.b.frame.bounds()) if b is not None)) \
            if len(self.a.frame.blocks) or len(self.b.frame.blocks) else ((np.zeros(3),), (np.zeros(3),))
        low, high = np.min(lows, axis=0), np.max(highs, axis=0)
        # A step is a share of the way that takes no tracer farther than its
        # cell, nor a surface farther than the finest one.
        cfl, own = self.tracer.settings.cfl, self.travel / self.finest
        rate = max(self.a.frame.max_speed, self.b.frame.max_speed) * self.dt / self.finest
        while s < s1 and len(live):
            if self.tracer._stop():
                raise Stopped
            rate = max(rate, own)
            most = min(cfl / rate, s1 - s) if rate > 0 else s1 - s
            near = self.around(x, s, s + most)
            k1 = self.velocity(x, s, near)
            rate = max(float((_norm(k1) / self._cell(x)).max()) * self.dt, own)
            left = max(1, int(np.ceil((s1 - s) * rate / cfl - 1e-9)))
            step = min((s1 - s) / left, most)
            # *near* was made for a longer one, or for this.
            part, dt = step / most, step * self.dt
            e = s1 if s1 - s - step < 1e-9 else s + step
            # Read part of the way ahead, on its own side of a surface too.
            y, _ = self._move(near, x, 0.5 * dt * k1, 0.5 * part)
            k2 = self.velocity(y, s + 0.5 * step, near, 0.5 * part)
            y, _ = self._move(near, x, 0.75 * dt * k2, 0.75 * part)
            k3 = self.velocity(y, s + 0.75 * step, near, 0.75 * part)
            x, ok = self._move(near, x, dt * (2.0 * k1 + 3.0 * k2 + 4.0 * k3) / 9.0, part)
            held += int((~ok).sum())
            ok &= ((x >= low) & (x <= high)).all(axis=1)
            place[live[~ok]] = np.nan
            live, x, s = live[ok], x[ok], e
        place[live] = x
        return held

    def _move(self, near, x, by, until):
        """*x* moved by *by* during the part *until* of the step, sliding along what it meets:
        ``(places, whether each got to the end)``. No piece of the way is
        taken that was not found free."""
        x, end, sheets = x.copy(), x + by, near.sheets
        ok = np.ones(len(x), dtype=bool)
        if not len(sheets):
            return end, ok
        left, at = np.arange(len(x)), np.zeros(len(x))
        for turn in range(_SLIDES + 2):
            share, t = sheets.first_crossing(x[left], end[left], at[left], np.full(len(left), until))
            free = t < 0
            x[left[free]] = end[left[free]]
            left, share, t = left[~free], share[~free], t[~free]
            if not len(left):
                break
            if turn == _SLIDES + 1:
                ok[left] = False
                break
            # Up to a hair before the surface.
            before = np.maximum(share - 1e-6, 0.0)
            here = x[left] + (end[left] - x[left]) * before[:, None]
            now = at[left] + (until - at[left]) * before
            tri = sheets.corners(t, now)
            normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
            size = _norm(normal)
            normal = normal / np.maximum(size, 1e-300)[:, None]
            side = _dot(here - tri[:, 0], normal)
            normal *= np.where(side < 0, -1.0, 1.0)[:, None]
            # The surface's own way until the end of the step, at that point.
            w = closest(here, tri)
            carry = np.einsum("mk,mkc->mc", w, sheets.step[t]) * (until - now)[:, None]
            rest = end[left] - here - carry
            rest -= np.minimum(_dot(rest, normal), 0.0)[:, None] * normal
            if turn == _SLIDES:
                rest[:] = 0.0       # goes with the surface
            x[left], at[left] = here, now
            end[left] = here + carry + rest + _GAP * self.finest * normal
        return x, ok
