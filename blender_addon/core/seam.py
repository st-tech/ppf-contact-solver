# File: seam.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailoring seams: sew one run of edges onto another, edge by edge.
#
# A seam is two ORDERED vertex chains, side A and side B, each the vertices of a
# run of connected edges. Every vertex of side A (the stitch source) is tied to
# the point of side B at the same fraction of the way along the seam, so the
# two runs meet in step even when one is longer (the difference is the EASE).
# Optional NOTCHES pin a vertex of A to a vertex of B and the fractions are
# measured between notches, as a tailor matches marks on two pieces.
#
# Pure numpy, no Blender: the maths is tested on its own. The operators
# (mesh_ops/seam_ops.py) read the meshes and call it.

from __future__ import annotations

import numpy as np


def chains_from_edges(edges):
    """The runs of connected edges in *edges* (pairs of vertex indices).

    Returns ``[(vertices, closed), ...]``, each run as an ordered list of
    vertex indices. A run is ``closed`` when it returns to its first vertex
    (then the first vertex is not repeated). A vertex shared by three or more
    edges ends the run it is on, so a fork gives several runs. Order of runs:
    by smallest vertex index; direction of a run: from its smaller end.
    """
    edges = np.array(edges, dtype=np.int64).reshape(-1, 2)
    edges = edges[edges[:, 0] != edges[:, 1]]
    if not len(edges):
        return []
    points, at, degree = np.unique(edges, return_inverse=True, return_counts=True)
    forks = degree != 2                             # and the loose ends: where a run ends
    # An edge between two of them is a run of its own. With all of a mesh selected
    # nearly every edge is, and only the others take a walk.
    alone = forks[at.reshape(-1, 2)].all(axis=1)
    # The short ones in order, as one number each: the smaller vertex, then the other.
    size = int(points[-1]) + 1
    short = np.unique(edges[alone].min(axis=1) * size + edges[alone].max(axis=1))
    runs = [(pair, False) for pair in np.column_stack([short // size, short % size]).tolist()]
    if alone.all():
        return runs
    # The others go between them by their smallest vertex too. One that starts there
    # shares it with short runs, and is among them by the vertex it goes to.
    walked = [((min(run), run[1] if run[0] == min(run) else 0), run, closed)
              for run, closed in _walked(edges[~alone].tolist(), set(points[forks].tolist()))]
    walked.sort(key=lambda r: r[0])
    before = np.searchsorted(short, [low * size + to for (low, to), _, _ in walked]).tolist()
    out, done = [], 0
    for at, (_, run, closed) in zip(before, walked):
        out += runs[done:at]
        out.append((run, closed))
        done = at
    return out + runs[done:]


def _walked(edges, forks) -> list:
    """``(vertices, closed)`` of the runs of *edges*, which end at the vertices
    *forks*, then of the loops without one."""
    adjacent: dict[int, list[int]] = {}
    for a, b in edges:
        adjacent.setdefault(a, []).append(b)
        adjacent.setdefault(b, []).append(a)
    used: set[tuple[int, int]] = set()

    def key(a, b):
        return (a, b) if a < b else (b, a)

    def walk(start, nxt):
        run = [start]
        used.add(key(start, nxt))
        cur = nxt
        while True:
            run.append(cur)
            if cur in forks or cur == start:
                break
            follow = [n for n in adjacent[cur] if key(cur, n) not in used]
            if not follow:
                break
            used.add(key(cur, follow[0]))
            cur = follow[0]
        return run

    runs = []
    for v in sorted(forks & adjacent.keys()):
        for n in sorted(adjacent[v]):
            if key(v, n) not in used:
                runs.append((walk(v, n), False))
    for v in sorted(adjacent):
        for n in sorted(adjacent[v]):
            if key(v, n) not in used:
                run = walk(v, n)
                closed = run[-1] == run[0]
                runs.append((run[:-1] if closed else run, closed))
    return runs


def arc_fractions(points):
    """Fraction of the way along the polyline *points* (N, 3) at each vertex:
    0 at the first, 1 at the last, by length. A zero-length run is spread
    evenly."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        return np.zeros(len(pts))
    step = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = step.sum()
    if total <= 0.0:
        return np.linspace(0.0, 1.0, len(pts))
    return np.concatenate([[0.0], np.cumsum(step)]) / total


def chain_length(points) -> float:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())


def ease_percent(points_a, points_b) -> float:
    """How much longer side A is than side B, in percent of B. Positive: A is
    gathered onto the shorter B; negative: B is gathered onto A."""
    lb = chain_length(points_b)
    if lb <= 0.0:
        return 0.0
    return 100.0 * (chain_length(points_a) - lb) / lb


def should_reverse(points_a, points_b) -> bool:
    """Whether side B runs against side A: true when the ends of B meet the
    ends of A better crossed than straight."""
    a = np.asarray(points_a, dtype=np.float64).reshape(-1, 3)
    b = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    straight = np.linalg.norm(a[0] - b[0]) + np.linalg.norm(a[-1] - b[-1])
    crossed = np.linalg.norm(a[0] - b[-1]) + np.linalg.norm(a[-1] - b[0])
    return bool(crossed < straight)


EASE_MODES = ("uniform", "middle", "start", "end")


def ease_curve(u, mode="uniform", power=2.0):
    """Where the ease goes: the map from the fraction *u* (0 to 1) along a
    stretch of side A to the fraction of the matching stretch of side B.

    ``uniform`` spreads it evenly (the identity). ``middle`` gathers the
    excess at the middle of the stretch, ``start`` and ``end`` at that end: A
    is eased in where the curve is flat. *power* above 1 sharpens it. Always
    increasing, 0 to 0 and 1 to 1.
    """
    u = np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)
    mode = str(mode)
    if mode not in EASE_MODES:
        raise ValueError(f"ease must be one of {', '.join(EASE_MODES)}")
    p = max(1.0, float(power))
    if mode == "uniform" or p == 1.0:
        return u
    if mode == "start":
        return u ** p
    if mode == "end":
        return 1.0 - (1.0 - u) ** p
    v = 2.0 * u - 1.0
    return 0.5 + 0.5 * np.sign(v) * np.abs(v) ** p


def _warp(fraction_a, notches_a, notches_b, ease="uniform", power=2.0):
    """Map fractions along A to fractions along B, piecewise linear through
    the notch fractions (both lists ascending, ends 0 and 1 included). Within
    each stretch between notches the *ease* curve places the ties."""
    na = np.asarray(notches_a, dtype=np.float64)
    nb = np.asarray(notches_b, dtype=np.float64)
    f = np.asarray(fraction_a, dtype=np.float64)
    k = np.clip(np.searchsorted(na, f, side="right") - 1, 0, len(na) - 2)
    span = na[k + 1] - na[k]
    u = np.where(span > 0.0, (f - na[k]) / np.where(span > 0.0, span, 1.0), 0.0)
    return nb[k] + ease_curve(u, ease, power) * (nb[k + 1] - nb[k])


EASE_LEVELS = ("matched", "ease", "heavy", "mismatch")


def ease_level(percent) -> str:
    """How a pattern-maker reads an ease of *percent*: ``matched`` within
    0.5 percent, ``ease`` up to 5 (gathers away in the cloth), ``heavy`` up to
    10 (shows as gathers), ``mismatch`` beyond (the runs are probably not the
    same seam)."""
    p = abs(float(percent))
    if p <= 0.5:
        return "matched"
    if p <= 5.0:
        return "ease"
    if p <= 10.0:
        return "heavy"
    return "mismatch"


def corner_positions(points, corner_deg=35.0):
    """Interior positions of the polyline *points* where the direction turns
    by *corner_deg* degrees or more (the corners a notch marks)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 3:
        return []
    step = np.diff(pts, axis=0)
    length = np.sqrt(np.einsum("ij,ij->i", step, step))
    u, v = step[:-1], step[1:]
    nu, nv = length[:-1], length[1:]
    ok = (nu > 0.0) & (nv > 0.0)
    cos = np.einsum("ij,ij->i", u, v) / np.where(ok, nu * nv, 1.0)
    turn = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    return (np.flatnonzero(ok & (turn >= corner_deg)) + 1).tolist()


def auto_notches(points_a, points_b, corner_deg=35.0):
    """Notches at the corners of both runs, when both have as many corners.

    *points_b* is already running with *points_a*. Returns ``[(i, j), ...]``
    of chain positions, or ``[]`` when the corner counts differ or there are
    none (a notch with no counterpart would pull the seam out of step).
    """
    ca = corner_positions(points_a, corner_deg)
    cb = corner_positions(points_b, corner_deg)
    if not ca or len(ca) != len(cb):
        return []
    return list(zip(ca, cb))


def middle_notch(points_a, points_b):
    """The one notch of two runs without a corner: ``[(i, j)]``, the vertices
    nearest to halfway along both that also lie nearest to each other's
    fraction of the way. ``[]`` when a run has no vertex between its ends."""
    if len(points_a) < 3 or len(points_b) < 3:
        return []

    def way(points):
        pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
        gone = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))])
        return gone[1:-1] / gone[-1]

    a, b = way(points_a), way(points_b)
    cost = np.abs(a[:, None] - b[None, :]) + np.abs(a - 0.5)[:, None] + np.abs(b - 0.5)[None, :]
    i, j = np.unravel_index(int(np.argmin(cost)), cost.shape)
    return [(int(i) + 1, int(j) + 1)]


def join_runs(runs):
    """Join consecutive runs (vertex lists) into one chain.

    Each run must start where the one before ends, or end there (it is turned
    round); the shared vertex is kept once. Raises ValueError when two runs do
    not meet.
    """
    chain = [int(v) for v in runs[0]] if runs else []
    for run in runs[1:]:
        run = [int(v) for v in run]
        if run[0] != chain[-1]:
            if run[-1] == chain[-1]:
                run.reverse()
            else:
                raise ValueError("the runs do not meet end to end")
        chain += run[1:]
    return chain


def bring_translation(source_points, target_points, keep):
    """The move of piece A that leaves its seam *keep* away from B's, by the
    snap rule: the nearest tie pair is moved along its own line to distance
    *keep*, so nothing slides along the seam. Zero when they coincide."""
    src = np.asarray(source_points, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(target_points, dtype=np.float64).reshape(-1, 3) - src
    lengths = np.linalg.norm(d, axis=1)
    k = int(np.argmin(lengths)) if len(lengths) else 0
    if not len(lengths) or lengths[k] <= 1e-9:
        return np.zeros(3)
    return d[k] - d[k] / lengths[k] * float(keep)


def gap_status(source_points, target_points, keep, length) -> str:
    """``too_close`` when a tie starts nearer than 99 percent of *keep* (the solver's
    contact keep-out), ``far`` when the nearest is more than *length* away,
    else ``ok``."""
    d = np.linalg.norm(
        np.asarray(source_points, dtype=np.float64).reshape(-1, 3)
        - np.asarray(target_points, dtype=np.float64).reshape(-1, 3), axis=1)
    if len(d) == 0:
        return "ok"
    if float(d.min()) < 0.99 * keep:
        return "too_close"
    if float(d.min()) > max(float(length), 1e-9):
        return "far"
    return "ok"


# A pleated edge lies at the band where the band's points nearest to it keep the
# length of its steps, but for this share: its layers lie a little outside.
_KEPT = 0.1
# And no farther from it than this share of its own length.
_AT_THE_BAND = 0.1
# How much longer or shorter than the edge the run picked on the band may be: this
# share, or so many of its edges, as a run begins and ends at a vertex, to a third.
_RUN_SLACK = 0.02
_RUN_MOST = 1.0 / 3.0
_RUN_EDGES = 2.1


def _nearest_on(pa, pb):
    """The edge of the polyline *pb* nearest to each point of *pa*, and the share of
    the way along it."""
    start, step = pb[:-1], np.diff(pb, axis=0)
    square = np.einsum("ij,ij->i", step, step)
    off = pa[:, None, :] - start[None, :, :]
    u = np.clip(np.einsum("nkj,kj->nk", off, step)
                / np.where(square > 0.0, square, 1.0), 0.0, 1.0)
    miss = off - u[:, :, None] * step[None, :, :]
    k = np.argmin(np.einsum("nkj,nkj->nk", miss, miss), axis=1)
    return k, u[np.arange(len(pa)), k]


class NotOneLength(ValueError):
    """A pressed edge laid away from its band is *long_a* meters long, and the run it is
    to be sewn to *long_b*."""

    def __init__(self, long_a, long_b):
        super().__init__(long_a, long_b)
        self.long_a, self.long_b = long_a, long_b


def pressed_places(points_a):
    """How far along its own line each point of a pleated edge lies, in meters from
    the end where it lies least far: forward along a layer, and back along the next."""
    pa = np.asarray(points_a, dtype=np.float64).reshape(-1, 3)
    line = np.linalg.svd(pa - pa.mean(axis=0), full_matrices=False)[2][0]
    step = np.diff(pa, axis=0)
    along = np.concatenate([[0.0], np.cumsum(np.copysign(np.linalg.norm(step, axis=1), step @ line))])
    return along - along.min()


def lie_fractions(points_a, points_b, cut_b=None):
    """Where on side B each vertex of a PLEATED side A goes: the fraction of the way
    along B (measured on *cut_b* when given), one per point of *points_a*.

    A pleated edge runs forward, back and forward along the band it is sewn to, so no
    fraction of its own length says where a vertex goes. Its pressed pleats do: the
    layers of a fold meet B at the same points. An edge that lies at B goes to the
    points of B beside it. From anywhere else those are the wrong ones, many vertices
    to one, so there the edge is laid along B as it is pressed, from one end of B to the
    other. B is then the stretch the whole pressed edge covers. Raises NotOneLength
    where the two do not have one length.
    """
    pa = np.asarray(points_a, dtype=np.float64).reshape(-1, 3)
    pb = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    if len(pa) < 2 or len(pb) < 2:
        raise ValueError("a seam side needs at least one edge")
    fb = arc_fractions(pb if cut_b is None else cut_b)
    k, u = _nearest_on(pa, pb)
    beside = fb[k] + u * (fb[k + 1] - fb[k])
    closed = bool(np.allclose(pb[0], pb[-1]))
    # How long the steps of A are, and what is left of them on B. What lies past an end
    # of B says nothing.
    here = arc_fractions(pb)
    there = here[k] + u * (here[k + 1] - here[k])
    gone = np.diff(there)
    if closed:
        gone -= np.round(gone)
    past = np.zeros(len(pa), bool) if closed else (there <= 0.0) | (there >= 1.0)
    on = ~(past[1:] & past[:-1])
    steps = np.linalg.norm(np.diff(pa, axis=0), axis=1)
    left = np.abs(gone[on]).sum() * chain_length(pb)
    kept = steps[on].sum() >= 0.5 * steps.sum() and left >= (1.0 - _KEPT) * steps[on].sum()
    along = pressed_places(pa)
    gap = np.linalg.norm(pa - pb[k] - u[:, None] * (pb[k + 1] - pb[k]), axis=1)
    way = np.diff(along)
    if kept and (np.median(gap) <= _AT_THE_BAND * along.max() or not (way.min() < 0.0 < way.max())):
        # At the band, or beside it with no fold in it, so that nothing is pressed.
        return beside
    long_a, cut = float(along.max()), pb if cut_b is None else np.asarray(cut_b, dtype=np.float64).reshape(-1, 3)
    long_b = chain_length(cut)
    slack = _RUN_EDGES * float(np.linalg.norm(np.diff(cut, axis=0), axis=1).max())
    slack = min(max(slack, _RUN_SLACK * long_b), _RUN_MOST * long_b)
    if abs(long_a - long_b) > slack:
        if kept:
            # Side by side with a longer B: only its place says which part of it.
            return beside
        raise NotOneLength(long_a, long_b)
    # It runs the way the band does where that is nearest to it.
    band = np.diff(pb, axis=0)[k[:-1]]
    if (np.diff(along) * np.einsum("ij,ij->i", np.diff(pa, axis=0), band)).sum() < 0.0:
        along = long_a - along
    at = (along + 0.5 * max(long_b - long_a, 0.0)) / max(long_a, long_b)
    if closed:
        # Round a loop it begins where the edge lies.
        turn = 2.0 * np.pi * (beside - at)
        at = np.mod(at + np.arctan2(np.sin(turn).sum(), np.cos(turn).sum()) / (2.0 * np.pi), 1.0)
    return at


def _the_short_way(at):
    """*at* round a closed B, unwrapped: each step goes the short way round,
    so that a step across the start of B is not one over its whole length."""
    step = np.diff(at)
    step -= np.round(step)
    return at[0] + np.concatenate([[0.0], np.cumsum(step)])


def runs_against(at, closed=False) -> bool:
    """Whether a folded A runs against B as a whole: *at* (``lie_fractions``)
    ends before it starts, or with *closed* it goes backwards round B."""
    at = np.asarray(at, dtype=np.float64)
    if closed:
        at = _the_short_way(at)
    return bool(at[-1] < at[0])


def layers(at, source, closed=False):
    """How many layers of a folded side A lie over each tie: 1 for the tied
    vertex itself, and 1 for every other stretch of A that passes its place.
    *at*: ``lie_fractions``; *source*: the chain positions tied. The solver
    holds the outermost of n layers up to n contact distances from B.
    *closed*: B is a loop."""
    at = np.asarray(at, dtype=np.float64)
    source = np.asarray(source, dtype=np.int64)
    if closed:
        at = _the_short_way(at)
    low = np.minimum(at[:-1], at[1:])[None, :]
    high = np.maximum(at[:-1], at[1:])[None, :]
    place = at[source][:, None]
    edge = np.arange(len(at) - 1)[None, :]
    own = (edge == source[:, None]) | (edge + 1 == source[:, None])
    if closed and abs(abs(at[-1] - at[0]) - 1.0) < 1e-6:
        # A goes once round: its last vertex lies on its first.
        own |= (source[:, None] == len(at) - 1) & (edge == 0)
        own |= (source[:, None] == 0) & (edge == len(at) - 2)
    # Round a loop a stretch may pass the place a whole turn away.
    turns = range(-2, 3) if closed else (0,)
    passes = sum(((low <= place + k) & (place + k < high) & ~own).astype(np.int64)
                 for k in turns)
    return 1 + passes.sum(axis=1)


def match(points_a, points_b, notches=(), stride=1, ease="uniform", power=2.0,
          at=None):
    """Tie the vertices of side A to the polyline of side B.

    *points_a*, *points_b*: world positions of each chain, in chain order
    (side B already in the direction that runs with A). *notches*: pairs
    ``(i, j)`` of chain positions, vertex ``i`` of A to vertex ``j`` of B,
    strictly increasing in both. *stride*: tie every n-th vertex of A (the
    first and the last always). *ease* and *power*: where the ease goes, see
    ``ease_curve``. *at*: for a pleated seam, the fraction of B that each
    vertex of A goes to (``lie_fractions``); *notches* and *ease* then have no
    part.

    Returns ``(source, segment, t)``, arrays with one entry per tie:
    ``source`` the chain position on A, ``segment`` the chain position ``k``
    of the B edge ``(k, k + 1)`` holding the tie point and ``t`` how far along
    it (0 to 1).
    """
    pa = np.asarray(points_a, dtype=np.float64).reshape(-1, 3)
    pb = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    if len(pa) < 2 or len(pb) < 2:
        raise ValueError("a seam side needs at least one edge")
    fa = arc_fractions(pa)
    fb = arc_fractions(pb)
    pairs = sorted((int(i), int(j)) for i, j in notches)
    for (i0, j0), (i1, j1) in zip(pairs, pairs[1:]):
        if not (i0 < i1 and j0 < j1):
            raise ValueError("notches must run in the same order on both sides")
    for i, j in pairs:
        if not (0 <= i < len(pa) and 0 <= j < len(pb)):
            raise ValueError("a notch names a vertex outside its side")
    na = [0.0] + [fa[i] for i, _ in pairs if 0 < i < len(pa) - 1] + [1.0]
    nb = [0.0] + [fb[j] for i, j in pairs if 0 < i < len(pa) - 1] + [1.0]
    # An interior notch on one side that sits at an end on the other makes no
    # progress; drop duplicates so the interpolation stays monotone.
    keep = [0]
    for k in range(1, len(na)):
        if na[k] > na[keep[-1]] and nb[k] > nb[keep[-1]]:
            keep.append(k)
    na = [na[k] for k in keep]
    nb = [nb[k] for k in keep]
    stride = max(1, int(stride))
    source = list(range(0, len(pa), stride))
    if source[-1] != len(pa) - 1:
        source.append(len(pa) - 1)
    source = np.array(source, dtype=np.int64)
    if at is None:
        target = _warp(fa[source], na, nb, ease, power)
    else:
        if len(at) != len(pa):
            raise ValueError("a pleated seam needs a place for every vertex of its side A")
        target = np.asarray(at, dtype=np.float64)[source]
    segment = np.clip(np.searchsorted(fb, target, side="right") - 1, 0, len(pb) - 2)
    span = fb[segment + 1] - fb[segment]
    t = np.where(span > 0.0, (target - fb[segment]) / np.where(span > 0.0, span, 1.0), 0.0)
    return source, segment.astype(np.int64), np.clip(t, 0.0, 1.0)


def stitch_rows(chain_a, chain_b, source, segment, t):
    """The solver's stitch rows for a seam: ``(ind, w)``, ``ind`` rows
    ``[a, a, a, c, d, d]`` and ``w`` rows ``[1, 0, 0, 1 - t, t, 0]``, where
    ``a`` is the mesh vertex of A, and ``c, d`` the two mesh vertices of the B
    edge. A tie at an end of an edge names that vertex alone."""
    ind, w = [], []
    for s, k, u in zip(source, segment, t):
        a = int(chain_a[int(s)])
        c = int(chain_b[int(k)])
        d = int(chain_b[int(k) + 1])
        u = float(u)
        if u <= 1e-9:
            d, u = c, 0.0
        elif u >= 1.0 - 1e-9:
            c, u = d, 0.0
        ind.append([a, a, a, c, d, d])
        w.append([1.0, 0.0, 0.0, 1.0 - u, u, 0.0] if d != c else [1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    return ind, w
