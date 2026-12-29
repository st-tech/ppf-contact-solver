# File: seam_clear.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Closing a sewn seam moves its edges by up to half a contact distance or more
# (``seam_close``). Where several layers lie on each other, as at the front of a
# collar, that takes one of them through the next, though none crossed in the
# solver's frame.
#
# So the layers that the closing would take through each other move out of each
# other's way, while the closed seams stay closed. What still has no room closes
# only as far as it can. Layers that would not cross are left alone.
# numpy only, no Blender.

import numpy as np

# The layers may be pushed further than the seams move, by this much of it.
_SPARE = 1.5
_ROUNDS = 60
# In contact distances: less than this is touching and not crossing, and layers
# that would cross are left this far apart.
_TOUCH = 0.02
# In the end no two layers stand deeper in each other than this, which is rounding.
_NONE = 0.0005
# What is left of a motion that has no room, at each step back.
_BACK = 0.95


def _near_cells(low, high, first, second):
    """The pairs ``(i, j)`` of *first* and *second* whose boxes touch. No box
    of *second* is larger than the largest of *first*."""
    if not len(first) or not len(second):
        return np.empty((0, 2), dtype=np.int64)
    size = float((high[first] - low[first]).max())
    middle = 0.5 * (low + high)
    origin = np.minimum(middle[first].min(axis=0), middle[second].min(axis=0)) - size
    one, two = (np.floor((middle[x] - origin) / size).astype(np.int64) for x in (first, second))
    span = np.maximum(one.max(axis=0), two.max(axis=0)) + 2
    step = np.array([span[1] * span[2], span[2], 1])
    order = np.argsort(two @ step, kind="stable")
    second, key, own = second[order], (two @ step)[order], one @ step
    out = []
    for shift in np.stack(np.meshgrid(*[(-1, 0, 1)] * 3, indexing="ij"), axis=-1).reshape(-1, 3) @ step:
        begin = np.searchsorted(key, own + shift, "left")
        count = np.searchsorted(key, own + shift, "right") - begin
        i = np.repeat(first, count)
        j = second[np.repeat(begin - np.cumsum(count) + count, count) + np.arange(len(i))]
        keep = ((low[i] <= high[j]) & (low[j] <= high[i])).all(axis=1)
        out.append(np.stack([i[keep], j[keep]], axis=1))
    return np.concatenate(out)


def _box_pairs(low, high, moving):
    """The pairs ``(i, j)`` of boxes that touch, one of them *moving*, each once."""
    size = (high - low).max(axis=1)
    # A few large faces do not make the cells of the small ones large.
    level = np.floor(np.log2(np.maximum(size, 1e-9)) / 2.0)
    out = [np.empty((0, 2), dtype=np.int64)]
    for this in np.unique(level):
        own, smaller = level == this, level < this
        same = _near_cells(low, high, np.flatnonzero(own & moving), np.flatnonzero(own))
        out.append(same[(same[:, 0] < same[:, 1]) | ~moving[same[:, 1]]])
        out.append(_near_cells(low, high, np.flatnonzero(own & moving), np.flatnonzero(smaller)))
        out.append(_near_cells(low, high, np.flatnonzero(own & ~moving), np.flatnonzero(smaller & moving)))
    return np.concatenate(out)


def _dot(a, b):
    return np.einsum("...k,...k->...", a, b)


def _shortest(a, b):
    """The shortest way from the triangles *b* to *a*, ``(P, 3, 3)`` corners each."""
    count = len(a)
    best, way = np.full(count, np.inf), np.zeros((count, 3))

    def take(offer):
        size = _dot(offer, offer)
        nearer = size < best
        best[nearer], way[nearer] = size[nearer], offer[nearer]

    for one, two, sign in ((a, b, 1.0), (b, a, -1.0)):          # a corner over a face
        u, v = two[:, 1] - two[:, 0], two[:, 2] - two[:, 0]
        normal = np.cross(u, v)
        area = np.maximum(_dot(normal, normal), 1e-30)
        for k in range(3):
            w = one[:, k] - two[:, 0]
            s, t = _dot(np.cross(w, v), normal) / area, _dot(np.cross(u, w), normal) / area
            inside = (s >= 0.0) & (t >= 0.0) & (s + t <= 1.0)
            offer = (sign * _dot(w, normal) / area)[:, None] * normal
            offer[~inside] = np.inf
            take(offer)
    for i in range(3):                                          # an edge beside an edge
        p, d = a[:, i], a[:, (i + 1) % 3] - a[:, i]
        for j in range(3):
            q, e = b[:, j], b[:, (j + 1) % 3] - b[:, j]
            r = p - q
            dd, ee, de = _dot(d, d) + 1e-30, _dot(e, e) + 1e-30, _dot(d, e)
            dr, er = _dot(d, r), _dot(e, r)
            flat = dd * ee - de * de
            s = np.clip(np.divide(de * er - dr * ee, flat, out=np.zeros(count), where=flat > 1e-12 * dd * ee), 0.0, 1.0)
            t = np.clip((er + s * de) / ee, 0.0, 1.0)
            s = np.clip((de * t - dr) / dd, 0.0, 1.0)
            take(r + s[:, None] * d - t[:, None] * e)
    return np.sqrt(best), way


def _depth(a, b):
    """How deep the triangles *a* and *b* stand in each other, 0 where they do
    not cross: the least of the way each reaches behind the other's plane and
    the length of the line they have in common. Two that meet along an edge or
    at a corner have next to none of the one or of the other."""
    depth, first, length = np.full(len(a), np.inf), np.full((len(a), 3), np.nan), np.zeros(len(a))
    for one, two in ((a, b), (b, a)):
        normal = np.cross(two[:, 1] - two[:, 0], two[:, 2] - two[:, 0])
        normal /= np.linalg.norm(normal, axis=1)[:, None] + 1e-30
        high = np.einsum("pck,pk->pc", one - two[:, :1], normal)
        for k in range(3):
            m = (k + 1) % 3
            through = high[:, k] * high[:, m] < 0.0
            share = np.divide(high[:, k], high[:, k] - high[:, m], out=np.zeros(len(a)), where=through)
            at = one[:, k] + (one[:, m] - one[:, k]) * share[:, None]
            for c in range(3):
                through &= _dot(np.cross(two[:, (c + 1) % 3] - two[:, c], at - two[:, c]), normal) >= 0.0
            new = through & np.isnan(first[:, 0])
            first[new] = at[new]
            length[through] = np.maximum(length[through], np.linalg.norm(at[through] - first[through], axis=1))
        depth = np.minimum(depth, np.minimum(high.max(axis=1), -high.min(axis=1)))
    return np.clip(depth, 0.0, length)


def _meeting(tri, pairs, sources, corners, count):
    """Which of *pairs* of triangles meet in a seam: a tie joins them."""
    one, two = tri[pairs[:, 0]], tri[pairs[:, 1]]
    tied = np.stack([np.repeat(sources, corners.shape[1]), corners.reshape(-1)], axis=1).astype(np.int64)
    keys = np.unique(np.concatenate([tied @ (count, 1), tied[:, ::-1] @ (count, 1)]))
    out = np.zeros(len(pairs), dtype=bool)
    for i in range(3):
        for j in range(3):
            out |= np.isin(one[:, i].astype(np.int64) * count + two[:, j], keys)
    return out


def near_pairs(points, moves, tri, sources, corners, reach):
    """The triangle pairs *moves* may bring together, none of which cross now:
    ``(pairs, way, gap, meeting)``, *way* pointing from the second to the first."""
    far = np.linalg.norm(moves, axis=1)[tri].max(axis=1, initial=0.0)
    clear = _TOUCH * float(reach.min())
    corner = points[tri]
    grow = (_SPARE * far + 0.5 * clear)[:, None]
    pairs = _box_pairs(corner.min(axis=1) - grow, corner.max(axis=1) + grow, far > 0.0)
    shared = (tri[pairs[:, 0]][:, :, None] == tri[pairs[:, 1]][:, None, :]).any(axis=(1, 2))
    pairs = pairs[~shared]
    gap, way = _shortest(corner[pairs[:, 0]], corner[pairs[:, 1]])
    near = (gap > 1e-9) & (gap < clear + _SPARE * far[pairs].sum(axis=1))
    pairs, gap, way = pairs[near], gap[near], way[near] / gap[near, None]
    # Layers that cross already have no plane between them, and stay as they are.
    apart = _depth(corner[pairs[:, 0]], corner[pairs[:, 1]]) == 0.0
    pairs, gap, way = pairs[apart], gap[apart], way[apart]
    return pairs, way, gap, _meeting(tri, pairs, sources, corners, len(points))


def _state(points, moves, tri, near, chosen):
    """How the *chosen* pairs of *near* stand after *moves*: their corners, how
    deep they cross, how far apart they are and which way, and which of them
    have passed one another."""
    pairs, ways, _gap, meeting = near
    after = points + moves
    one, two = after[tri[pairs[chosen, 0]]], after[tri[pairs[chosen, 1]]]
    gap, now = _shortest(one, two)
    way = ways[chosen]
    # Passed: every corner of the one is behind every corner of the other.
    passed = np.einsum("pck,pk->pc", one, way).max(axis=1) < np.einsum("pck,pk->pc", two, way).min(axis=1)
    passed &= ~meeting[chosen] & (_dot(now, way) < 0.0)
    return one, two, _depth(one, two), gap, now, passed


def make_room(points, moves, tri, sources, corners, reach, held, kept):
    """*moves* changed so that no layer of *points* goes through the next.
    *tri* are the triangles of all the cloth, the ties go from *sources* to
    *corners* and hold *reach* apart, and only a tie moves what is *held*.
    *kept* takes a change of the moves and gives back the nearest one that
    leaves the closed seams closed."""
    if not len(sources):
        return moves
    near = near_pairs(points, moves, tri, sources, corners, reach)
    pairs, ways, gap_before, meeting = near
    if not len(pairs):
        return moves
    touch = _TOUCH * float(reach.min())
    # What a pair is to keep. Two that meet in the seam may touch.
    least = np.where(meeting, 0.0, np.minimum(gap_before, touch))
    allowed = np.where(meeting, touch, _NONE * float(reach.min()))
    everything = np.arange(len(pairs))
    count = len(points)
    closing, pushed, most = moves, np.zeros_like(moves), float(reach.min())

    def through(chosen, state):
        return (state[2] > 0.5 * allowed[chosen]) | state[5]

    watched = np.empty(0, dtype=np.int64)
    for turn in range(_ROUNDS):
        if turn % 10 == 0:                      # a push may bring others together
            state = _state(points, moves, tri, near, everything)
            watched = np.union1d(watched, everything[through(everything, state)])
            if not len(watched):
                return moves
        state = _state(points, moves, tri, near, watched)
        some = through(watched, state) | (state[3] < 0.5 * least[watched])
        if not some.any():
            if turn % 10 == 0:
                return moves
            continue
        one, two, deep, gap, now, passed = (x[some] for x in state)
        chosen = watched[some]
        # Layers that cross go back the way they came, by as much as they cross.
        # From there on the way is that between them as they now are. A push so
        # begins at nothing where layers begin to cross, and nothing jumps.
        across = passed | (deep > 0.0) | (gap < 1e-9)
        way = np.where(across[:, None], ways[chosen], now / np.maximum(gap, 1e-30)[:, None])
        limit = np.where(across & ~passed, deep + touch, np.inf)
        room = np.einsum("pck,pk->pc", one, way)[:, :, None] - np.einsum("pck,pk->pc", two, way)[:, None, :]
        lack = np.clip(least[chosen][:, None, None] - room, 0.0, limit[:, None, None])
        corner = np.concatenate([tri[pairs[chosen, 0]].ravel(), tri[pairs[chosen, 1]].ravel()])
        push = 0.5 * (np.concatenate([lack.max(axis=2).ravel(), -lack.max(axis=1).ravel()]))
        push = push[:, None] * np.tile(np.repeat(way, 3, axis=0), (2, 1))
        number = np.maximum(np.bincount(corner, np.abs(push).max(axis=1) > 0.0, count), 1.0)
        change = np.stack([np.bincount(corner, push[:, k], count) for k in range(3)], axis=1) / number[:, None]
        change[held] = 0.0
        pushed += kept(change)
        # No further than a contact distance: a layer is never thrown aside.
        size = np.linalg.norm(pushed, axis=1)
        pushed *= np.minimum(1.0, most / np.maximum(size, 1e-30))[:, None]
        moves = closing + pushed
    # No room for all of it: there the seam closes only as far as it can, also where
    # the layers meet in it, as pleats do behind a band. With no motion at all every
    # layer is where it was, so this comes to an end.
    share = np.ones(count)
    while True:
        state = _state(points, moves * share[:, None], tri, near, everything)
        crossing = (state[2] > _NONE * float(reach.min())) | state[5]
        if not crossing.any():
            return moves * share[:, None]
        some = np.unique(tri[pairs[crossing]])
        share[some] = np.where(share[some] > 0.1, _BACK * share[some], 0.0)
