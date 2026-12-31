# File: seam_fold.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The fold of a welded seam: the angle its two pieces rest at once it is closed.
# 0 is flat, 180 lays B on A, as a collar's leaf on its stand. A positive angle
# closes the side that the front of A, where its face normals point, looks to.
#
# numpy only, no Blender.

import math

import numpy as np

LIMIT = 180.0
# Along the seam the angle read from a pose may differ from its mean by this
# many degrees before the reader is told.
VARIES = 20.0


def next_corner(loop_points, loop_start, loop_total):
    """``(following, face)`` of every face corner: the vertex after it in its
    face, and the face."""
    loop_points = np.asarray(loop_points, dtype=np.int64)
    face = np.repeat(np.arange(len(loop_total)), loop_total)
    following = np.empty_like(loop_points)
    if len(loop_points):
        following[:-1] = loop_points[1:]
        ends = np.asarray(loop_start) + np.asarray(loop_total) - 1
        following[ends] = loop_points[np.asarray(loop_start)]
    return following, face


def beside(chain, loop_points, following, face, count):
    """The one face at each step of the run *chain*: ``(faces, ways)``.

    ``ways`` is 1 where that face goes round along the run, -1 where against
    it, and 0 where the step is no cut edge (it has no face, or two); its face
    is -1. *count* is how many vertices the mesh has."""
    chain = np.asarray(chain, dtype=np.int64)
    here, there = chain[:-1], chain[1:]
    low, high = np.minimum(here, there), np.maximum(here, there)
    wanted = low * count + high
    # The corners whose side runs between two vertices of the run: few of a mesh.
    near = np.zeros(count, dtype=bool)
    near[chain] = True
    corners = np.flatnonzero(near[loop_points] & near[following])
    a, b = loop_points[corners], following[corners]
    keys = np.minimum(a, b) * count + np.maximum(a, b)
    ours = np.isin(keys, wanted)
    found: dict = {}
    for corner, key in zip(corners[ours].tolist(), keys[ours].tolist()):
        found.setdefault(key, []).append(corner)
    faces = np.full(len(wanted), -1, dtype=np.int64)
    ways = np.zeros(len(wanted), dtype=np.int64)
    for k, key in enumerate(wanted.tolist()):
        at = found.get(key, ())
        if len(at) == 1:
            faces[k] = face[at[0]]
            ways[k] = 1 if loop_points[at[0]] == here[k] else -1
    return faces, ways


def one_way(ways) -> int:
    """1 or -1 when every step goes the same way round, else 0."""
    first = int(ways[0]) if len(ways) else 0
    return first if (np.asarray(ways) == first).all() else 0


def fronts_agree(ways_a, ways_b) -> bool:
    """Whether the fronts of the two pieces look to one side across the seam,
    with run B given in the order that runs with A."""
    return one_way(ways_a) * one_way(ways_b) == -1


def _unit(v):
    size = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, size, out=np.zeros_like(v), where=size > 1e-12)


def _wings(points, chain, centers):
    """At each step of *chain*: its direction, and the direction square to it
    in which the cloth beside it goes (*centers*: the middle of that face)."""
    chain = np.asarray(chain, dtype=np.int64)
    here = points[chain[:-1]]
    along = _unit(points[chain[1:]] - here)
    out = centers - here
    return along, _unit(out - (out * along).sum(axis=1, keepdims=True) * along)


def frames(points, chain, centers, ways):
    """``(along, away, front)`` at each step of run A: along the seam, into the
    cloth of A, and to its front, all of length 1."""
    along, away = _wings(points, chain, centers)
    return along, away, np.cross(along, away) * np.asarray(ways)[:, None]


def pose_angles(points_a, chain_a, centers_a, ways_a, points_b, chain_b, centers_b, at):
    """The angle between the two pieces at each step of run A, in degrees, and
    the length of the step. *at*: where along run B (chain positions) each
    vertex of run A is tied. A step whose cloth has no direction has length 0."""
    along, away, front = frames(points_a, chain_a, centers_a, ways_a)
    _, wing = _wings(points_b, chain_b, centers_b)
    middle = 0.5 * (at[:-1] + at[1:])
    wing = wing[np.clip(middle.astype(np.int64), 0, len(wing) - 1)]
    wing = wing - (wing * along).sum(axis=1, keepdims=True) * along
    size = np.linalg.norm(np.diff(points_a[np.asarray(chain_a)], axis=0), axis=1)
    known = (np.linalg.norm(wing, axis=1) > 1e-6) & (np.linalg.norm(away, axis=1) > 0.5)
    angles = np.degrees(np.arctan2(
        (wing * front).sum(axis=1), -(wing * away).sum(axis=1)))
    return angles, np.where(known, size, 0.0)


def mean_angle(angles, sizes):
    """``(mean, low, high)`` of *angles* in degrees weighted by *sizes*, or None
    when none has a size. The mean is taken round the circle, so angles on both
    sides of half a turn do not cancel; ``low`` and ``high`` go on past 180."""
    radians = np.radians(angles)
    x, y = float((np.cos(radians) * sizes).sum()), float((np.sin(radians) * sizes).sum())
    if not float(np.sum(sizes)) > 0.0:
        return None
    mean = math.degrees(math.atan2(y, x))
    off = (np.asarray(angles)[np.asarray(sizes) > 0.0] - mean + 180.0) % 360.0 - 180.0
    return mean, mean + float(off.min()), mean + float(off.max())


def in_front(points_a, chain_a, centers_a, ways_a, centers_b, at, sizes) -> float:
    """How far the cloth of B beside the seam lies in front of A, on average.
    The arguments are those of :func:`pose_angles`."""
    _, _, front = frames(points_a, chain_a, centers_a, ways_a)
    middle = 0.5 * (at[:-1] + at[1:])
    there = centers_b[np.clip(middle.astype(np.int64), 0, len(centers_b) - 1)]
    off = ((there - centers_a) * front).sum(axis=1)
    return float((off * sizes).sum() / np.sum(sizes))


def past_half_turn(found, off):
    """*found* of :func:`mean_angle`, with the side taken from *off* of
    :func:`in_front` where the pieces lie nearly on one another. There the
    angle alone cannot tell: a leaf that stands off its seam and leans in reads
    +173 when it is 187 to the other side. Its fold is then half a turn."""
    mean, low, high = found
    if abs(mean) < 135.0 or off * mean >= 0.0:
        return found
    turn = math.copysign(360.0, mean)
    return math.copysign(LIMIT, off), low - turn, high - turn


def row_folds(ind, w, seams):
    """The fold in degrees of each stitch row of a sewn pair, from the seams
    that hold it. *ind* and *w* are the rows ``[a, a, a, c, d, d]`` of
    ``seam.stitch_rows``. A row two seams share, where one ends and the next
    begins, gets their mean. Raises ValueError for a row of no seam."""
    owners: dict = {}
    for seam in seams:
        fold = float(seam["fold_angle"])
        runs = seam["b"]
        targets = {(v, v) for v in runs} | {(min(e), max(e)) for e in zip(runs, runs[1:])}
        starts = set(seam["a"])
        owners.setdefault(fold, []).append((starts, targets))
    out = np.zeros(len(ind))
    for k, (row, weight) in enumerate(zip(ind, w)):
        used = [int(v) for v, x in zip(row[3:], weight[3:]) if x != 0.0]
        end = (min(used), max(used))
        folds = [fold for fold, runs in owners.items()
                 if any(int(row[0]) in starts and end in targets for starts, targets in runs)]
        if not folds:
            raise ValueError("a stitch row belongs to no seam of the pair")
        out[k] = sum(folds) / len(folds)
    return out


def mark(point, away, front, angle, radius):
    """The sign of a fold as line segments ``(N, 2, 3)``: an arc from where B
    lies when flat to where it rests, with an arrow head, and the line of B
    there. *point* is on the seam; *away* goes into A and *front* to its front."""
    def at(degrees):
        r = math.radians(degrees)
        return point + radius * (math.sin(r) * front - math.cos(r) * away)

    steps = max(4, int(abs(angle) / 9.0))
    arc = [at(angle * k / steps) for k in range(steps + 1)]
    tip = arc[-1]
    r = math.radians(angle)
    turn = 1.0 if angle >= 0.0 else -1.0
    ahead = turn * (math.cos(r) * front + math.sin(r) * away)
    out = (tip - point) / radius
    back = tip - 0.3 * radius * ahead
    head = [back + 0.16 * radius * out, back - 0.16 * radius * out]
    segments = list(zip(arc[:-1], arc[1:])) + [(tip, head[0]), (tip, head[1]), (point, tip)]
    return np.array(segments, dtype=np.float64)
