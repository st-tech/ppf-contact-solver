# File: core/stitches.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A row of stitches drawn on a flat pattern, in meters: a line beside a run of
# points, cut into stitches that are whole and end at every corner. No Blender.

import numpy as np

# A run that turns more than this at a point has a corner there, in degrees.
CORNER = 30.0
# And the finished view draws an edge round up to this turn (``finished.cut_corners``).
SHARP = 60.0
# How often the curve is halved: less than 0.01 mm from the smooth one at points 1 cm apart.
_ROUNDS = 3
# Along a stitch: where, how wide in thread radii, how high its middle is. Pulled
# tight, half of the thread sinks into the cloth, or it throws a shadow that is wider
# than itself and reads as a slot. Close work, as a bar tack, lies ``_PROUD`` radii
# higher, on the threads below it. The ends dive in within
# a radius, or within ``_DIVE`` of a stitch that is short for its thread.
_ALONG = np.array([0.0, 0.0, 0.35, 0.65, 1.0, 1.0])
_DIVE = 0.12
_ENDS = np.array([0.0, 1.0, 0.0, 0.0, -1.0, 0.0])
_WIDE = np.array([0.55, 0.9, 1.0, 1.0, 0.9, 0.55])
_HIGH = np.array([-1.0, -0.4, 0.0, 0.0, -0.4, -1.0])
_PROUD = 0.5
# Round it, down to below the cloth on both sides.
_ROUND = np.linspace(-0.7, np.pi + 0.7, 7)
ACROSS = _ALONG                  # one ring of points at each
# The least and the most each size of a row, bar tack or buttonhole can be, in
# meters. The buttons have the same limits.
SIZES = {"thread": (0.00005, np.inf), "length": (0.0005, np.inf), "gap": (0.0, np.inf), "width": (0.0001, 1.0),
         "offset": (-np.inf, np.inf)}


def check_sizes(**sizes) -> None:
    """Raise ValueError when one of *sizes* is outside ``SIZES`` or no number."""
    for name, value in sizes.items():
        low, high = SIZES[name]
        # A button's value is single precision: its least reads a little under it.
        if not (np.isfinite(value) and low - 1e-6 * abs(low) <= value <= high):
            raise ValueError(f"{name} must be a length from {low:g} to {high:g} m; got {value:g}"
                             if np.isfinite(low) else f"{name} must be a finite length; got {value:g}")
POINTS = len(_ALONG) * len(_ROUND)


def _way(path) -> np.ndarray:
    step = np.diff(path, axis=0)
    return step / np.linalg.norm(step, axis=1)[:, None]


def _moved(path, offset) -> np.ndarray:
    """A *path* without corners, moved by *offset* to its left."""
    ways = _way(path)
    before, after = np.concatenate([ways[:1], ways]), np.concatenate([ways, ways[-1:]])
    out = (before + after) / (1.0 + (before * after).sum(axis=1))[:, None]
    return path + offset * np.stack([-out[:, 1], out[:, 0]], axis=1)


def _crossing(first, then):
    """Where the line *first* crosses *then*, nearest to the end of the one and
    the start of the other, as places counted in their points. None: nowhere."""
    a, b, c, d = first[:-1, None], first[1:, None], then[None, :-1], then[None, 1:]
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    size = cross(b - a, d - c)
    with np.errstate(divide="ignore", invalid="ignore"):
        s, t = cross(c - a, d - c) / size, cross(c - a, b - a) / size
    i, j = np.nonzero((s >= 0.0) & (s <= 1.0) & (t >= 0.0) & (t <= 1.0))
    if not len(i):
        return None
    k = int(np.argmin(len(first) - 1 - i - s[i, j] + j + t[i, j]))
    return i[k] + s[i[k], j[k]], j[k] + t[i[k], j[k]]


def _between(line, start, end) -> np.ndarray:
    """*line* from the place *start* to *end*, counted in its points."""
    inner = np.arange(int(np.floor(start)) + 1, int(np.ceil(end)))
    at = np.concatenate([[start], inner, [max(end, start)]])
    return np.stack([np.interp(at, np.arange(len(line)), line[:, k]) for k in (0, 1)], axis=1)


def rounded(path, closed=False) -> np.ndarray:
    """*path* as the finished view draws an edge of these points: a smooth curve,
    but for its ends and its corners of ``SHARP`` or more, which stay. A *closed*
    path does not repeat its first point."""
    path = np.asarray(path, dtype=np.float64)
    ways = _way(np.concatenate([path, path[:1]]) if closed else path)
    turn = (np.roll(ways, 1, axis=0) * ways).sum(axis=1) if closed else np.concatenate(
        [[-1.0], (ways[:-1] * ways[1:]).sum(axis=1), [-1.0]])
    held = turn < np.cos(np.radians(SHARP)) + 1e-9
    for _ in range(_ROUNDS):
        after = np.roll(path, -1, axis=0)
        smooth = np.where(held[:, None], path, (np.roll(path, 1, axis=0) + 6.0 * path + after) / 8.0)
        path = np.stack([smooth, (path + after) / 2.0], axis=1).reshape(-1, 2)
        held = np.stack([held, np.zeros(len(held), dtype=bool)], axis=1).ravel()
        if not closed:
            path, held = path[:-1], held[:-1]
    return path


def beside(path, offset, closed=False) -> list:
    """*path*, an ``(N, 2)`` line of different points, moved by *offset* to its
    left, as one line from each corner to the next. The parts of a corner meet
    where they cross. A *closed* path does not repeat its first point."""
    path = np.asarray(path, dtype=np.float64)
    if closed:
        ways = _way(np.concatenate([path, path[:1]]))
        turn = (np.roll(ways, 1, axis=0) * ways).sum(axis=1)
        path = np.roll(path, -int(np.argmin(turn)), axis=0)          # from its sharpest point
        path = np.concatenate([path, path[:1]])
    ways = _way(path)
    bend = np.cos(np.radians(CORNER))
    corner = np.flatnonzero((ways[:-1] * ways[1:]).sum(axis=1) < bend) + 1
    ends = [0, *corner.tolist(), len(path) - 1]
    lines = [_moved(path[a:b + 1], offset) for a, b in zip(ends, ends[1:])]
    joints = [(k, k + 1) for k in range(len(lines) - 1)]
    if closed and len(lines) > 1 and ways[-1] @ ways[0] < bend:
        joints.append((len(lines) - 1, 0))
    spans = [[0.0, len(line) - 1.0] for line in lines]
    longer = {}
    for a, b in joints:
        met = _crossing(lines[a], lines[b])
        if met is not None:
            spans[a][1], spans[b][0] = met
            continue
        # On the outer side of a corner both go on until they meet, but not far.
        here, there = _way(lines[a][-2:])[0], _way(lines[b][:2])[0]
        away = lines[b][0] - lines[a][-1]
        half = float(np.linalg.norm(away)) / max(float(np.linalg.norm(here + there)), 0.5)
        longer[a, 1], longer[b, 0] = lines[a][-1] + half * here, lines[b][0] - half * there
    out = []
    for k, line in enumerate(lines):
        line = _between(line, *spans[k])
        before, after = longer.get((k, 0)), longer.get((k, 1))
        out.append(np.concatenate([p for p in (None if before is None else before[None], line,
                                               None if after is None else after[None]) if p is not None]))
    return out


def row(line, length, gap) -> np.ndarray:
    """The two ends of each stitch along *line*, ``(M, 2)`` lengths from its
    start. Whole stitches fill it: they are a little longer or shorter than *length*."""
    whole = float(np.linalg.norm(np.diff(line, axis=0), axis=1).sum())
    if whole < 0.5 * length:
        return np.zeros((0, 2))
    count = max(1, round((whole + gap) / (length + gap)))
    pitch = (whole + gap) / count
    start = pitch * np.arange(count)
    return np.stack([start, start + max(pitch - gap, 0.5 * pitch)], axis=1)


def zigzag(a, b, width, thread) -> np.ndarray:
    """The line of a bar tack *width* wide from *a* to *b*: from side to side,
    each time one *thread* further. Every part of it is one stitch."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    way = b - a
    size = float(np.linalg.norm(way))
    count = max(2, round(size / thread))
    at = np.linspace(0.0, 1.0, count + 1)[:, None]
    side = np.where(np.arange(count + 1) % 2, 0.5, -0.5)[:, None] * width
    return a + at * way + side * np.array([-way[1], way[0]]) / size


def parts(line) -> np.ndarray:
    """Each part of *line* between two of its points as a stitch of :func:`row`."""
    size = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    return np.stack([size[:-1], size[1:]], axis=1)


def threads(line, stitches, thread, close=False) -> np.ndarray:
    """``(M, POINTS, 3)``: each of *stitches* of :func:`row` as a rounded thread
    of the diameter *thread* from one place on *line* to the next, that dips into
    the cloth at both ends. In a curve it lies straight across, as thread pulled tight.
    *close*: it is close work, as a bar tack, and lies higher."""
    line = np.asarray(line, dtype=np.float64)
    size = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))])
    ends = np.stack([np.interp(np.asarray(stitches), size, line[:, k]) for k in (0, 1)], axis=2)
    whole = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)[:, None]
    dive = np.minimum(_DIVE, 0.5 * thread / np.maximum(whole, 1e-12))
    middle = ends[:, :1] + (ends[:, 1:] - ends[:, :1]) * (_ALONG + _ENDS * dive)[..., None]
    way = middle[:, -1] - middle[:, 0]
    way /= np.maximum(np.linalg.norm(way, axis=1), 1e-12)[:, None]
    left = np.stack([-way[:, 1], way[:, 0]], axis=1)
    radius = 0.5 * thread
    side = radius * _WIDE[:, None] * np.cos(_ROUND)
    high = _HIGH + (_PROUD * (_HIGH > -1.0) if close else 0.0)
    rise = radius * (high[:, None] + _WIDE[:, None] * np.sin(_ROUND))
    out = np.empty((len(stitches), len(_ALONG), len(_ROUND), 3))
    out[..., :2] = middle[:, :, None] + side[None, ..., None] * left[:, None, None]
    out[..., 2] = rise
    return out.reshape(-1, POINTS, 3)


# Sewn by hand, at the full strength: how much the length of a stitch varies, how far
# a row drifts and how far one hole is off it, in meters, and how deep a thread sinks,
# in its radii. A hand guides the cloth slowly, so most of it is drift.
_LONGER, _DRIFT, _JITTER, _SINKS = 0.08, 0.0006, 0.0002, 0.4
_SLOW = 17                        # stitches a drift is felt over, half of them strongly


def by_hand(points, seed, loose=1.0) -> np.ndarray:
    """How far each of the *points* of :func:`threads` moves when the row is sewn by
    hand, at the full strength. The holes of the needle move, and both stitches at a
    hole go along, so none meets the next. The ends of a row and its corners stay, and
    so does a bar tack, which is nothing but corners. *loose* is how far each hole
    between two stitches may go, 1 at most."""
    rest = np.asarray(points, dtype=np.float64).reshape(-1, len(_ALONG), len(_ROUND), 3)
    count, out = len(rest), np.zeros_like(rest)
    if count < 2:
        return out.reshape(-1, POINTS, 3)
    random = np.random.default_rng(seed)
    start, end = rest[:, 0, :, :2].mean(axis=1), rest[:, -1, :, :2].mean(axis=1)
    size = np.maximum(np.linalg.norm(end - start, axis=1), 1e-12)
    way = (end - start) / size[:, None]
    left = np.stack([-way[:, 1], way[:, 0]], axis=1)
    hole = (np.linalg.norm(start[1:] - end[:-1], axis=1) < 0.75 * size[:-1]) & (
        (way[1:] * way[:-1]).sum(axis=1) > np.cos(np.radians(45.0)))
    drawn = np.clip(random.normal(size=(2, count - 1)), -1.5, 1.5)
    bell = np.hanning(_SLOW + 2)[1:-1]
    slow = np.convolve(random.normal(size=count + _SLOW - 2), bell / np.linalg.norm(bell), "valid")
    # From where it stays put, a row needs a few stitches to get away.
    far = np.where(np.concatenate([[False], hole, [False]]), 3.0, 0.0)
    for k in range(1, count + 1):
        far[k] = min(far[k], far[k - 1] + 1.0)
    for k in range(count - 1, -1, -1):
        far[k] = min(far[k], far[k + 1] + 1.0)
    along = np.where(hole, _LONGER / np.sqrt(2.0) * size[:-1] * drawn[0], 0.0)      # a stitch has two holes
    aside = np.where(hole, _JITTER * drawn[1], 0.0) + _DRIFT * np.clip(slow, -1.5, 1.5) * far[1:-1] / 3.0
    moved = along[:, None] * (way[1:] + way[:-1]) / 2.0 + aside[:, None] * (left[1:] + left[:-1]) / 2.0
    moved *= np.broadcast_to(loose, count - 1)[:, None]
    new_start, new_end = start.copy(), end.copy()
    new_start[1:] += moved
    new_end[:-1] += moved
    new_way = new_end - new_start
    new_left = np.stack([-new_way[:, 1], new_way[:, 0]], axis=1)
    new_left /= np.maximum(np.linalg.norm(new_left, axis=1), 1e-12)[:, None]
    here = rest[..., :2] - start[:, None, None]
    at = (here * way[:, None, None]).sum(axis=-1, keepdims=True) / size[:, None, None, None]
    side = (here * left[:, None, None]).sum(axis=-1, keepdims=True)
    out[..., :2] = new_start[:, None, None] + at * new_way[:, None, None] + side * new_left[:, None, None] - rest[..., :2]
    if hole.any():
        radius = np.abs(side).max(axis=(1, 2, 3))
        out[..., 2] = -(_SINKS * radius * np.minimum(np.abs(random.normal(size=count)), 1.0))[:, None, None]
    return out.reshape(-1, POINTS, 3)


def faces(count) -> np.ndarray:
    """The faces of *count* threads, that look away from the cloth."""
    n = len(_ROUND)
    i, j = (a.ravel() for a in np.meshgrid(np.arange(len(_ALONG) - 1), np.arange(n - 1), indexing="ij"))
    one = np.stack([i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j], axis=1)
    return (one[None] + POINTS * np.arange(count)[:, None, None]).reshape(-1, 4)
