# File: grain.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The grainline of a shell piece: which way its warp threads run on its UV map,
# as the arrow a tailor draws on a pattern piece. The angle is measured on the
# map as drawn, counterclockwise from U: 0 has the warp along U, 90 along V, and
# 45 is a piece cut on the bias.
#
# The solver reads the material frame of a face from its UV (warp along X, weft
# along Y), so turning the UV it is sent turns the threads, and nothing else:
# lengths and angles on the map stay, so the rest shape does too.
#
# numpy only, no Blender.

import numpy as np

# How far the drawn grainline reaches to each side of the middle of its piece,
# as a part of the piece's size on the map, and into how many steps it is cut.
REACH, STEPS = 0.3, 24


def degrees(angle):
    """*angle* (radians, held in single precision) as the degrees it was set by."""
    return round(float(np.degrees(angle)), 4)


def warp_direction(angle):
    """The unit vector of the warp on the UV map. *angle* is in radians."""
    # Exact at the quarter turns, so 90 degrees leaves no trace of the old axis.
    return np.round([np.cos(angle), np.sin(angle)], 7)


def turned(points, angle):
    """2D *points* of the map ``(..., 2)`` as distances along warp and weft."""
    x, y = warp_direction(angle)
    points = np.asarray(points, dtype=np.float64)
    return np.stack([points[..., 0] * x + points[..., 1] * y, points[..., 1] * x - points[..., 0] * y], axis=-1)


def thread_uv(uv, angle):
    """The UV the solver is sent for the triangles *uv* ``(M, 3, 2)`` of a
    piece whose grain lies at *angle* radians, as float32.

    The solver lays each triangle on its UV the way it runs on the cloth, so a
    triangle drawn face down (a mirrored half) is turned over first. Otherwise
    its threads would lie at the mirrored angle to its edges."""
    out = turned(uv, angle)
    side = out[:, 1:] - out[:, :1]
    down = side[:, 0, 0] * side[:, 1, 1] - side[:, 0, 1] * side[:, 1, 0] < 0.0
    out[down, :, 0] *= -1.0
    return np.ascontiguousarray(out, dtype=np.float32)


def thread_strain(points, uv):
    """How far the triangles *points* ``(M, 3, 3)`` start from their rest shape
    *uv* ``(M, 3, 2)``, laid along the threads in the same unit: the larger
    stretch along warp and weft (1 is none), and the angle in degrees by which
    warp and weft have left the right angle."""
    points, uv = np.asarray(points, dtype=np.float64), np.asarray(uv, dtype=np.float64)
    sides = lambda x: np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]], axis=-1)
    threads = sides(points) @ np.linalg.inv(sides(uv))
    length = np.linalg.norm(threads, axis=1)
    between = (threads[:, :, 0] * threads[:, :, 1]).sum(axis=1) / np.maximum(length.prod(axis=1), 1e-30)
    return length.max(axis=1), np.degrees(np.arcsin(np.clip(np.abs(between), 0.0, 1.0)))


def grainline(uv, points, angle, part):
    """The grainline of each part of a piece on the cloth: a list of
    ``(part, points (K, 3))``, the points first to last along the warp.

    *uv* ``(M, 3, 2)`` and *points* ``(M, 3, 3)`` are the corners of the
    triangles on the map and on the cloth, *part* the part of each triangle."""
    uv, points = np.asarray(uv, dtype=np.float64), np.asarray(points, dtype=np.float64)
    along = warp_direction(angle)
    runs = []
    for p in np.unique(part):
        own, cloth = uv[part == p], points[part == p]
        low, high = own.min(axis=(0, 1)), own.max(axis=(0, 1))
        side = own[:, 1:] - own[:, :1]
        area = side[:, 0, 0] * side[:, 1, 1] - side[:, 0, 1] * side[:, 1, 0]
        good = np.abs(area) > 1e-12 * max(float(np.prod(high - low)), 1e-30)
        if not good.any():
            continue
        own, cloth, side, area = own[good], cloth[good], side[good], area[good]
        # The middle of the triangle nearest the middle of the part is on it,
        # also where the part has a hole there.
        middles = own.mean(axis=1)
        middle = np.average(middles, axis=0, weights=np.abs(area))
        start = middles[np.argmin(((middles - middle) ** 2).sum(axis=1))]
        reach = REACH * float((high - low).max())
        at = start + np.linspace(-reach, reach, 2 * STEPS + 1)[:, None] * along
        found = np.full((len(at), 3), np.nan)
        for k, spot in enumerate(at):
            to = spot - own[:, 0]
            b = (to[:, 0] * side[:, 1, 1] - to[:, 1] * side[:, 1, 0]) / area
            c = (side[:, 0, 0] * to[:, 1] - side[:, 0, 1] * to[:, 0]) / area
            inside = np.minimum(np.minimum(b, c), 1.0 - b - c)
            best = int(np.argmax(inside))
            if inside[best] >= -1e-6:
                found[k] = (1.0 - b[best] - c[best]) * cloth[best, 0] + b[best] * cloth[best, 1] + c[best] * cloth[best, 2]
        # The run through the middle ends where the line leaves the piece.
        off = np.flatnonzero(np.isnan(found[:, 0]))
        first = max((int(k) + 1 for k in off if k < STEPS), default=0)
        last = min((int(k) for k in off if k > STEPS), default=len(at))
        if last - first >= 2:
            runs.append((int(p), found[first:last]))
    return runs


def arrow(run, normal):
    """The line pieces ``(K, 2, 3)`` of the arrow on *run*, with a head at both
    ends, since threads have no front. *normal* is the way the cloth faces."""
    lines = [np.stack([run[:-1], run[1:]], axis=1)]
    size = 0.08 * float(np.linalg.norm(np.diff(run, axis=0), axis=1).sum())
    for tip, back in ((run[-1], run[-2]), (run[0], run[1])):
        way = back - tip
        way = way / max(float(np.linalg.norm(way)), 1e-30)
        side = np.cross(normal, way)
        side = side / max(float(np.linalg.norm(side)), 1e-30)
        lines.append(np.array([[tip, tip + size * (way + 0.5 * s * side)] for s in (-1.0, 1.0)]))
    return np.concatenate(lines)
