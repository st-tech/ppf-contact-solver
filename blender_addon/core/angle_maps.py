# File: angle_maps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Rest Angle Maps: an angle for each edge of a shell, added to the angle the
# edge rests at anyway, so that cloth starts softly wrinkled. The maps of an
# object are layers that add up, each times a strength that may be keyframed.
#
# A wrinkle is given as a height over the cloth, in the units of the scene. Its
# angles are what raising the surface by that height does to each edge, so a
# finer mesh spreads the same wrinkle over more edges and looks the same.
#
# numpy only, no Blender.

import numpy as np

LIMIT = 180.0
# Straight lines between the kept keys stay this near the curve, in degrees.
KEY_SLACK = 0.05
# Waves summed for a random surface. More look no different.
_WAVES = 48


def _shared_edges(tri) -> tuple:
    """Of the edges exactly two triangles of *tri* share: ``(start, end, face,
    a, b, opposite)``. *a* and *b* index the two sides of each edge in the first
    three, and *opposite* is whether they go along it in opposite ways."""
    start = tri.T.ravel()
    end = np.roll(tri, -1, axis=1).T.ravel()
    face = np.tile(np.arange(len(tri)), 3)
    key = np.minimum(start, end) * (int(tri.max()) + 1) + np.maximum(start, end)
    order = np.argsort(key, kind="stable")
    _, first, count = np.unique(key[order], return_index=True, return_counts=True)
    first = first[count == 2]
    a, b = order[first], order[first + 1]
    return start, end, face, a, b, start[a] == end[b]


def opposed_winding_edges(tri) -> int:
    """How many edges have two triangles of *tri* that point to opposite sides."""
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    return int((~_shared_edges(tri)[5]).sum()) if len(tri) else 0


def interior_edges(tri) -> tuple:
    """``(edges, faces)``, both ``(K, 2)``: every edge two triangles of *tri*
    share and go along in opposite ways, once each. The first of its faces goes
    from its first vertex to its second. An edge with one face, more than two,
    or two that point to opposite sides has no angle and is not among them."""
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    none = np.empty((0, 2), dtype=np.int64)
    if not len(tri):
        return none, none
    start, end, face, a, b, opposite = _shared_edges(tri)
    a, b = a[opposite], b[opposite]
    return np.stack([start[a], end[a]], axis=1), np.stack([face[a], face[b]], axis=1)


def _face_normals(points, tri):
    """Face normals as long as twice the area of the face."""
    corner = points[tri]
    return np.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])


def _unit(v):
    size = np.linalg.norm(v, axis=1, keepdims=True)
    return np.divide(v, size, out=np.zeros_like(v), where=size > 0.0)


def fold_angles(points, tri, edges, faces):
    """The angle at each of *edges* in degrees: 0 where flat, positive where the
    cloth folds toward the side its face normals point to."""
    normal = _unit(_face_normals(points, tri))
    a, b = normal[faces[:, 0]], normal[faces[:, 1]]
    along = _unit(points[edges[:, 1]] - points[edges[:, 0]])
    sine = -(np.cross(a, b) * along).sum(axis=1)
    return np.degrees(np.arctan2(sine, (a * b).sum(axis=1)))


def raised_angles(points, tri, edges, faces, height):
    """What raising each vertex by its *height* along its normal adds to the
    angle of each edge, in degrees."""
    points = np.asarray(points, dtype=np.float64)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    face = _face_normals(points, tri)
    normal = np.stack([
        np.bincount(tri.ravel(), np.repeat(face[:, k], 3), minlength=len(points)) for k in range(3)], axis=1)
    raised = points + _unit(normal) * np.asarray(height, dtype=np.float64)[:, None]
    added = fold_angles(raised, tri, edges, faces) - fold_angles(points, tri, edges, faces)
    return (added + 180.0) % 360.0 - 180.0


def random_heights(points, height, size, seed):
    """A smooth random height at each of *points* ``(N, 2 or 3)``: wrinkles
    about *size* from crest to crest and about *height* from crest to valley,
    the same for the same *seed*."""
    points = np.asarray(points, dtype=np.float64)
    rng = np.random.default_rng(int(seed))
    way = _unit(rng.normal(size=(_WAVES, points.shape[1])))
    turns = 2.0 * np.pi / (float(size) * rng.uniform(0.75, 1.35, _WAVES))
    phase = rng.uniform(0.0, 2.0 * np.pi, _WAVES)
    total = np.zeros(len(points))
    for w, k, p in zip(way, turns, phase):
        total += np.cos(points @ (w * k) + p)
    # The sum varies by 1 about its mean, as a wave of crest-to-valley
    # 2 sqrt(2) does.
    return total * np.sqrt(2.0 / _WAVES) * (float(height) / (2.0 * np.sqrt(2.0)))


def _islands(faces, count):
    """The island of each of *count* corners, joined by the triangles *faces*."""
    root = np.arange(count)
    ends = np.concatenate([faces[:, :2], faces[:, 1:]])
    while True:
        two = root[ends]
        low, high = two.min(axis=1), two.max(axis=1)
        apart = low != high
        if not apart.any():
            return np.unique(root, return_inverse=True)[1]
        np.minimum.at(root, high[apart], low[apart])
        while not np.array_equal(root, root[root]):
            root = root[root]
        ends = ends[apart]


def _distinct(columns) -> tuple:
    """``(first, number)`` of the rows of whole numbers held in *columns*: where
    each distinct row comes first, and which one each row is."""
    number = np.zeros(len(columns[0]), dtype=np.int64)
    for column in columns:
        values, rank = np.unique(column, return_inverse=True)
        _, first, number = np.unique(number * len(values) + rank, return_index=True, return_inverse=True)
    return first, number


def directed_heights(points, tri, uv, height, size, seed, elongation, direction):
    """As :func:`random_heights`, with wrinkles *elongation* times longer in one
    direction of the UV map than across it: *direction* degrees from U toward V.
    *uv* ``(T, 3, 2)`` is where the corners of *tri* lie in the map. Each island
    is measured on the cloth along U and along V, so *size* stays a length
    there. A vertex on a UV border gets the mean of its sides. None when the
    map has no area to go by."""
    points = np.asarray(points, dtype=np.float64)
    tri = np.asarray(tri, dtype=np.int64).reshape(-1, 3)
    uv = np.asarray(uv, dtype=np.float64).reshape(-1, 3, 2)
    if not len(tri):
        return None
    flat = uv.reshape(-1, 2)
    first, faces = _distinct([tri.ravel(), *np.round(flat * 1e6).T])
    faces, flat, vertex = faces.reshape(-1, 3), flat[first], tri.ravel()[first]
    island = _islands(faces, len(first))
    # How far the cloth goes per unit of U and of V, by the area it has there.
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    p, q = points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]]
    turn = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    good = np.abs(turn) > 1e-14
    area, home = np.linalg.norm(np.cross(p, q), axis=1)[good], island[faces[good, 0]]
    count = int(island.max()) + 1
    whole = np.bincount(home, area, minlength=count)
    if not (whole > 0.0).all():
        return None
    a, b, p, q, turn = a[good], b[good], p[good], q[good], turn[good, None]
    per_u = np.linalg.norm((p * b[:, 1:] - q * a[:, 1:]) / turn, axis=1)
    per_v = np.linalg.norm((q * a[:, :1] - p * b[:, :1]) / turn, axis=1)
    scale = np.stack([np.bincount(home, area * s, minlength=count) / whole for s in (per_u, per_v)], axis=1)
    at = flat * scale[island]
    way = np.radians(float(direction))
    along = at @ (np.cos(way), np.sin(way))
    across = at @ (-np.sin(way), np.cos(way))
    raised = random_heights(np.stack([along / float(elongation), across], axis=1), height, size, seed)
    sides = np.bincount(vertex, minlength=len(points))
    return np.bincount(vertex, raised, minlength=len(points)) / np.maximum(sides, 1)


def attribute_angles(edges, values, wanted, count):
    """The value of each of *wanted* edges ``(K, 2)`` among *edges* ``(N, 2)``
    with *values*; 0 for one not among them, as the diagonal of a quad."""
    def keys(pairs):
        pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
        return pairs.min(axis=1) * count + pairs.max(axis=1)

    held = keys(edges)
    if not len(held):
        return np.zeros(len(wanted))
    order = np.argsort(held)
    want = keys(wanted)
    at = order[np.minimum(np.searchsorted(held, want, sorter=order), len(held) - 1)]
    return np.where(held[at] == want, np.asarray(values, dtype=np.float64)[at], 0.0)


def kept_keys(times, strengths, slack) -> list:
    """The fewest of *times* whose straight lines pass within *slack* (one a
    layer) of *strengths* ``(T, L)``. Just the first when nothing changes."""
    strengths = np.asarray(strengths, dtype=np.float64)
    slack = np.asarray(slack, dtype=np.float64)
    if (np.abs(strengths - strengths[0]) <= 1e-9 + 1e-3 * slack).all():
        return [0]
    times = np.asarray(times, dtype=np.float64)
    last = len(times) - 1
    keep, spans = {0, last}, [(0, last)]
    while spans:
        a, b = spans.pop()
        if b - a < 2:
            continue
        t = ((times[a + 1:b] - times[a]) / (times[b] - times[a]))[:, None]
        line = strengths[a] + (strengths[b] - strengths[a]) * t
        off = (np.abs(line - strengths[a + 1:b]) / slack).max(axis=1)
        worst = int(off.argmax())
        if off[worst] > 1.0:
            middle = a + 1 + worst
            keep.add(middle)
            spans += [(a, middle), (middle, b)]
    return sorted(keep)


def combined(edges, layers, times, strengths) -> tuple:
    """``(edges, times, values)`` of *layers*, the angles ``(K,)`` of each map,
    whose *strengths* ``(T, L)`` are known at *times*: the edges some map bends,
    the kept times, and the summed angles ``(times, edges)``."""
    layers = np.asarray(layers, dtype=np.float32).reshape(-1, len(edges))
    bent = np.flatnonzero((np.abs(layers) > 1e-4).any(axis=0))
    layers = layers[:, bent]
    strengths = np.asarray(strengths, dtype=np.float64)
    if not len(bent) or not strengths.any():
        return np.empty((0, 2), np.uint32), np.empty(0, np.float32), np.empty((0, 0), np.float32)
    # The layers share the slack, so their sum keeps to it.
    slack = KEY_SLACK / len(layers) / np.maximum(np.abs(layers).max(axis=1), 1e-6)
    keep = kept_keys(times, strengths, slack)
    return (np.asarray(edges)[bent].astype(np.uint32),
            np.asarray(times, dtype=np.float64)[keep].astype(np.float32),
            strengths[keep].astype(np.float32) @ layers)
