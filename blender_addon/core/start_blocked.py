# File: start_blocked.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# Stitches that cannot close: a third layer lies across the way from one end to
# the other. Nothing crosses and nothing is too close at the start, and the
# solver then pulls the two ends against that layer at every step.
#
# A layer is across the way when a triangle of it is pierced by the way, or
# comes nearer to it than the two Contact Offsets allow. The ends themselves
# are cut off the way by that distance first, so a layer lying beyond an end is
# not between them. The cloth of the two ends is left out as far along the mesh
# as twice the way is long: a curved layer lies close under the way of a long
# stitch. A part of the same piece folded back between the ends is much farther
# along the mesh than that, and is found.

from __future__ import annotations

import json

import numpy as np

from .numpy_mesh_utils import unique_pairs

# The end of a way that is left out where neither layer has a Contact Offset,
# in meters.
_END = 1e-6
_CHUNK = 100_000
# Distances kept at once, one of each vertex for each stitch looked at.
_CELLS = 4_000_000
# How far along the mesh the stitched cloth reaches, in lengths of the way.
_FAR = 2.0


def stitch_rows(context, pieces, base):
    """``(vertex, weight)`` of every stitch that is not welded, each of shape
    ``(n, 6)``: three vertices of the one end and three of the other, numbered
    over all the pieces."""
    from ..mesh_ops import tack_ops, trim_ops
    from ..mesh_ops.merge_ops import _member_types, pair_welds
    from ..models.groups import get_addon_data
    from .encoder.mesh import detect_stitch_edges

    at = {p.uuid: k for k, p in enumerate(pieces)}
    entries = []
    member_types = _member_types(context.scene)
    for pair in get_addon_data(context.scene).state.merge_pairs:
        if not pair.cross_stitch_json or pair_welds(context.scene, pair, member_types):
            continue
        data = json.loads(pair.cross_stitch_json)
        welded = set(data.get("welded_rows", ()))
        entries.append((data, [k for k in range(len(data["ind"])) if k not in welded]))
    entries += [(e, range(len(e["ind"]))) for e in tack_ops.encoded(context.scene) + trim_ops.encoded(context.scene)]
    vertex, weight = [], []
    for data, rows in entries:
        a, b = at.get(data.get("source_uuid")), at.get(data.get("target_uuid"))
        if a is None or b is None:
            continue
        for k in rows:
            ind, w = data["ind"][k], data["w"][k]
            if len(ind) == 4:
                ind, w = [ind[0]] * 3 + list(ind[1:]), [1.0, 0.0, 0.0, *w[-3:]]
            vertex.append([base[a] + i for i in ind[:3]] + [base[b] + i for i in ind[3:]])
            weight.append(w)
    for k, piece in enumerate(pieces):
        if piece.group.object_type != "SHELL" or piece.group.stitch_weld:
            continue
        stitch = detect_stitch_edges(piece.obj.data)
        if stitch is not None:
            for s, t in np.asarray(stitch[0])[:, :2]:
                vertex.append([base[k] + s] * 3 + [base[k] + t] * 3)
                weight.append([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
    return (np.array(vertex, dtype=np.int64).reshape(-1, 6),
            np.array(weight, dtype=float).reshape(-1, 6))


def _cells(low, high, size):
    """The cell keys at the eight corners of each box's cell range. With cells
    no smaller than a box these are all the cells it touches."""
    first = np.floor(low / size).astype(np.int64)
    last = np.floor(high / size).astype(np.int64)
    keys = []
    for corner in range(8):
        cell = np.where([(corner >> axis) & 1 for axis in range(3)], last, first)
        keys.append((cell[:, 0] * 73856093) ^ (cell[:, 1] * 19349663) ^ (cell[:, 2] * 83492791))
    return np.stack(keys, axis=1)


def blocked(points, tri, owner, offset, vertex, weight, label, stopped=None):
    """``(stitch, triangle)`` index pairs where the triangle bars the way of
    the stitch. *offset* is per triangle, *label* the vertex each vertex is
    welded into."""
    from .start_check import _edge_pierces, _point_triangle_sq, _segment_segment_sq, candidate_pairs

    none = np.zeros(0, dtype=np.int64)
    if not len(vertex) or not len(tri):
        return none, none
    n = len(vertex)
    a = (points[vertex[:, :3]] * weight[:, :3, None]).sum(axis=1)
    c = (points[vertex[:, 3:]] * weight[:, 3:, None]).sum(axis=1)
    # The Contact Offset at each end: that of a triangle of its vertex.
    of_vertex = np.zeros(len(points))
    np.maximum.at(of_vertex, tri.ravel(), np.repeat(offset, 3))
    ends = np.where(np.abs(weight) > 1e-6, of_vertex[vertex], 0.0).max(axis=1)
    reach = ends + offset.max()
    low, high = np.minimum(a, c) - reach[:, None], np.maximum(a, c) + reach[:, None]
    corners = points[tri]
    t_low, t_high = corners.min(axis=1), corners.max(axis=1)
    size = max(float((high - low).max()), float((t_high - t_low).max()), 1e-9)
    near = np.flatnonzero(np.isin(_cells(t_low, t_high, size), _cells(low, high, size)).any(axis=1))

    # The vertices of each stitch's two layers: its own and one ring around.
    welded = label[tri]
    used = np.abs(weight) > 1e-6
    own = np.unique(np.arange(n)[:, None].repeat(6, axis=1)[used] * len(points) + label[vertex][used])
    stitch_of, seed = np.divmod(own, len(points))
    by_vertex = np.argsort(welded.ravel(), kind="stable")
    sorted_vertex = welded.ravel()[by_vertex]
    lo_, hi_ = np.searchsorted(sorted_vertex, seed), np.searchsorted(sorted_vertex, seed, side="right")
    many = hi_ - lo_
    faces = by_vertex[np.repeat(lo_, many) + np.arange(many.sum()) - np.repeat(np.cumsum(many) - many, many)] // 3
    ring = np.unique(np.repeat(stitch_of, many)[:, None] * len(points) + welded[faces])

    found_s, found_t = [], []
    all_low = np.concatenate([low, t_low[near]])
    all_high = np.concatenate([high, t_high[near]])
    for i, j in candidate_pairs(all_low, all_high, stopped):
        mixed = (i < n) & (j >= n)
        s, t = i[mixed], near[j[mixed] - n]
        mine = np.isin(s[:, None] * len(points) + welded[t], ring).any(axis=1)
        s, t = s[~mine], t[~mine]
        for start in range(0, len(s), _CHUNK):
            sk, tk = s[start:start + _CHUNK], t[start:start + _CHUNK]
            d = ends[sk] + offset[tk]
            way = c[sk] - a[sk]
            length = np.linalg.norm(way, axis=1)
            cut = np.maximum(d, _END)
            long = length > 2.0 * cut
            sk, tk, d, way, length, cut = (x[long] for x in (sk, tk, d, way, length, cut))
            if not len(sk):
                continue
            step = way * (cut / length)[:, None]
            p, q = a[sk] + step, c[sk] - step
            v0, v1, v2 = corners[tk, 0], corners[tk, 1], corners[tk, 2]
            hit = _edge_pierces(p, q, v0, v1, v2)
            apart = np.minimum(_point_triangle_sq(p, v0, v1, v2), _point_triangle_sq(q, v0, v1, v2))
            for e0, e1 in ((v0, v1), (v1, v2), (v2, v0)):
                apart = np.minimum(apart, _segment_segment_sq(p, q, e0, e1))
            hit |= apart < d * d
            found_s.append(sk[hit])
            found_t.append(tk[hit])
    if not found_s:
        return none, none
    s, t = np.concatenate(found_s), np.concatenate(found_t)
    keep = _far_along_the_mesh(points, welded, s, t, vertex, weight, label,
                               _FAR * np.linalg.norm(c - a, axis=1), stopped)
    return s[keep], t[keep]


def _far_along_the_mesh(points, welded, stitch, triangle, vertex, weight, label, radius, stopped=None):
    """Per pair, whether no corner of the triangle is within *radius* of an end
    of the stitch along the edges of the mesh."""
    edges = np.concatenate([welded[:, [0, 1]], welded[:, [1, 2]], welded[:, [2, 0]]])
    edges = unique_pairs(np.concatenate([edges, edges[:, ::-1]]))
    start = np.searchsorted(edges[:, 0], np.arange(len(points) + 1))
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    keep = np.ones(len(stitch), dtype=bool)
    order = np.argsort(stitch, kind="stable")
    stitches, first = np.unique(stitch[order], return_index=True)
    first = np.append(first, len(order))
    # Some stitches at a time, each with a row of distances of its own.
    many = max(_CELLS // len(points), 1)
    for at in range(0, len(stitches), many):
        some = stitches[at:at + many]
        gone = np.full((len(some), len(points)), np.inf)
        row, column = np.nonzero(np.abs(weight[some]) > 1e-6)
        gone[row, label[vertex[some[row], column]]] = 0.0
        gone = gone.ravel()
        front = np.flatnonzero(gone == 0.0)
        limit = np.repeat(radius[some], len(points))
        # Each round takes every way of the last one a further edge.
        while len(front) and not (stopped is not None and stopped.is_set()):
            row, v = np.divmod(front, len(points))
            count = start[v + 1] - start[v]
            edge = np.repeat(start[v] - (np.cumsum(count) - count), count) + np.arange(count.sum())
            to = np.repeat(row, count) * len(points) + edges[edge, 1]
            further = np.repeat(gone[front], count) + lengths[edge]
            shorter = (further <= limit[to]) & (further < gone[to])
            to, further = to[shorter], further[shorter]
            np.minimum.at(gone, to, further)
            front = np.unique(to)
        gone = gone.reshape(len(some), len(points))
        pairs = order[first[at]:first[min(at + many, len(stitches))]]
        near = np.isfinite(gone[np.searchsorted(some, stitch[pairs])[:, None], welded[triangle[pairs]]])
        keep[pairs] = ~near.any(axis=1)
    return keep
