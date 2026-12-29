# File: seam_pick.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The pure pick logic of Tailor mode: which edge a click means, which edges
# are boundary or marked, how a click grows into a run of edges, and the
# tie lines the overlay draws. No bpy: numpy only.

import numpy as np

from ..i18n.text import iface_
from . import seam as _seam

INTERIOR = 0
BOUNDARY = 1
MARKED = 2


def closest_point_on_segment(point, a, b):
    """The point of segment a-b closest to *point*, and its parameter t."""
    p = np.asarray(point, dtype=np.float64)
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    d = b - a
    dd = float(d @ d)
    t = 0.0 if dd <= 0.0 else float(np.clip(((p - a) @ d) / dd, 0.0, 1.0))
    return a + t * d, t


def screen_distances(starts, ends, mouse):
    """Pixels from *mouse* to each segment *starts*-*ends* (N, 2), and where on
    each the nearest point is, 0 to 1."""
    p = np.asarray(starts, dtype=np.float64).reshape(-1, 2)
    d = np.asarray(ends, dtype=np.float64).reshape(-1, 2) - p
    m = np.asarray(mouse, dtype=np.float64)
    s = np.clip(((m - p) * d).sum(axis=1) / np.maximum((d * d).sum(axis=1), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p + s[:, None] * d - m, axis=1), s


def depth_correct(s, w0, w1):
    """The place along a segment in space of the point seen at *s* along its
    picture, with *w0* and *w1* the clip-space w of the two ends."""
    return s * w0 / (w1 + s * (w0 - w1))


def nearest_edge_on_face(point, face_vertices, face_edges) -> int:
    """Index into *face_edges* of the edge closest to *point*. *face_edges*
    holds pairs of indices into *face_vertices* (world positions)."""
    if len(face_edges) == 0:
        raise ValueError("a face needs at least one edge")
    fv = np.asarray(face_vertices, dtype=np.float64).reshape(-1, 3)
    p = np.asarray(point, dtype=np.float64)
    best, best_d = 0, np.inf
    for k, (i, j) in enumerate(face_edges):
        q, _ = closest_point_on_segment(p, fv[i], fv[j])
        d = float(np.linalg.norm(p - q))
        if d < best_d:
            best, best_d = k, d
    return best


def edge_kinds(face_count, seam_flags, sharp_flags):
    """Per edge: 0 interior, 1 boundary (at most one face), 2 marked
    (interior edge with a seam or sharp flag). Boundary wins over marked."""
    fc = np.asarray(face_count).reshape(-1)
    seam = np.asarray(seam_flags, dtype=bool).reshape(-1)
    sharp = np.asarray(sharp_flags, dtype=bool).reshape(-1)
    kinds = np.zeros(len(fc), dtype=np.int64)
    kinds[seam | sharp] = MARKED
    kinds[fc <= 1] = BOUNDARY
    return kinds


def _turn_deg(p0, p1, p2):
    """Angle in degrees between directions p0->p1 and p1->p2."""
    u = p1 - p0
    v = p2 - p1
    nu = np.linalg.norm(u)
    nv = np.linalg.norm(v)
    if nu <= 0.0 or nv <= 0.0:
        return 0.0
    c = float(np.clip((u @ v) / (nu * nv), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


class _Ends:
    """``edge -> (i, j)`` of an edge array, as Python ints."""

    def __init__(self, edges):
        self.edges = edges

    def __getitem__(self, e):
        return int(self.edges[e, 0]), int(self.edges[e, 1])


def _walk(first, second, adj, ends, pos, kind, corner_deg, via_edge):
    """Walk from vertex *first* over the edge to *second* and on. Returns
    (path, closed): path starts [first, second, ...]. *closed* is true when
    the walk came back to *first* without a corner there."""
    path = [first, second]
    used = {via_edge}
    cur_edge = via_edge
    while True:
        v = path[-1]
        cands = [e for e in adj(v) if e != cur_edge]
        if not cands:
            return path, False
        prev = path[-2]
        if kind == INTERIOR:
            best = None
            for e in cands:
                w = ends[e][1] if ends[e][0] == v else ends[e][0]
                turn = _turn_deg(pos[prev], pos[v], pos[w])
                if best is None or turn < best[0]:
                    best = (turn, e, w)
            turn, e, w = best
        else:
            if len(cands) != 1:
                return path, False
            e = cands[0]
            w = ends[e][1] if ends[e][0] == v else ends[e][0]
            turn = _turn_deg(pos[prev], pos[v], pos[w])
        if turn >= corner_deg:
            return path, False
        if w == first:
            # Closing: the corner at the start vertex must be mild too.
            turn0 = _turn_deg(pos[v], pos[first], pos[second])
            if turn0 < corner_deg:
                return path, True
            path.append(w)
            return path, False
        if e in used:
            return path, False
        used.add(e)
        cur_edge = e
        path.append(w)


def kind_adjacency(edges, kinds, kind, vertex_count=None):
    """The edges of *kind* at each vertex, as a lookup ``v -> [edge, ...]`` in
    ascending edge order. A self loop takes no part."""
    ed = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    kd = np.asarray(kinds).reshape(-1)
    ids = np.flatnonzero((kd == kind) & (ed[:, 0] != ed[:, 1]))
    ends = ed[ids].reshape(-1)
    if vertex_count is None:
        vertex_count = int(ed.max()) + 1 if len(ed) else 0
    order = np.argsort(ends, kind="stable")
    sorted_ids = np.repeat(ids, 2)[order]
    offsets = np.zeros(vertex_count + 1, dtype=np.int64)
    np.cumsum(np.bincount(ends, minlength=vertex_count), out=offsets[1:])

    def at(v):
        return sorted_ids[offsets[v]:offsets[v + 1]].tolist()

    return at


def grow_run(start_edge, edges, kinds, positions, corner_deg=40.0,
             adjacency=None):
    """The ordered vertex run through edge index *start_edge*.

    Only edges of the same kind as the start edge take part. Boundary (1) and
    marked (2) runs continue through a vertex only when exactly two edges of
    that kind meet there. Interior (0) runs cross vertices where many edges
    of kind 0 meet (a regular grid): the continuing edge is the one best
    aligned with the incoming direction, the smallest turn. In every case the
    turn must stay below *corner_deg* degrees, else the run stops. A run that
    comes back to its start is closed, first vertex not repeated. Returns
    ``(vertices, closed)``. *adjacency*: ``kind_adjacency`` of the start
    edge's kind, for a caller that walks the same mesh again.
    """
    ed = np.asarray(edges).reshape(-1, 2)
    kd = np.asarray(kinds).reshape(-1)
    pos = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    kind = int(kd[start_edge])
    if adjacency is None:
        adjacency = kind_adjacency(ed, kd, kind, len(pos))
    ends = _Ends(ed)
    a, b = ends[int(start_edge)]
    fwd, closed = _walk(a, b, adjacency, ends, pos, kind, corner_deg, int(start_edge))
    if closed:
        return fwd, True
    bwd, _ = _walk(b, a, adjacency, ends, pos, kind, corner_deg, int(start_edge))
    return list(reversed(bwd[2:])) + fwd, False


def extend_run(vertices, closed, new_edge, edges):
    """Append *new_edge* (an index into *edges*, or a vertex pair) to an open
    run when it touches one end vertex. Returns ``(vertices, closed)``, with
    closed true when the edge joins both ends, or None when the edge touches
    no end, branches off the middle, or the run is closed."""
    if closed or len(vertices) < 2:
        return None
    if np.ndim(new_edge) == 0:
        i, j = (int(x) for x in np.asarray(edges).reshape(-1, 2)[int(new_edge)])
    else:
        i, j = (int(x) for x in new_edge)
    verts = [int(v) for v in vertices]
    first, last = verts[0], verts[-1]
    if i == j:
        return None
    if {i, j} == {first, last} and len(verts) >= 3:
        return verts, True
    for a, b in ((i, j), (j, i)):
        if b in verts:
            continue
        if a == last:
            return verts + [b], False
        if a == first:
            return [b] + verts, False
    return None


def pleated_places(points_a, points_b, cut_b=None):
    """``(at, reverse)`` of a pleated seam: where on B each vertex of A goes
    (``seam.lie_fractions``), measured along B turned to run with A, and whether B had to
    be turned."""
    pb = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    try:
        at = _seam.lie_fractions(points_a, pb, cut_b)
    except _seam.NotOneLength as exc:
        raise ValueError(iface_(
            "The pressed edge is {a:.1f} cm long and the run on the band {b:.1f} cm. "
            "Pick the run the pleats cover, or lay the edge at the band"
        ).format(a=100.0 * exc.long_a, b=100.0 * exc.long_b)) from exc
    reverse = _seam.runs_against(at, bool(np.allclose(pb[0], pb[-1])))
    return (1.0 - at if reverse else at), reverse


def ordered_ties_preview(points_a, points_b, notches=(), stride=1, reverse=None,
                         ease="uniform", power=2.0, cut_a=None, cut_b=None,
                         pleated=False):
    """The tie lines the overlay draws. *reverse* None decides by
    ``seam.should_reverse``. Notches name chain positions ``(i, j)`` of A and
    of B as passed in (a reversed B maps j to n - 1 - j). *ease*, *power*: where
    the ease goes, see ``seam.ease_curve``. *cut_a*, *cut_b*: the runs on the
    flat patterns the pieces are cut from, for lengths and matching; the
    placed points otherwise. *pleated*: each vertex of A goes where its pleats
    put it (``pleated_places``). Returns a dict:
    segments (N, 2, 3) from each A tie to its B point, source, segment, t,
    ease_percent, length_a, length_b, reverse."""
    pa = np.asarray(points_a, dtype=np.float64).reshape(-1, 3)
    pb = np.asarray(points_b, dtype=np.float64).reshape(-1, 3)
    ca = pa if cut_a is None else np.asarray(cut_a, dtype=np.float64).reshape(-1, 3)
    cb = pb if cut_b is None else np.asarray(cut_b, dtype=np.float64).reshape(-1, 3)
    at = None
    if pleated:
        if notches:
            raise ValueError("a pleated seam takes no notches")
        at, reverse = pleated_places(pa, pb, cb)
    elif reverse is None:
        reverse = _seam.should_reverse(pa, pb)
    reverse = bool(reverse)
    nt = [(int(i), int(j)) for i, j in notches]
    if reverse:
        pb, cb = pb[::-1], cb[::-1]
        nt = sorted((i, len(pb) - 1 - j) for i, j in nt)
    source, segment, t = _seam.match(ca, cb, nt, stride, ease, power, at=at)
    start = pa[source]
    end = pb[segment] + t[:, None] * (pb[segment + 1] - pb[segment])
    return {
        "segments": np.stack([start, end], axis=1),
        "source": source,
        "segment": segment,
        "t": t,
        "ease_percent": _seam.ease_percent(ca, cb),
        "length_a": _seam.chain_length(ca),
        "length_b": _seam.chain_length(cb),
        "reverse": reverse,
    }
