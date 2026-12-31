# File: start_check.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The start pose checked inside Blender, for what the scene build refuses:
# triangles crossing each other or a rod segment going through one, two
# elements (triangles or rod segments) closer than their two contact offsets,
# a rod segment no longer than its contact offset, and shell triangles past the
# Strain Limit.
# What it cannot test makes the answer "not fully checked", never "clean". It needs no connection
# and writes nothing.
#
# The rules mirror the build's: an edge sharing a vertex with a triangle (a
# welded pair of vertices being one) is not tested against it, two triangles
# sharing a vertex are never too close, neither is a pair of two colliders, a
# collision mesh (a surface that never moves) is checked for crossings only,
# and a pair an intersection allowance covers is left out. The triangles of one
# rigid body never move against each other, so two of them crossing are no
# crossing, while the build's Contact Offset scan, which knows no bodies, still
# refuses two of them inside their offsets.
#
# A rod segment is held here as a triangle whose third corner repeats its
# second, which gives the distances the build measures. It crosses only as an
# edge through a triangle: two rods never cross, and two of their segments, of
# one rod too, are too close when they share no vertex. A segment and a
# triangle that do share one (a welded vertex) are still refused when the rod
# has a contact offset, as the build's rod pre-check knows no shared vertex. A
# rod is never a collision mesh, however it is pinned. ``frontend/_scene_.py``
# and ``crates/ppf-cts-core/src/kernels`` own those rules; the rig scenario
# ``bl_start_pose_agrees`` holds this copy to the build's own answer.

from __future__ import annotations

import json
import threading

import numpy as np

from . import start_gap, start_marks, stepped
from .numpy_mesh_utils import unique_pairs
from .transform import _to_blender
from .weld_rule import shortest_edge, stitches_apart
from ..i18n.text import iface_

# The build's smallest to largest singular value of a rest triangle below which
# it measures no stretch (the solver's REST_SHAPE_EXCLUDE_RATIO).
_REST_EXCLUDE_RATIO = 0.01
_COPLANAR_EPS = 1e-10
_CHUNK = 200_000
MAX_PAIRS = 20
MAX_TRIANGLES = 8
# What the last run of the operator found, and what it ended with instead, for
# the tool that presses it: the tool answers with the exception itself, not with
# the words bpy.ops puts around it.
last_report: dict = {}
last_error: "Exception | None" = None
# Objects the panel's one-line report names.
MAX_NAMED = 4


# ---------------------------------------------------------------------------
# Geometry (numpy only)


def _rows_per_chunk(count):
    """``(start, stop)`` ranges of rows holding about ``_CHUNK`` of *count*."""
    n = len(count)
    total = np.concatenate([[0], np.cumsum(count)])
    start = 0
    while start < n:
        stop = max(start + 1, int(np.searchsorted(total, total[start] + _CHUNK, side="right")) - 1)
        stop = min(stop, n)
        yield start, stop
        start = stop


def _strips(low, high):
    """The strips each box reaches, across one axis: ``(first, how_many)``.
    A strip is a few boxes wide, and wider where boxes much larger than most
    would reach too many of them."""
    base = low.min()
    low, high = low - base, high - base
    width = max(4.0 * float(np.median(high - low)), float(high.max()) / 4096.0, 1e-30)
    while True:
        first = np.floor(low / width).astype(np.int64)
        many = np.floor(high / width).astype(np.int64) - first + 1
        if many.sum() <= 8 * len(low) or width > high.max():
            return first, many
        width *= 2.0


#: Candidates per box above which another pair of axes is tried.
_CROWDED = 64
#: What a pair found counts for in a chunk, against a candidate.
_PAIR_WEIGHT = 8


def _swept(low, high, axis, other):
    """A sweep along *axis* within strips across *other*: ``(row, first, rank,
    strip, count)``, the box at each place of the sweep, its first strip, one
    entry per box and strip, and how many entries after it each entry meets."""
    n = len(low)
    row = np.argsort(low[:, axis], kind="stable")
    lo, hi = low[row], high[row]
    end = np.searchsorted(lo[:, axis], hi[:, axis], side="right")
    first, many = _strips(lo[:, other], hi[:, other])
    rank = np.repeat(np.arange(n), many)
    strip = first[rank] + np.arange(len(rank)) - np.repeat(np.cumsum(many) - many, many)
    # Sorted by strip and then by sweep rank.
    key = strip * n + rank
    by_key = np.argsort(key, kind="stable")
    key, rank, strip = key[by_key], rank[by_key], strip[by_key]
    reach = np.searchsorted(key, strip * n + end[rank], side="left")
    return row, first, rank, strip, np.maximum(reach - np.arange(len(key)) - 1, 0)


def candidate_pairs(low, high, stopped=None):
    """Index pairs ``(i, j)``, ``i < j``, whose boxes ``low``/``high``
    overlap, in chunks. They come in the order of a sweep along the longest
    axis, which the reported triangles and the marks follow. They are found by
    a sweep within strips across a second axis, so that a box meets only those
    near it on both. A flat sheet far above a floor is all at one place on the
    longest axis, so where that sweep is crowded the least crowded pair of axes
    finds them. *stopped* (an Event) ends it early."""
    n = len(low)
    if n < 2:
        return
    span = high.max(axis=0) - low.min(axis=0)
    axis = int(np.argmax(span))
    other = int(np.argmax(np.where(np.arange(len(span)) == axis, -np.inf, span)))
    order = np.argsort(low[:, axis], kind="stable")
    place = np.empty(n, dtype=np.int64)
    place[order] = np.arange(n)
    end = np.searchsorted(low[order, axis], high[order, axis], side="right")
    found = _swept(low, high, axis, other)
    crowded = found[4].sum() > _CROWDED * n
    if crowded:
        for a, b in ((0, 1), (1, 2), (2, 0)):
            if {a, b} != {axis, other}:
                tried = _swept(low, high, a, b)
                if tried[4].sum() < found[4].sum():
                    found = tried
    row, first, rank, strip, count = found
    lo, hi = low[row], high[row]
    kept = [np.empty(0, dtype=np.int64)]
    for start, stop in _rows_per_chunk(count):
        if stopped is not None and stopped.is_set():
            return
        c = count[start:stop]
        if c.sum():
            i = np.repeat(np.arange(start, stop), c)
            offset = np.arange(c.sum()) - np.repeat(np.cumsum(c) - c, c)
            a, b = rank[i], rank[i + 1 + offset]
            # A pair sharing several strips is taken in the first of them.
            keep = strip[i] == np.maximum(first[a], first[b])
            a, b = a[keep], b[keep]
            keep = np.all((lo[a] <= hi[b]) & (lo[b] <= hi[a]), axis=1)
            a, b = place[row[a[keep]]], place[row[b[keep]]]
            kept.append(np.minimum(a, b) * n + np.maximum(a, b))
    keys = np.concatenate(kept)
    keys.sort()
    # Chunk by the sweep's rows, as many candidates each. Where it is crowded
    # nearly all of those are no pairs, and the pairs themselves are counted.
    share = (_PAIR_WEIGHT * np.bincount(keys // n, minlength=n) if crowded
             else np.maximum(end - np.arange(n) - 1, 0))
    for start, stop in _rows_per_chunk(share):
        if stopped is not None and stopped.is_set():
            return
        left, right = np.searchsorted(keys, (start * n, stop * n))
        if right > left:
            i, j = np.divmod(keys[left:right], n)
            a, b = order[i], order[j]
            yield np.minimum(a, b), np.maximum(a, b)


def _dot(a, b):
    return np.einsum("ij,ij->i", a, b)


def _edge_pierces(e0, e1, v0, v1, v2):
    """True where segment ``e0 e1`` strictly crosses triangle ``v0 v1 v2``
    (the solver's ``isect::edge_triangle_intersect``)."""
    d1, d2 = v1 - v0, v2 - v0
    a0, a1 = e0 - v0, e1 - v0
    n = np.cross(d1, d2)
    s1, s2 = _dot(n, a0), _dot(n, a1)
    out = ((s1 < 0) & (s2 > 0)) | ((s1 > 0) & (s2 < 0))
    k = np.flatnonzero(out)
    if len(k):
        t = s1[k] / (s1[k] - s2[k])
        p = (1 - t)[:, None] * a0[k] + t[:, None] * a1[k]
        x, y = d1[k], d2[k]
        a00, a01, a11 = _dot(x, x), _dot(x, y), _dot(y, y)
        b0, b1 = _dot(x, p), _dot(y, p)
        det = a00 * a11 - a01 * a01
        safe = np.where(det == 0, 1.0, det)
        w0 = (a11 * b0 - a01 * b1) / safe
        w1 = (a00 * b1 - a01 * b0) / safe
        w = np.stack([w0, w1, 1 - w0 - w1])
        out[k] = (det != 0) & (w.min(axis=0) >= 0) & (w.max(axis=0) <= 1)
    return out


def _coplanar_overlap(a, b):
    """True where two triangles of one plane overlap (the build's host-only
    fallback). *a*, *b* are ``(M, 3, 3)``."""
    n = np.cross(a[:, 1] - a[:, 0], a[:, 2] - a[:, 0])
    length = np.linalg.norm(n, axis=1)
    out = length >= _COPLANAR_EPS
    off = np.abs(np.einsum("ij,ikj->ik", n, b - a[:, :1]))
    out &= np.all(off <= (length * _COPLANAR_EPS * 100.0)[:, None], axis=1)
    k = np.flatnonzero(out)
    if not len(k):
        return out
    drop = np.argmax(np.abs(n[k]), axis=1)
    axes = np.array([[1, 2], [0, 2], [0, 1]])[drop]
    u = np.take_along_axis(a[k], axes[:, None, :], axis=2)
    v = np.take_along_axis(b[k], axes[:, None, :], axis=2)
    hit = np.zeros(len(k), dtype=bool)

    def cross2(p, q):
        return p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]

    for i in range(3):
        p1, p2 = u[:, i], u[:, (i + 1) % 3]
        for j in range(3):
            p3, p4 = v[:, j], v[:, (j + 1) % 3]
            d1, d2 = p2 - p1, p4 - p3
            c = cross2(d1, d2)
            ok = np.abs(c) >= 1e-14
            safe = np.where(ok, c, 1.0)
            t = cross2(p3 - p1, d2) / safe
            s = cross2(p3 - p1, d1) / safe
            eps = 1e-10
            hit |= ok & (t > eps) & (t < 1 - eps) & (s > eps) & (s < 1 - eps)
    for inner, outer in ((v, u), (u, v)):
        for i in range(3):
            p = inner[:, i]
            signs = []
            for j in range(3):
                q, r = outer[:, j], outer[:, (j + 1) % 3]
                signs.append((p[:, 0] - r[:, 0]) * (q[:, 1] - r[:, 1])
                             - (q[:, 0] - r[:, 0]) * (p[:, 1] - r[:, 1]))
            s = np.stack(signs)
            hit |= ~(np.any(s < 0, axis=0) & np.any(s > 0, axis=0))
    out[k] = hit
    return out


def triangles_cross(a, b, ids_a=None, ids_b=None, skip_a=None, skip_b=None):
    """True where triangles *a* and *b* (``(M, 3, 3)``) intersect as the build
    judges it: an edge of one through the other, or an overlap in one plane.

    *ids_a*, *ids_b* (``(M, 3)``) name the corners, a welded vertex under one
    name. The build passes over an edge that has a corner in common with the
    triangle it is tested against, and only that: two triangles sharing a
    corner still cross where the edge facing it goes through the other, and
    two sharing a corner are never compared in their plane. Without ids the
    triangles share nothing.

    *skip_a*, *skip_b* (``(M, 3)``, edge *k* from corner *k* to the next) mark
    edges the build does not test against the other triangle. Two triangles
    with every edge marked are not compared in their plane either."""
    if ids_a is None:
        ids_a = np.broadcast_to(np.arange(3), (len(a), 3))
        ids_b = np.broadcast_to(np.arange(3, 6), (len(a), 3))
    hit = np.zeros(len(a), dtype=bool)
    for s, t, own, other in ((a, b, ids_a, ids_b), (b, a, ids_b, ids_a)):
        for i in range(3):
            ends = own[:, [i, (i + 1) % 3]]
            tested = ~(ends[:, :, None] == other[:, None, :]).any(axis=(1, 2))
            skip = skip_a if s is a else skip_b
            if skip is not None:
                tested &= ~skip[:, i]
            k = np.flatnonzero(tested)
            if len(k):
                hit[k] |= _edge_pierces(s[k, i], s[k, (i + 1) % 3], t[k, 0], t[k, 1], t[k, 2])
    apart = ~(ids_a[:, :, None] == ids_b[:, None, :]).any(axis=(1, 2))
    if skip_a is not None and skip_b is not None:
        apart &= ~(skip_a.all(axis=1) & skip_b.all(axis=1))
    k = np.flatnonzero(~hit & apart)
    if len(k):
        hit[k] = _coplanar_overlap(a[k], b[k])
    return hit


def _point_triangle_sq(p, a, b, c):
    """Squared distance from points to triangles (Ericson, closest point)."""
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = _dot(n, n)
    safe = np.where(nn > 0, nn, 1.0)
    w_c = _dot(np.cross(ab, ap), n) / safe
    w_b = _dot(np.cross(ap, ac), n) / safe
    inside = (nn > 0) & (w_b >= 0) & (w_c >= 0) & (w_b + w_c <= 1)
    plane = _dot(ap, n) ** 2 / safe
    edges = np.minimum(np.minimum(_point_segment_sq(p, a, b), _point_segment_sq(p, b, c)),
                       _point_segment_sq(p, c, a))
    return np.where(inside, plane, edges)


def _point_segment_sq(p, a, b):
    ab, ap = b - a, p - a
    length = _dot(ab, ab)
    t = np.clip(_dot(ap, ab) / np.where(length > 0, length, 1.0), 0.0, 1.0)
    d = ap - t[:, None] * ab
    return _dot(d, d)


def _segment_segment_sq(p0, p1, q0, q1):
    """Squared distance between segments: the common perpendicular where it
    falls inside both, else the nearest endpoint."""
    d1, d2, r = p1 - p0, q1 - q0, p0 - q0
    a, e, b = _dot(d1, d1), _dot(d2, d2), _dot(d1, d2)
    c, f = _dot(d1, r), _dot(d2, r)
    det = a * e - b * b
    ok = det > 1e-12 * a * e
    safe = np.where(ok, det, 1.0)
    s = (b * f - c * e) / safe
    t = (a * f - b * c) / safe
    inside = ok & (s >= 0) & (s <= 1) & (t >= 0) & (t <= 1)
    gap = r + s[:, None] * d1 - t[:, None] * d2
    ends = np.minimum(np.minimum(_point_segment_sq(p0, q0, q1), _point_segment_sq(p1, q0, q1)),
                      np.minimum(_point_segment_sq(q0, p0, p1), _point_segment_sq(q1, p0, p1)))
    return np.where(inside, np.minimum(_dot(gap, gap), ends), ends)


def planes_apart(a, b, reach):
    """True where one triangle lies wholly more than *reach* to one side of the
    other's plane, so that the two neither cross nor come within it."""
    out = np.zeros(len(a), dtype=bool)
    for s, t in ((a, b), (b, a)):
        n = np.cross(s[:, 1] - s[:, 0], s[:, 2] - s[:, 0])
        length = np.linalg.norm(n, axis=1)
        side = np.einsum("ij,ikj->ik", n, t - s[:, :1])
        # A degenerate triangle has no plane and rules nothing out.
        margin = length * reach + _COPLANAR_EPS
        out |= (length > 0) & ((side.min(axis=1) > margin) | (side.max(axis=1) < -margin))
    return out


def triangle_distance_sq(a, b):
    """Squared distance between triangles that do not cross."""
    best = np.full(len(a), np.inf)
    for s, t in ((a, b), (b, a)):
        for i in range(3):
            best = np.minimum(best, _point_triangle_sq(s[:, i], t[:, 0], t[:, 1], t[:, 2]))
    for i in range(3):
        for j in range(3):
            best = np.minimum(best, _segment_segment_sq(a[:, i], a[:, (i + 1) % 3], b[:, j], b[:, (j + 1) % 3]))
    return best


def pairs_within(points, tri, offset, share, reach):
    """``(i, j)``: the triangles nearer to each other than *reach* times the sum of
    their *offset*, but for those with a vertex in common (the same in *share*)."""
    corners, ids = points[tri], share[tri]
    low = corners.min(axis=1) - reach * offset[:, None]
    high = corners.max(axis=1) + reach * offset[:, None]
    found = [np.zeros((2, 0), dtype=np.int64)]
    for i, j in candidate_pairs(low, high):
        keep = ~(ids[i][:, :, None] == ids[j][:, None, :]).any(axis=(1, 2))
        i, j = i[keep], j[keep]
        need = reach * (offset[i] + offset[j])
        keep = ~planes_apart(corners[i], corners[j], need)
        i, j, need = i[keep], j[keep], need[keep]
        keep = triangle_distance_sq(corners[i], corners[j]) < need ** 2
        found.append(np.stack([i[keep], j[keep]]))
    return np.concatenate(found, axis=1)


def rest_stretch(rest, start, tri):
    """Per triangle, the largest stretch of *start* against *rest*, 0 where the
    rest triangle is too thin to measure one."""
    def sides(x):
        return np.stack([x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]], axis=2)

    cut = sides(np.asarray(rest, dtype=np.float64))
    r = np.linalg.qr(cut, mode="r")
    sv = np.linalg.svd(cut, compute_uv=False)
    good = np.isfinite(sv).all(axis=1) & (sv[:, 0] > 0) & (sv[:, 1] >= _REST_EXCLUDE_RATIO * sv[:, 0])
    out = np.zeros(len(tri))
    if good.any():
        now = sides(np.asarray(start, dtype=np.float64))[good]
        out[good] = np.linalg.svd(now @ np.linalg.inv(r[good]), compute_uv=False)[:, 0]
    return out


# ---------------------------------------------------------------------------
# The scene


class _Piece:
    def __init__(self, obj, group, assigned, points, tri, offset):
        self.obj, self.group, self.assigned = obj, group, assigned
        self.points, self.tri, self.offset = points, tri, offset
        self.uuid = assigned.uuid
        self.collider = group.object_type == "STATIC"
        self.rigid = group.object_type == "PDRD"
        # A collision mesh: the build looks for crossings with it, never for
        # closeness to it.
        self.static = False
        self.pinned = np.zeros(len(points), dtype=bool)
        self.pin_allows = np.zeros(len(points), dtype=bool)
        # Vertices nothing can push aside: an unmoved collision mesh, and what
        # a pin holds in one place for the whole run.
        self.still = np.zeros(len(points), dtype=bool)
        # A rod's segments as ``(E, 2)`` vertex indices; it has no triangle.
        self.rod = None


def _moving(obj) -> bool:
    """Whether a Static group's object moves, by keyframes, operations or a
    deformation, and so is solved as a pinned body instead of a collision
    mesh."""
    from .pc2 import has_static_deform_animation

    held = obj
    while held is not None:
        if held.animation_data is not None or held.constraints:
            return True
        held = held.parent
    return obj.type == "MESH" and has_static_deform_animation(obj)


def _pieces(context, state, not_checked):
    """:func:`_piece_steps` run to its end, for what reads the pieces too."""
    return stepped.drain(_piece_steps(context, state, not_checked))


def _piece_steps(context, state, not_checked, signatures=None):
    """The pieces to check, in slices. *signatures*, when given, receives
    each object's, as it is read."""
    from .utils import HeldReads

    # Open for each slice and not for each object, whose pins are then found
    # without a walk of every pin of the scene. Shut between the slices, where
    # others read, and what it holds of an object goes with its piece.
    held = HeldReads()
    return (yield from stepped.sliced(
        _each_piece(context, state, not_checked, signatures, held), lambda: held))


def _each_piece(context, state, not_checked, signatures, reads):
    """:func:`_piece_steps`, a step for each object and for each part of a large
    mesh whose pins are read, inside *reads*."""
    from ..mesh_ops import trim_ops
    from ..models.groups import decode_vertex_group_identifier, iterate_active_object_groups
    from .encoder.mesh import _group_pinned_vertex_indices, _shipped_local_verts
    from .encoder.params import object_contact_lengths
    from .numpy_mesh_utils import loop_triangle_indices, mesh_vertex_positions
    from .transform import world_matrix
    from .utils import get_vertices_in_group, group_pins, pin_group_reads_steps
    from .uuid_registry import resolve_assigned

    out = []
    stitched = set()
    for pair in state.merge_pairs:
        if pair.cross_stitch_json:
            data = json.loads(pair.cross_stitch_json)
            stitched.update((data.get("source_uuid"), data.get("target_uuid")))
    # A simulated trimming is sewn to its cloth, so both are simulated.
    for entry in trim_ops.encoded(context.scene):
        stitched.update((entry["source_uuid"], entry["target_uuid"]))
    moving = set()
    for group in iterate_active_object_groups(context.scene):
        if group.object_type == "STATIC":
            for assigned in group.assigned_objects:
                obj = resolve_assigned(assigned) if assigned.included else None
                if obj is not None and (_moving(obj) or len(assigned.static_ops)):
                    moving.add(assigned.uuid)
    for group in iterate_active_object_groups(context.scene):
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None:
                raise ValueError(iface_("Object {name} not found.").format(name=assigned.name))
            if group.object_type == "ROD":
                piece = _rod_piece(context, state, group, assigned, obj, not_checked)
                if piece is not None:
                    out.append(piece)
                    if signatures is not None:
                        signatures[obj.name] = start_marks.signature(obj)
                    yield
                continue
            if group.object_type not in ("SHELL", "SOLID", "STATIC", "PDRD") or obj.type != "MESH":
                not_checked.append((obj.name, f"{group.object_type} {obj.type.lower()}"))
                continue
            reads.vertex_groups.clear()
            if group.object_type != "STATIC":
                yield from pin_group_reads_steps(obj)
            local = _shipped_local_verts(obj, context, state, group, mesh_vertex_positions(obj.data))
            matrix = np.array(world_matrix(obj), dtype=np.float64)
            points = np.asarray(local, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
            tri = loop_triangle_indices(obj.data).astype(np.int64)
            piece = _Piece(obj, group, assigned, points, tri, object_contact_lengths(group, assigned)[1])
            if group.object_type != "STATIC":
                held = [i for i in _group_pinned_vertex_indices(group, obj) if i < len(points)]
                piece.pinned[held] = True
                pins = group_pins(group).get(assigned.uuid, ())
                piece.static = bool(piece.pinned.all()) and assigned.uuid not in stitched and not any(
                    item.operations or item.use_pull or item.use_pin_duration for item in pins)
                from .encoder.pin import _config_indices

                for item in pins:
                    _, name = decode_vertex_group_identifier(item.name)
                    if name and not (item.operations or item.use_pull or item.use_pin_duration):
                        found = [i for i in _config_indices(obj, name) if i < len(points)]
                        piece.still[found] = True
                    if not getattr(item, "allow_intersection", False):
                        continue
                    _, name = decode_vertex_group_identifier(item.name)
                    vg = obj.vertex_groups.get(name) if name else None
                    if vg is not None:
                        piece.pin_allows[list(get_vertices_in_group(obj, vg))] = True
            else:
                piece.static = assigned.uuid not in moving
                piece.still[:] = piece.static
            if group.object_type == "SOLID":
                why = _solid_unproven(piece)
                if why:
                    not_checked.append((obj.name, why))
            if any(item.parameter == "contact-offset" for item in group.material_maps):
                not_checked.append((obj.name, "its Contact Offset map (the group's value is used)"))
            out.append(piece)
            if signatures is not None:
                signatures[obj.name] = start_marks.signature(obj)
            yield
    return out


# fTetWild lays a new surface over a Solid at every build, and not the same one
# twice, so the surface the build will test does not exist yet.
_REMESHED = ("fTetWild gives a Solid a new surface at each build; set its Tetrahedralizer "
             "to TetGen, which keeps this mesh, to have it checked")


def _solid_unproven(piece) -> str:
    """Why this check's answer on a Solid does not hold for the surface the
    build tests, or "" where that surface is the mesh's own triangles: TetGen
    adds no vertex to a closed surface, and the build refuses the Solid if the
    surface vertices are not the mesh's."""
    if getattr(piece.assigned, "tet_backend", "FTETWILD") != "TETGEN":
        return _REMESHED
    edges = np.sort(piece.tri[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
    _, count = unique_pairs(edges, return_counts=True)
    if (count != 2).any() or len(np.unique(piece.tri)) != len(piece.points):
        return "its mesh is not closed, and a Solid needs a closed one"
    if piece.pinned.any():
        return "a pinned Solid: which of its surface the solve holds is not tested"
    return ""


def _rod_piece(context, state, group, assigned, obj, not_checked):
    """A rod object as the encoder ships it: its vertices and segments, a mesh's
    edges, the samples along a curve, or the points of Hair Curves. None, with
    the reason in *not_checked*, where there is nothing it can test."""
    from ..models.groups import decode_vertex_group_identifier
    from .encoder.mesh import _shipped_local_verts
    from .encoder.params import object_contact_lengths
    from .encoder.pin import _config_indices
    from .numpy_mesh_utils import edge_vertex_indices, mesh_vertex_positions
    from .transform import world_matrix
    from .utils import group_pins

    if obj.type == "MESH":
        local = _shipped_local_verts(obj, context, state, group, mesh_vertex_positions(obj.data))
        edges = edge_vertex_indices(obj.data) if len(obj.data.edges) else []
    elif obj.type == "CURVE":
        from mathutils import Matrix  # pyright: ignore

        from .curve_rod import nurbs_points_off_the_rod, sample_curve

        if nurbs_points_off_the_rod(obj):
            not_checked.append((obj.name, "a NURBS spline has points the rod leaves out"))
            return None
        local, edges, _ = sample_curve(obj, Matrix.Identity(4))
    elif obj.type == "CURVES":
        from .hair_curves import local_positions, refuse_unsimulatable, rod_edges

        try:
            refuse_unsimulatable(obj, group.name)
        except ValueError as exc:
            not_checked.append((obj.name, str(exc)))
            return None
        local = _shipped_local_verts(obj, context, state, group, local_positions(obj))
        edges = rod_edges(obj)
    else:
        not_checked.append((obj.name, f"ROD {obj.type.lower()}"))
        return None
    matrix = np.array(world_matrix(obj), dtype=np.float64)
    points = np.asarray(local, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
    piece = _Piece(obj, group, assigned, points, np.zeros((0, 3), dtype=np.int64),
                   object_contact_lengths(group, assigned)[1])
    piece.rod = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    for item in group_pins(group).get(assigned.uuid, ()):
        _, name = decode_vertex_group_identifier(item.name)
        if not name:
            continue
        held = [i for i in _config_indices(obj, name) if i < len(points)]
        piece.pinned[held] = True
        if getattr(item, "allow_intersection", False):
            piece.pin_allows[held] = True
    if any(item.parameter == "contact-offset" for item in group.material_maps):
        not_checked.append((obj.name, "its Contact Offset map (the group's value is used)"))
    return piece


def _short_segments(pieces, faulty) -> list:
    """The rods with a segment no longer than their contact offset, which the
    build refuses whatever is around them: rows as those of two elements too
    close, the rod against itself."""
    rows = []
    for piece in pieces:
        if piece.rod is None or piece.offset <= 0.0:
            continue
        ends = piece.points[piece.rod]
        length = np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1)
        short = np.flatnonzero(length <= piece.offset)
        if len(short):
            room = max(start_marks.MAX_MARKS - len(faulty["too_close"]), 0)
            faulty["too_close"].extend(ends[short[:room]].tolist())
            rows.append({"a": piece.obj.name, "b": piece.obj.name, "count": int(len(short)),
                         "triangles": [[int(k), int(k)] for k in short[:MAX_TRIANGLES]],
                         "closest": float(length[short].min()), "required": float(piece.offset)})
    return rows


def _weld_sets(context, state, pieces, base):
    """``(source piece, target piece, source vertices, target vertices)`` of
    each welded seam, the vertices numbered over all the pieces."""
    from ..mesh_ops.merge_ops import _member_types, pair_welds

    member_types = _member_types(context.scene)
    at = {p.uuid: k for k, p in enumerate(pieces)}
    for pair in state.merge_pairs:
        if not pair.cross_stitch_json:
            continue
        data = json.loads(pair.cross_stitch_json)
        # The whole pair, or the rows of its welded seams.
        rows = range(len(data["ind"])) if pair_welds(context.scene, pair, member_types) else data.get("welded_rows", ())
        source, target = at.get(data.get("source_uuid")), at.get(data.get("target_uuid"))
        if source is None or target is None:
            continue
        ends = []
        for ind, w in ((data["ind"][k], data["w"][k]) for k in rows):
            if len(ind) == 4:
                s, targets, weights = ind[0], ind[1:], w[-3:]
            else:
                s, targets, weights = ind[int(np.argmax(w[:3]))], ind[3:], w[3:]
            ends.append((base[source] + s, base[target] + targets[int(np.argmax(weights))]))
        if ends:
            yield (source, target, *np.array(ends, dtype=np.int64).T)
    for k, piece in enumerate(pieces):
        if piece.group.object_type == "SHELL" and piece.group.stitch_weld:
            from .encoder.mesh import detect_stitch_edges

            stitch = detect_stitch_edges(piece.obj.data)
            if stitch is not None:
                ends = base[k] + np.asarray(stitch[0], dtype=np.int64)[:, :2]
                yield k, k, ends[:, 0], ends[:, 1]


def _welds(context, state, pieces, base):
    """The vertex each global vertex is solved as: welded ones are one."""
    return _solved_as(_weld_sets(context, state, pieces, base), base)


def _solved_as(sets, base):
    """:func:`_welds` of the seams ``_weld_sets`` gave."""
    edges = [np.stack([source, target], axis=1) for _a, _b, source, target in sets]
    # Every vertex takes the lowest index among those welded to it, over as
    # many rounds as the longest chain of welds needs.
    label = np.arange(base[-1])
    pairs = np.concatenate(edges) if edges else np.zeros((0, 2), dtype=np.int64)
    while True:
        low = np.minimum(label[pairs[:, 0]], label[pairs[:, 1]])
        spread = label.copy()
        np.minimum.at(spread, pairs[:, 0], low)
        np.minimum.at(spread, pairs[:, 1], low)
        spread = spread[spread]
        if np.array_equal(spread, label):
            return label
        label = spread


def _allowances(pieces):
    """Per piece: (self, inter-object, inter-group, existing)."""
    from ..models.intersection_allowances import (
        EXISTING_ALLOWANCE, INTER_GROUP_ALLOWANCE, INTER_OBJECT_ALLOWANCE, SELF_ALLOWANCE,
        allowed_object_uuids,
    )

    specs = (SELF_ALLOWANCE, INTER_OBJECT_ALLOWANCE, INTER_GROUP_ALLOWANCE, EXISTING_ALLOWANCE)
    # Once per group: each answer walks all of its members.
    groups = {p.group.as_pointer(): p.group for p in pieces}
    reached = {at: [allowed_object_uuids(group, s) for s in specs] for at, group in groups.items()}
    return np.array([[p.uuid in uuids for uuids in reached[p.group.as_pointer()]] for p in pieces])


def _strain(pieces, context, state, not_checked, faulty):
    """``(off_pattern, over_strain)``: the shell triangles the encoder refuses
    against a flat pattern, the only Rest Shape that differs from the start. An
    edge must be within ``START_STRETCH`` of its pattern length, Strain Limit
    or not. Under Ease In a triangle may start past the limit, up to
    ``EASE_IN_LIMIT``."""
    from ..models.material_maps import eases_in, starting_shear_limit
    from .grain import thread_strain
    from .pattern import (
        EASE_IN_LIMIT, START_STRETCH, PatternError, assigned_pattern, edge_stretch, pattern_threads,
    )

    off, over = [], []
    for piece in pieces:
        group = piece.group
        if group.object_type != "SHELL" \
                or getattr(piece.assigned, "rest_shape_source", "INITIAL") != "UV_PATTERN":
            continue
        try:
            rest, rest_tri = assigned_pattern(piece.assigned, piece.obj)
        except PatternError as exc:
            raise ValueError(str(exc)) from exc
        if not np.array_equal(rest_tri, piece.tri):
            raise ValueError(iface_(
                "The pattern of '{object}' has other triangles than its mesh. "
                "Apply the modifiers that change its faces").format(object=piece.obj.name))

        def row(kind, bad, order, **values):
            """The report's row for the triangles *bad*, worst first by *order*."""
            room = max(start_marks.MAX_MARKS - len(faulty[kind]), 0)
            faulty[kind].extend(piece.points[piece.tri[bad[:room]]].tolist())
            worst = bad[np.argsort(-order[bad])]
            return {
                "object": piece.obj.name,
                "count": int(len(bad)),
                "triangles_total": int(len(piece.tri)),
                **values,
                "triangles": [int(i) for i in worst[:MAX_TRIANGLES]],
                "vertices": [int(v) for v in piece.tri[worst[0]]],
            }

        yield
        edges, ratio = yield from stepped.in_thread(
            lambda: edge_stretch(piece.points, rest, piece.tri),
            stepped.INLINE_SIZE if len(piece.tri) > 1000 else 0)
        low, high = START_STRETCH
        wrong = ~((ratio >= low) & (ratio <= high))
        if wrong.any():
            count = len(piece.points)
            sides = np.sort(piece.tri[:, [[0, 1], [1, 2], [2, 0]]], axis=2)
            keys = sides[:, :, 0] * count + sides[:, :, 1]
            hit = np.isin(keys, edges[wrong, 0] * count + edges[wrong, 1])
            # How far each edge is from its pattern length, longer or shorter.
            far = np.abs(np.log(np.maximum(ratio, 1e-30)))
            named = edges[:, 0] * count + edges[:, 1]
            triangle_far = far[np.searchsorted(named, keys)].max(axis=1)
            piece.off_pattern = hit.any(axis=1)
            off.append(row("off_pattern", np.flatnonzero(hit.any(axis=1)), triangle_far,
                           worst_ratio=round(float(ratio[np.argmax(far)]), 3)))

        limit = None
        if group.enable_strain_limit:
            if any(item.parameter == "strain-limit" for item in group.material_maps):
                not_checked.append((piece.obj.name, "its Strain Limit map"))
            else:
                limit = float(group.strain_limit_percent) / 100.0
        if eases_in(group):
            limit = max(limit or 0.0, EASE_IN_LIMIT)
        if not limit or limit <= 0.0:
            continue
        shear = None
        if starting_shear_limit(group) and not eases_in(group):
            threads = pattern_threads(piece.assigned, piece.obj)
            stretch, shear = yield from stepped.in_thread(
                lambda: thread_strain(piece.points[piece.tri], threads),
                stepped.INLINE_SIZE if len(piece.tri) > 1000 else 0)
            yield
            bad = np.flatnonzero((stretch >= 1.0 + limit) | (shear >= starting_shear_limit(group)))
        else:
            stretch = yield from stepped.in_thread(
                lambda: rest_stretch(rest, piece.points, piece.tri),
                stepped.INLINE_SIZE if len(piece.tri) > 1000 else 0)
            yield
            bad = np.flatnonzero(stretch >= 1.0 + limit)
        if len(bad):
            over.append(row(
                "over_strain", bad, stretch,
                limit_percent=round(100.0 * limit, 3),
                worst_percent=round(100.0 * (float(stretch.max()) - 1.0), 3),
                **({} if shear is None else {"worst_shear_degrees": round(float(shear.max()), 2)})))
    return off, over


def _contacts(pieces, base, welded, faulty):
    """``(crossing, too_close)``: per pair of objects, the element pairs.
    *faulty* receives, per kind, the corners of the triangles to mark. The
    scene is read here; the element pairs are judged on a worker thread."""
    if not pieces:
        return [], []
    points = np.concatenate([p.points for p in pieces])
    if (welded != np.arange(len(points))).any():
        # A welded vertex is in one place.
        total = np.zeros_like(points)
        np.add.at(total, welded, points)
        points = total[welded] / np.bincount(welded, minlength=len(points))[welded, None]
    elements = [p.tri if p.rod is None else p.rod[:, [0, 1, 1]] for p in pieces]
    tri = np.concatenate([e + base[k] for k, e in enumerate(elements)])
    owner = np.concatenate([np.full(len(e), k) for k, e in enumerate(elements)])
    local = np.concatenate([np.arange(len(e)) for e in elements])
    rod = np.array([p.rod is not None for p in pieces])[owner]
    offset = np.array([p.offset for p in pieces])[owner]
    pinned = np.concatenate([p.pinned for p in pieces])
    collider = np.array([p.collider for p in pieces])[owner] | pinned[tri].all(axis=1)
    allowed = np.concatenate([p.pin_allows for p in pieces])[tri]
    pin_allows = allowed.all(axis=1)
    # The build judges a crossing edge by edge: an edge whose two ends an
    # allowing pin holds is tolerated, and an edge of a held (collider)
    # triangle meets no collider, on whichever of its triangles it is tested.
    edge_allowed = allowed & allowed[:, [1, 2, 0]]
    allow = _allowances(pieces)
    static = np.array([p.static for p in pieces])[owner]
    rigid = np.array([p.rigid for p in pieces])[owner]
    # Allow Rest Proximity: the build links a pair it would refuse when either
    # side's object opted in, and leaves it out of contact. A collision mesh
    # brings no distance of its own.
    opted = np.array([p.group.allow_rest_proximity and p.group.rest_proximity_distance > 0.0
                      and not p.static for p in pieces])[owner]
    group_id = np.array([-1 if p.collider else hash(p.group.as_pointer()) for p in pieces])
    names = [p.obj.name for p in pieces]
    stopped = threading.Event()

    def judge():
        return _judge(points, tri, owner, local, offset, collider, pin_allows, allow,
                      static, rigid, opted, rod, edge_allowed, group_id, welded, names, stopped)

    try:
        out, marked = yield from stepped.in_thread(judge, stepped.INLINE_SIZE if len(tri) > 1000 else 0)
    finally:
        stopped.set()
    for kind, rows in marked.items():
        faulty[kind] = faulty.get(kind, []) + rows
    return out["crossing"], out["too_close"]


def _judge(points, tri, owner, local, offset, collider, pin_allows, allow,
           static, rigid, opted, rod, edge_allowed, group_id, welded, names, stopped):
    """The geometry of :func:`_contacts`: numpy only, no ``bpy``."""
    corners = points[tri]
    margin = offset
    low = corners.min(axis=1) - margin[:, None]
    high = corners.max(axis=1) + margin[:, None]
    ids = welded[tri]
    ends = np.sort(np.stack([ids, ids[:, [1, 2, 0]]], axis=2), axis=2)
    keys = ends[:, :, 0] * len(points) + ends[:, :, 1]
    edge_collider = np.isin(keys, keys[collider & ~rod])
    found: dict = {}
    seen: dict = {"crossing": set(), "too_close": set()}
    for i, j in candidate_pairs(low, high, stopped):
        keep = ~(collider[i] & collider[j])
        a, b = owner[i], owner[j]
        same = a == b
        tolerated = pin_allows[i] | pin_allows[j]
        tolerated |= same & allow[a, 0]
        tolerated |= ~same & (allow[a, 1] | allow[b, 1])
        other_group = (group_id[a] != group_id[b]) | (group_id[a] < 0)
        tolerated |= ~same & other_group & (allow[a, 2] | allow[b, 2])
        tolerated |= allow[a, 3] | allow[b, 3]
        tolerated |= opted[i] | opted[j]
        keep &= ~tolerated
        i, j = i[keep], j[keep]
        if not len(i):
            continue
        need = offset[i] + offset[j]
        keep = ~planes_apart(corners[i], corners[j], need)
        i, j, need = i[keep], j[keep], need[keep]
        if not len(i):
            continue
        ta, tb = corners[i], corners[j]
        sharing = (ids[i][:, :, None] == ids[j][:, None, :]).any(axis=(1, 2))
        solid = ~rod[i] & ~rod[j]
        meets = np.zeros(len(i), dtype=bool)
        k = np.flatnonzero(solid)
        meets[k] = triangles_cross(ta[k], tb[k], ids[i[k]], ids[j[k]])
        crossing = meets.copy()
        k = np.flatnonzero(meets)
        if len(k):
            p, q = i[k], j[k]
            crossing[k] = triangles_cross(
                ta[k], tb[k], ids[p], ids[q],
                edge_allowed[p] | (edge_collider[p] & collider[q][:, None]),
                edge_allowed[q] | (edge_collider[q] & collider[p][:, None]))
        # A rod segment through a triangle. Its pins and theirs were judged
        # above, as for any pair.
        mixed = rod[i] != rod[j]
        segment = np.where(rod[i][:, None, None], ta, tb)
        face = np.where(rod[i][:, None, None], tb, ta)
        k = np.flatnonzero(mixed & ~sharing)
        if len(k):
            crossing[k] = _edge_pierces(segment[k, 0], segment[k, 1],
                                        face[k, 0], face[k, 1], face[k, 2])
        distance = np.full(len(i), np.inf)
        # Two triangles of one rigid body are no crossing to the build either.
        crossing &= ~(rigid[i] & (owner[i] == owner[j]))
        # Two that meet without being a crossing (one body, tolerated edges)
        # are measured like any other: the build's distance scan knows neither,
        # and takes the nearest vertex and edge, not 0 for going through.
        measured = ~crossing & (need > 0) & ~static[i] & ~static[j]
        near = np.flatnonzero(measured & ~sharing)
        if len(near):
            distance[near] = np.sqrt(triangle_distance_sq(ta[near], tb[near]))
        # The rod pre-check measures a segment's two ends against a triangle,
        # a shared vertex or not.
        held = np.where(rod[i], offset[i], offset[j]) > 0
        k = np.flatnonzero(measured & sharing & mixed & held)
        if len(k):
            distance[k] = np.sqrt(np.minimum(*(
                _point_triangle_sq(segment[k, end], face[k, 0], face[k, 1], face[k, 2])
                for end in (0, 1))))
        close = ~crossing & (distance < need)
        for kind, mask in (("crossing", crossing), ("too_close", close)):
            for side in (i, j):
                room = start_marks.MAX_MARKS - len(seen[kind])
                if room > 0:
                    seen[kind].update(side[mask][:room].tolist())
            for k in np.flatnonzero(mask):
                key = (kind, int(owner[i[k]]), int(owner[j[k]]))
                entry = found.setdefault(key, [0, [], np.inf, 0.0])
                entry[0] += 1
                if len(entry[1]) < MAX_TRIANGLES:
                    entry[1].append([int(local[i[k]]), int(local[j[k]])])
                if kind == "too_close" and distance[k] < entry[2]:
                    entry[2], entry[3] = float(distance[k]), float(need[k])
    # A rod segment is marked by its two ends.
    marked = {kind: [corners[row][:2 if rod[row] else 3].tolist() for row in sorted(rows)]
              for kind, rows in seen.items()}
    out = {"crossing": [], "too_close": []}
    for (kind, a, b), (count, triangles, distance, need) in sorted(found.items(), key=lambda kv: -kv[1][0]):
        row = {"a": names[a], "b": names[b], "count": count, "triangles": triangles}
        if kind == "too_close":
            row["closest"] = distance
            row["required"] = need
        out[kind].append(row)
    return out, marked


# Cloth starting under this share of its pattern size springs open in the first
# frames. A patch of fewer triangles is an ordinary small fold.
SQUEEZE = 0.95
SQUEEZE_TRIANGLES = 8


def _narrowest(corners, threads):
    """Per triangle, the least length of *corners* ``(M, 3, 3)`` against its rest
    shape *threads* ``(M, 3, 2)`` in any direction, 1 where the rest triangle is
    too thin to measure one."""
    sides = lambda x: np.stack([x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]], axis=2)
    cut = sides(np.asarray(threads, dtype=np.float64))
    sv = np.linalg.svd(cut, compute_uv=False)
    good = np.isfinite(sv).all(axis=1) & (sv[:, 0] > 0) & (sv[:, 1] >= _REST_EXCLUDE_RATIO * sv[:, 0])
    out = np.ones(len(corners))
    if good.any():
        out[good] = np.linalg.svd(sides(corners)[good] @ np.linalg.inv(cut[good]), compute_uv=False)[:, 1]
    return out


def _patches(tri, chosen) -> list:
    """The triangles *chosen* of *tri*, in groups that share edges."""
    parent = {int(t): int(t) for t in chosen}

    def root(t):
        while parent[t] != t:
            parent[t] = parent[parent[t]]
            t = parent[t]
        return t

    held: dict = {}
    for t in parent:
        a, b, c = (int(v) for v in tri[t])
        for edge in ((a, b), (b, c), (c, a)):
            other = held.setdefault((min(edge), max(edge)), t)
            parent[root(t)] = root(other)
    out: dict = {}
    for t in parent:
        out.setdefault(root(t), []).append(t)
    return list(out.values())


def _squeeze(pieces, not_checked, faulty):
    """``(rows, patches)``: per patch of cloth cut from a flat pattern that starts
    narrower than ``SQUEEZE`` of it, a report row, and ``(object, percent,
    vertices)`` for selecting it. The group's Shrink is part of the rest shape."""
    from .pattern import pattern_threads

    found = []
    for piece in pieces:
        group = piece.group
        if group.object_type != "SHELL" \
                or getattr(piece.assigned, "rest_shape_source", "INITIAL") != "UV_PATTERN":
            continue
        if any(item.parameter in ("shrink-x", "shrink-y") for item in group.material_maps):
            not_checked.append((piece.obj.name, "squeeze under its Shrink map"))
            continue
        yield
        threads = pattern_threads(piece.assigned, piece.obj) * (group.shrink_x, group.shrink_y)
        narrow = _narrowest(piece.points[piece.tri], threads)
        least = min(SQUEEZE_TRIANGLES, len(piece.tri))
        # A triangle off the pattern is refused, and reported as that alone.
        unnoticed = (narrow < SQUEEZE) & ~getattr(piece, "off_pattern", np.zeros(len(piece.tri), bool))
        for patch in _patches(piece.tri, np.flatnonzero(unnoticed)):
            if len(patch) < least:
                continue
            worst = sorted(patch, key=lambda t: narrow[t])
            faulty["squeezed"].extend(
                piece.points[piece.tri[worst[:max(start_marks.MAX_MARKS - len(faulty["squeezed"]), 0)]]].tolist())
            percent = round(100.0 * float(narrow[worst[0]]), 1)
            found.append(({
                "object": piece.obj.name,
                "count": len(patch),
                "triangles_total": int(len(piece.tri)),
                "to_percent": percent,
                "place": [round(float(x), 4) for x in _to_blender(piece.points[piece.tri[worst[0]]].mean(axis=0))],
                "triangles": [int(t) for t in worst[:MAX_TRIANGLES]],
                "vertices": [int(v) for v in piece.tri[worst[0]]],
            }, (piece.obj.name, percent, np.unique(piece.tri[patch]).tolist())))
    found.sort(key=lambda f: f[0]["to_percent"])
    return [row for row, _ in found], [patch for _, patch in found]


def _refused(pieces, base, label) -> list:
    """The pieces the build would refuse for a welded seam under a moving rest
    shape, as ``{"object", "why"}``."""
    from .encoder.mesh import rest_shape_configured

    moved = np.flatnonzero(label != np.arange(base[-1]))
    welded = {int(k) for k in np.searchsorted(base, np.concatenate([moved, label[moved]]), side="right") - 1}
    return [{"object": piece.obj.name,
             "why": "a welded seam and an animated rest shape: turn the weld off, "
                    "or set its Rest Shape to Starting Pose"}
            for k, piece in enumerate(pieces)
            if k in welded and piece.group.object_type == "SHELL"
            and rest_shape_configured(piece.group, piece.assigned)]


def _unweldable(pieces, base, sets) -> list:
    """The welded seams whose stitches do not start together, by the rule the
    build refuses them by, as ``(report row, picks)``."""
    if not sets:
        return []
    points = np.concatenate([p.points for p in pieces])
    edges = np.concatenate([shortest_edge(p.points, p.tri) for p in pieces])
    found = []
    for a, b, source, target in sets:
        over, apart, edge = stitches_apart(points[source], edges[source], points[target], edges[target])
        if not len(over):
            continue
        worst = over[np.argmax(apart[over] / edge[over])]
        names = pieces[a].obj.name, pieces[b].obj.name
        picks: dict = {}
        for k, ends in ((a, source[over]), (b, target[over])):
            picks.setdefault(pieces[k].obj.name, set()).update((ends - base[k]).tolist())
        row = {
            "object": names[0],
            "why": "the welded seam {where}: {count} of {total} stitches do not start together, {gap:.1f} mm "
                   "apart beside a {edge:.1f} mm edge (a quarter is the most). Match the two sides, or "
                   "turn Weld off".format(
                       where=f"in '{names[0]}'" if a == b else f"with '{names[1]}'",
                       count=len(over), total=len(source), gap=1000.0 * float(apart[worst]),
                       edge=1000.0 * float(edge[worst])),
            "stitches": int(len(over)),
            "vertices": {name: sorted(chosen) for name, chosen in picks.items()},
        }
        found.append(row)
    return found


def _loose(context, state, pieces) -> list:
    """The shells joined to nothing while others of their group are sewn, by
    name: no seam, merge pair, stitch edge, tack, trimming or pin."""
    from ..mesh_ops import tack_ops, trim_ops
    from .encoder.mesh import detect_stitch_edges

    entries = [json.loads(pair.cross_stitch_json) for pair in state.merge_pairs if pair.cross_stitch_json]
    entries += tack_ops.encoded(context.scene) + trim_ops.encoded(context.scene)
    shells = [p for p in pieces if p.group.object_type == "SHELL"]
    cloth = {p.uuid for p in shells}
    sewn: set = set()
    held: set = set()
    for entry in entries:
        ends = {entry.get("source_uuid"), entry.get("target_uuid")}
        held |= ends
        if len(ends) == 2 and ends <= cloth:
            sewn |= ends
    # A garment: a group in which some piece is sewn to another.
    garments = {p.group.uuid for p in shells if p.uuid in sewn}
    return [p.obj.name for p in shells
            if p.group.uuid in garments and p.uuid not in held and not p.pinned.any()
            and detect_stitch_edges(p.obj.data) is None]


def _blocked(context, state, pieces, welded, faulty):
    """The stitches a layer lies across the way of, per pair of stitched pieces
    and piece in the way: ``(cannot close, can close)``. A stitch cannot close
    past one of its own two pieces, which it drags along with its end, nor past
    something held still. A third piece that is free is pushed aside."""
    from . import start_blocked

    shells = [p for p in pieces if p.rod is None]
    if not shells:
        return [], []
    base = np.concatenate([[0], np.cumsum([len(p.points) for p in shells])])
    points = np.concatenate([p.points for p in shells])
    # *welded* counts the rods too.
    label = welded if len(shells) == len(pieces) else _welds(context, state, shells, base)
    total = np.zeros_like(points)
    np.add.at(total, label, points)
    points = total[label] / np.bincount(label, minlength=len(points))[label, None]
    tri = np.concatenate([p.tri + base[k] for k, p in enumerate(shells)])
    owner = np.concatenate([np.full(len(p.tri), k) for k, p in enumerate(shells)])
    offset = np.array([p.offset for p in shells])[owner]
    held = np.concatenate([p.still for p in shells])[tri].all(axis=1)
    vertex, weight = start_blocked.stitch_rows(context, shells, base)
    stopped = threading.Event()
    try:
        stitch, barring = yield from stepped.in_thread(
            lambda: start_blocked.blocked(points, tri, owner, offset, vertex, weight, label, stopped),
            # The way along the mesh is measured for each stitch.
            len(vertex) * len(points) // 10)
    finally:
        stopped.set()
    piece_of = np.searchsorted(base, vertex[:, [0, 3]], side="right") - 1
    rows: dict = {}
    for s, t in zip(stitch.tolist(), barring.tolist()):
        a, b, by = int(piece_of[s, 0]), int(piece_of[s, 1]), int(owner[t])
        key = (not (by in (a, b) or held[t]), a, b, by)
        stitches, triangles = rows.setdefault(key, (set(), set()))
        stitches.add(s)
        triangles.add(t)
    out = ([], [])
    for (passable, a, b, by), (stitches, triangles) in sorted(rows.items()):
        marked = faulty.setdefault("in_the_way" if passable else "blocked", [])
        room = max(start_marks.MAX_MARKS - len(marked), 0)
        marked.extend(points[tri[sorted(triangles)[:room]]].tolist())
        picks: dict = {}
        chosen = vertex[sorted(stitches)][weight[sorted(stitches)] > 0.2]
        for v in [*chosen.tolist(), *tri[sorted(triangles)].ravel().tolist()]:
            k = int(np.searchsorted(base, v, side="right")) - 1
            picks.setdefault(shells[k].obj.name, set()).add(int(v - base[k]))
        out[passable].append({"source": shells[a].obj.name, "target": shells[b].obj.name, "by": shells[by].obj.name,
                    "stitches": len(stitches), "rows": sorted(stitches)[:MAX_PAIRS],
                    "vertices": {name: sorted(found) for name, found in picks.items()}})
    return out


def _eased(pieces, over) -> list:
    """The groups whose cloth is over its Strain Limit by no more than Ease In
    takes, and that do not ease in yet."""
    from ..models.material_maps import eases_in
    from .pattern import EASE_IN_LIMIT

    worst: dict = {}
    group = {p.obj.name: p.group for p in pieces}
    for row in over:
        g = group[row["object"]]
        if not eases_in(g):
            worst[g.uuid] = max(worst.get(g.uuid, 0.0), row["worst_percent"])
    return [uuid for uuid, percent in worst.items() if percent < 100.0 * EASE_IN_LIMIT]


def check_start_pose(context) -> dict:
    """:func:`check_start_pose_steps` run to its end."""
    return stepped.drain(check_start_pose_steps(context))


def check_start_pose_steps(context, job=None):
    """What the scene build would refuse of the start pose. It reads the scene
    as it stands and never steps the timeline: a step would undo every change
    that is not keyed. So it answers on the starting frame only. It yields
    between objects and while the triangles are judged (``core.stepped``), and
    changes nothing before its end."""
    from ..models.groups import get_addon_data
    from .encoder import resolve_start_frame
    from .utils import has_animated_mesh_data
    from .uuid_registry import object_index

    scene = context.scene
    state = get_addon_data(scene).state
    not_checked: list = []
    faulty: dict = {"off_pattern": [], "over_strain": [], "too_close": [], "squeezed": [], "refused": []}
    signatures: dict = {}
    start = resolve_start_frame(state)
    if scene.frame_current != start or scene.frame_subframe != 0.0:
        raise ValueError(iface_(
            "Go to frame {frame}: the start pose is checked as the timeline shows it"
        ).format(frame=start))
    pieces = yield from _piece_steps(context, state, not_checked, signatures)
    if not pieces:
        raise ValueError(iface_("No mesh in an active Shell, Solid or Static group to check"))
    if job is not None:
        job.progress = 0.3
    off, over = yield from _strain(pieces, context, state, not_checked, faulty)
    squeezed, patches = yield from _squeeze(pieces, not_checked, faulty)
    base = np.concatenate([[0], np.cumsum([len(p.points) for p in pieces])])
    # Read once: every reader below parses the stored stitch of each seam.
    sets = list(_weld_sets(context, state, pieces, base))
    yield
    welded = _solved_as(sets, base)
    refused = _refused(pieces, base, welded) + _unweldable(pieces, base, sets)
    yield
    # The lengths find each object by its UUID, from one walk of the file a slice.
    refused += yield from stepped.sliced(
        start_gap.unsolvable(context, state, pieces, start, faulty, not_checked), object_index)
    yield
    refused += yield from start_gap.short_edges(state, pieces, welded, base, faulty)
    yield
    loose = _loose(context, state, pieces)
    yield
    blocked, in_the_way = yield from _blocked(context, state, pieces, welded, faulty)
    short = _short_segments(pieces, faulty)
    if job is not None:
        job.progress = 0.4
    yield
    crossing, close = yield from _contacts(pieces, base, welded, faulty)
    close = short + close
    counts = {"crossing": sum(r["count"] for r in crossing),
              "too_close": sum(r["count"] for r in close),
              "off_pattern": sum(r["count"] for r in off),
              "over_strain": sum(r["count"] for r in over),
              "squeezed": len(squeezed),
              "refused": len(refused),
              "blocked": sum(row["stitches"] for row in blocked),
              "in_the_way": sum(row["stitches"] for row in in_the_way)}
    # Tested as shown, which is not an untested thing: said, and no more.
    notes = [f"{piece.obj.name}: an unkeyed change on it is replaced by its animation at Transfer"
             for piece in pieces if _moving(piece.obj) or has_animated_mesh_data(piece.obj)]
    if len(state.invisible_colliders):
        not_checked.append(("invisible colliders", "walls and spheres"))
    start_marks.put(scene, start, signatures, {**counts, "not_checked": len(not_checked)}, [
        {"type": f"start_{kind}", "count": count,
         # The check works in the solver's axes; the overlay draws Blender's.
         "tris": [[_to_blender(corner) for corner in tri] for tri in faulty[kind]]}
        # Drawn in this order: a crossing on top of the other two.
        for kind, count in sorted(counts.items(), key=lambda kv: kv[0] == "crossing") if count],
        _eased(pieces, over), patches,
        [(row.get("pick", "stitches"), row["object"], list(row["vertices"].items()))
         for row in refused if "vertices" in row]
        + [("loose", name, [(name, None)]) for name in loose]
        + [("blocked", row["by"], list(row["vertices"].items())) for row in blocked]
        + [("in_the_way", row["by"], list(row["vertices"].items())) for row in in_the_way])
    return {
        # Squeezed cloth builds and runs, and is often meant (a gather, an
        # eased cap): it is said and is no fault.
        "clean": not (crossing or close or off or over or refused or blocked or not_checked),
        "checked_objects": [p.obj.name for p in pieces],
        "crossing": crossing[:MAX_PAIRS],
        "crossing_pairs_total": len(crossing),
        "too_close": close[:MAX_PAIRS],
        "too_close_pairs_total": len(close),
        "off_pattern": off[:MAX_PAIRS],
        "over_strain": over[:MAX_PAIRS],
        "squeezed": squeezed[:MAX_PAIRS],
        "refused": refused,
        "loose": loose,
        "blocked": blocked,
        "in_the_way": in_the_way,
        "not_checked": [f"{name}: {why}" for name, why in not_checked],
        "not_checked_names": list(dict.fromkeys(name for name, _ in not_checked)),
        "remeshed_solids": [name for name, why in not_checked if why == _REMESHED],
        "notes": notes,
    }


def summary(report: dict) -> str:
    """One line for the panel's report."""
    if report["clean"]:
        if report["squeezed"]:
            return iface_("Start pose: clean. {squeezed} squeezed patches, down to {worst}%").format(
                squeezed=len(report["squeezed"]), worst=round(report["squeezed"][0]["to_percent"]))
        if report["in_the_way"]:
            row = report["in_the_way"][0]
            return iface_("Start pose: clean. {count} stitches pass {by}, which can move aside").format(
                count=sum(r["stitches"] for r in report["in_the_way"]), by=row["by"])
        if report["loose"]:
            return iface_("Start pose: clean. Not sewn to anything: {names}").format(
                names=", ".join(report["loose"][:MAX_NAMED]))
        return iface_("Start pose: nothing found in {count} objects").format(
            count=len(report["checked_objects"]))
    names = report["not_checked_names"]
    unchecked = ", ".join(names[:MAX_NAMED]) + (", ..." if len(names) > MAX_NAMED else "")
    if report["refused"]:
        return iface_("Start pose: Transfer would refuse {name}: {why}").format(
            name=report["refused"][0]["object"], why=report["refused"][0]["why"])
    if report["blocked"]:
        row = report["blocked"][0]
        return iface_("Start pose: blocked stitches: {source} to {target}, {count} stitches, by {by}").format(
            source=row["source"], target=row["target"], count=row["stitches"], by=row["by"])
    kinds = ("crossing", "too_close", "off_pattern", "over_strain", "squeezed")
    if not any(report[kind] for kind in kinds):
        if report["remeshed_solids"]:
            return iface_(
                "Start pose: not fully checked: {names}. Set the Tetrahedralizer of "
                "{solids} to TetGen to have it checked"
            ).format(names=unchecked, solids=", ".join(report["remeshed_solids"][:MAX_NAMED]))
        return iface_("Start pose: not fully checked: {names}").format(names=unchecked)
    counts = {
        "crossing": sum(r["count"] for r in report["crossing"]),
        "close": sum(r["count"] for r in report["too_close"]),
        "off": sum(r["count"] for r in report["off_pattern"]),
        "over": sum(r["count"] for r in report["over_strain"]),
        "squeezed": len(report["squeezed"]),
    }
    if not names:
        return iface_(
            "Start pose: {crossing} crossing, {close} too close, {off} off the pattern, "
            "{over} over the Strain Limit, {squeezed} squeezed patches"
        ).format(**counts)
    return iface_(
        "Start pose: {crossing} crossing, {close} too close, {off} off the pattern, "
        "{over} over the Strain Limit, {squeezed} squeezed patches; not fully checked: {names}"
    ).format(names=unchecked, **counts)
