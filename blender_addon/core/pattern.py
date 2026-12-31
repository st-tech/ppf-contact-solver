# File: pattern.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Flat patterns: the rest shape of a cloth piece read from a UV map.
#
# A tailor cuts flat pieces and lets seams, darts and ease make the shape. An
# object whose Rest Shape is Flat Pattern (UV Map) is cut the same way: the UV
# map, times a scale in meters per UV unit, is the piece as it lies on the
# table, and where the object stands in the scene is only where it starts. Each
# edge is as long as in the UV map, so the pieces of a seam have drafted
# lengths and the ease between them is what was drafted.
#
# The maths is plain numpy; ``read_pattern`` reads the mesh and names what a UV
# map cannot be used for.

from __future__ import annotations

import hashlib
from typing import Callable, NamedTuple

import numpy as np

from ..i18n.text import iface_
from . import edit_sync
from .grain import thread_strain, thread_uv
from .numpy_mesh_utils import loop_vertex_indices

# Two UV positions of one vertex are the same when they are this close, as a
# fraction of the piece's size: UVs are 32-bit floats.
UV_TOLERANCE = 1e-5

# A triangle whose narrowest extent is below this fraction of its widest has no
# usable rest shape (the solver's REST_SHAPE_EXCLUDE_RATIO).
THIN_RATIO = 0.01

# An edge may start between these multiples of its pattern length. Past them the
# scale is wrong or the piece is placed far from the shape it is sewn into.
START_STRETCH = (0.5, 2.0)

# The most a triangle past its Strain Limit may be stretched over its pattern
# for Ease In to draw it in: nothing larger has been solved.
EASE_IN_LIMIT = 0.5

# A piece whose points are closer to one plane than this much of its size is flat.
_FLAT = 1e-3

# The UV map that keeps the shape a flat piece was cut in.
CUT_MAP = "Cut"


# The patterns read last, by (object, UV map): ``(digest of everything the
# result depends on, positions, triangles)``. A panel reads them every few
# seconds, and checking a UV map costs far more than comparing its digest.
_read: dict = {}
_READ_MOST = 128


class PatternError(ValueError):
    """Why a UV map is not a pattern, in words for the artist."""


def split_vertices(corner_vertex, corner_uv, vertex_count):
    """``(uv, split)``: the UV position of each vertex, and the vertices that
    have more than one (a UV seam inside the piece). A vertex of no face has
    ``nan``."""
    corner_vertex = np.asarray(corner_vertex, dtype=np.int64)
    corner_uv = np.asarray(corner_uv, dtype=np.float64).reshape(-1, 2)
    lo = np.full((vertex_count, 2), np.inf)
    hi = np.full((vertex_count, 2), -np.inf)
    np.minimum.at(lo, corner_vertex, corner_uv)
    np.maximum.at(hi, corner_vertex, corner_uv)
    size = float(np.ptp(corner_uv, axis=0).max()) if len(corner_uv) else 0.0
    used = np.isfinite(lo).all(axis=1)
    split = used & ((hi - lo).max(axis=1, initial=0.0, where=used[:, None])
                    > UV_TOLERANCE * max(size, 1e-30))
    uv = np.full((vertex_count, 2), np.nan)
    uv[used] = 0.5 * (lo[used] + hi[used])
    return uv, np.flatnonzero(split)


def signed_areas(points, tri):
    """Twice the signed area of each triangle of 2D *points*."""
    a, b, c = (points[tri[:, k]] for k in range(3))
    u, v = b - a, c - a
    return u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]


def thin_triangles(points, tri):
    """The triangles of 2D *points* with no area worth the name."""
    a, b, c = (points[tri[:, k]] for k in range(3))
    sv = np.linalg.svd(np.stack([b - a, c - a], axis=2), compute_uv=False)
    return np.flatnonzero(~(sv[:, 1] >= THIN_RATIO * sv[:, 0]) | ~(sv[:, 0] > 0.0))


def pattern_islands(tri, vertex_count):
    """A part number per triangle, or per edge: those sharing a vertex are one part."""
    label = np.arange(vertex_count)
    while True:
        low = label[tri].min(axis=1)
        new = label.copy()
        for k in range(tri.shape[1]):
            np.minimum.at(new, tri[:, k], low)
        new = new[new]
        if np.array_equal(new, label):
            return label[tri[:, 0]]
        label = new


def folded_triangles(area, part):
    """The triangles turned over against the rest of their part: a UV map that
    overlaps itself along a fold. A part lying wholly face down is one piece
    turned over, which is no fold."""
    turned = np.zeros(int(part.max()) + 1 if len(part) else 0)
    np.add.at(turned, part, np.sign(area))
    # The right side is the one most triangles show, face up on a tie.
    side = np.where(turned < 0.0, -1.0, 1.0)
    return np.flatnonzero(np.sign(area) != side[part])


def flat_positions(uv, tri, area, part, scale):
    """The pattern as ``(N, 3)`` positions in meters, on the plane z = 0. A
    part drawn face down is turned over, so that every triangle runs the way it
    does on the cloth and its grain is read on the right side."""
    out = np.zeros((len(uv), 3))
    out[:, :2] = uv * float(scale)
    down = np.unique(tri[area < 0.0])
    out[down, 0] *= -1.0
    return out


def edge_stretch(start, rest, tri):
    """``(edges, ratio)``: the edges of the triangles, and how long each starts
    against its length in the pattern."""
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    edges = np.sort(edges.astype(np.int64), axis=1)
    # One number per edge sorts as the pair does, and far faster than the pairs.
    count = len(rest)
    keys = np.unique(edges[:, 0] * count + edges[:, 1])
    edges = np.stack([keys // count, keys % count], axis=1)
    now = np.linalg.norm(start[edges[:, 0]] - start[edges[:, 1]], axis=1)
    cut = np.linalg.norm(rest[edges[:, 0]] - rest[edges[:, 1]], axis=1)
    return edges, now / cut


def principal_stretch(start, rest, tri):
    """The largest stretch of each triangle in any direction, its start against
    its pattern."""
    def sides(x):
        return np.stack([x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]], axis=2)

    cut = sides(np.asarray(rest, dtype=np.float64)[:, :2])
    now = sides(np.asarray(start, dtype=np.float64))
    return np.linalg.svd(now @ np.linalg.inv(cut), compute_uv=False)[:, 0]


def worst_edge(ratio):
    """The edge farthest from its pattern length, longer or shorter."""
    return int(np.argmax(np.abs(np.log(np.maximum(ratio, 1e-30)))))


def pattern_layer(mesh, name):
    """The UV map *name* of *mesh*, the active one when *name* is empty, or
    None."""
    return mesh.uv_layers.get(name) if name else mesh.uv_layers.active


def missing_layer(obj, name):
    """Why *obj* has no such UV map, or None. Reads no vertex, so a panel may
    ask while drawing."""
    if obj is None or obj.type != "MESH":
        return iface_("A flat pattern needs a mesh object")
    if pattern_layer(obj.data, name) is not None:
        return None
    if name:
        return iface_("'{object}' has no UV map named '{name}'").format(object=obj.name, name=name)
    return iface_("'{object}' has no UV map to cut it from").format(object=obj.name)


def corner_uvs(obj, name) -> np.ndarray:
    """The UV map *name* of the mesh *obj* at each face corner, ``(L, 2)``, as
    the last ``edit_sync.sync`` wrote it."""
    with edit_sync.edited_mesh(obj) as mesh:
        uv = np.empty(2 * len(mesh.loops), dtype=np.float32)
        mesh.uv_layers[name].uv.foreach_get("vector", uv)
    return uv.reshape(-1, 2)


def read_pattern(obj, name, scale):
    """The flat pattern of *obj* from its UV map *name* (empty: the active one)
    at *scale* meters per UV unit: ``(positions (N, 3) in meters, triangles)``.

    Raises :class:`PatternError` naming the object for a missing UV map, a
    vertex with more than one UV position, a triangle with no area and one
    turned over against its neighbors.
    """
    from .numpy_mesh_utils import loop_triangle_indices

    why = missing_layer(obj, name)
    if why is not None:
        raise PatternError(why)
    mesh = obj.data
    edit_sync.sync(obj)
    layer = pattern_layer(mesh, name)
    corner_uv = corner_uvs(obj, layer.name).ravel()
    called = {"object": obj.name, "map": layer.name}
    if not np.isfinite(corner_uv).all():
        raise PatternError(iface_(
            "The UV map '{map}' of '{object}' holds values that are not numbers"
        ).format(**called))
    corner_vertex = loop_vertex_indices(mesh)
    tri = loop_triangle_indices(mesh).astype(np.int64)
    digest = hashlib.blake2b(f"{len(mesh.vertices)} {float(scale)!r}".encode())
    for array in (corner_uv, corner_vertex, tri):
        digest.update(f" {len(array)} ".encode())
        digest.update(array.tobytes())
    slot, digest = (obj.name_full, layer.name), digest.digest()
    found = _read.get(slot)
    if found is not None and found[0] == digest:
        return found[1].copy(), found[2].copy()
    uv, split = split_vertices(corner_vertex, corner_uv, len(mesh.vertices))
    if len(split):
        raise PatternError(iface_(
            "The UV map '{map}' of '{object}' is cut inside the piece: vertex {vertex} and "
            "{more} more lie in two places. Split the object along the cut and sew it with a "
            "seam, or unwrap it in one piece"
        ).format(vertex=int(split[0]), more=len(split) - 1, **called))
    loose = np.flatnonzero(np.isnan(uv[:, 0]))
    if len(loose):
        raise PatternError(iface_(
            "Vertex {vertex} of '{object}' belongs to no face, so the UV map '{map}' does "
            "not place it"
        ).format(vertex=int(loose[0]), **called))
    thin = thin_triangles(uv, tri)
    if len(thin):
        raise PatternError(iface_(
            "The UV map '{map}' of '{object}' squashes {count} triangles flat, such as the "
            "one on vertices {vertices}; unwrap the piece again"
        ).format(count=len(thin), vertices=", ".join(str(v) for v in tri[thin[0]]), **called))
    area, part = signed_areas(uv, tri), pattern_islands(tri, len(uv))
    folded = folded_triangles(area, part)
    if len(folded):
        raise PatternError(iface_(
            "The UV map '{map}' of '{object}' folds over itself: {count} triangles are "
            "turned over, such as the one on vertices {vertices}; unwrap the piece again"
        ).format(count=len(folded), vertices=", ".join(str(v) for v in tri[folded[0]]), **called))
    flat = flat_positions(uv, tri, area, part, scale)
    if len(_read) >= _READ_MOST:
        _read.clear()
    _read[slot] = (digest, flat, tri)
    return flat.copy(), tri.copy()


def flat_cut(points, tri, corner_uv=None):
    """The outline ``(N, 2)`` in meters of a piece that lies flat, as it lies, or
    None when it is bent, folded or has a vertex on no face.

    Its grain stays: the pattern's X runs the way U does in *corner_uv*
    ``(T, 3, 2)``, the map the grain was read from, and None comes back when that
    map turns within the piece. Without one the warp runs up the piece as it stands,
    or along its longer side where it lies on the floor."""
    points, tri = np.asarray(points, dtype=np.float64), np.asarray(tri, dtype=np.int64)
    if not len(tri) or len(np.unique(tri)) != len(points):
        return None
    a, b, c = (points[tri[:, k]] for k in range(3))
    cross = np.cross(b - a, c - a)
    area = np.linalg.norm(cross, axis=1)
    normal = cross.sum(axis=0)
    if np.linalg.norm(normal) < 1e-12:
        return None
    normal /= np.linalg.norm(normal)
    size = float(np.ptp(points, axis=0).max())
    high = (points - points.mean(axis=0)) @ normal
    if np.abs(high).max() > _FLAT * size or (cross @ normal < 0.99 * area).any():
        return None
    along = None
    if corner_uv is not None:
        uv = np.asarray(corner_uv, dtype=np.float64)
        u, v = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
        turn = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        fine = np.abs(turn) > 1e-14
        if fine.any():
            way = ((b - a) * v[:, 1:2] - (c - a) * u[:, 1:2])[fine] * np.sign(turn[fine])[:, None]
            way /= np.maximum(np.linalg.norm(way, axis=1), 1e-30)[:, None]
            along = (way * area[fine][:, None]).sum(axis=0) / area[fine].sum()
            if np.linalg.norm(along) < 0.99:
                return None
    if along is None:
        along = np.array([0.0, 1.0, 0.0])
        if abs(normal[1]) > 0.99:
            wide = np.ptp(points, axis=0)
            along = np.array([1.0, 0.0, 0.0]) if wide[0] >= wide[2] else np.array([0.0, 0.0, 1.0])
    along -= (along @ normal) * normal
    along /= np.linalg.norm(along)
    flat = np.stack([points @ along, points @ np.cross(normal, along)], axis=1)
    return flat - flat.min(axis=0)


def triangle_uvs(obj, name=""):
    """``(triangles, uv (T, 3, 2))`` of a mesh object by its UV map *name* (empty:
    the active one), with ``[]`` for *uv* when it has none, in Edit Mode too."""
    from .numpy_mesh_utils import loop_triangle_indices

    mesh = obj.data
    edit_sync.sync(obj)
    tri = loop_triangle_indices(mesh)
    layer = pattern_layer(mesh, name)
    if layer is None:
        return tri, []
    loops = np.empty(3 * len(tri), dtype=np.int32)
    mesh.loop_triangles.foreach_get("loops", loops)
    return tri, corner_uvs(obj, layer.name)[loops].reshape(-1, 3, 2)


def _new_uv_map(obj, name, places) -> bool:
    """Give *obj* the UV map *name* with each vertex at its row of *places*, or
    return False when the mesh has no room for one. In Edit Mode it is written to
    the edit, for the mesh would only get an empty one."""
    mesh = obj.data
    if obj.mode == "EDIT":
        import bmesh  # pyright: ignore

        if len(mesh.uv_layers) >= 8:
            return False
        edited = bmesh.from_edit_mesh(mesh)
        layer = edited.loops.layers.uv.new(name)
        for face in edited.faces:
            for loop in face.loops:
                loop[layer].uv = places[loop.vert.index]
        bmesh.update_edit_mesh(mesh, loop_triangles=False, destructive=False)
        return True
    layer = mesh.uv_layers.new(name=name, do_init=False)
    if layer is None:
        return False
    layer.uv.foreach_set("vector", places[loop_vertex_indices(mesh)].astype(np.float32).ravel())
    return True


class KeptCut(NamedTuple):
    """What :func:`keep_flat_cut` did."""

    state: str          # "made", "has" (it had one) or "not_flat"
    uv_map: str = ""    # the map made
    why: str = ""       # why it is "not_flat", for the artist
    back: Callable[[], None] | None = None      # takes a "made" one back


def keep_flat_cut(obj, assigned, rest=True) -> KeptCut:
    """Keep the shape the flat piece *obj* lies in as the pattern it is cut from: a
    UV map in meters, warp along U. *assigned* is its entry in a Shell group.

    With *rest* its Rest Shape becomes that map; one that was chosen stays. Without,
    the map only gives the directions of the threads, and any UV map will do. The
    piece is not moved, the map shown stays the active one, and the caller's undo
    step covers it."""
    from .transform import world_matrix

    mesh = obj.data
    if assigned.rest_shape_source != "INITIAL" or (not rest and len(mesh.uv_layers)):
        return KeptCut("has")
    edit_sync.sync(obj)
    points = np.empty(3 * len(mesh.vertices), dtype=np.float32)
    mesh.vertices.foreach_get("co", points)
    place = np.array(world_matrix(obj), dtype=np.float64)
    points = points.reshape(-1, 3) @ place[:3, :3].T + place[:3, 3]
    tri, corner = triangle_uvs(obj)
    if flat_cut(points, tri) is None:
        return KeptCut("not_flat", why=iface_("'{name}' does not lie flat").format(name=obj.name))
    flat = flat_cut(points, tri, corner if len(corner) else None)
    if flat is None:
        return KeptCut("not_flat", why=iface_("The threads of '{name}' turn within its UV map").format(name=obj.name))
    taken = {a.name for a in mesh.attributes}
    name = next(n for n in (CUT_MAP, *(f"{CUT_MAP} {k}" for k in range(2, 100))) if n not in taken)
    shown = mesh.uv_layers.active_index if len(mesh.uv_layers) else -1
    if not _new_uv_map(obj, name, flat):
        return KeptCut("not_flat", why=iface_("'{name}' has no room for another UV map").format(name=obj.name))
    if shown >= 0:
        mesh.uv_layers.active_index = shown
    before = assigned.pattern_uv_map, assigned.pattern_scale
    if rest:
        assigned.pattern_uv_map, assigned.pattern_scale = name, 1.0
        assigned.rest_shape_source = "UV_PATTERN"

    def back():
        if rest:
            assigned.rest_shape_source = "INITIAL"
            assigned.pattern_uv_map, assigned.pattern_scale = before
        mesh.uv_layers.remove(mesh.uv_layers[name])

    return KeptCut("made", name, "", back)


def lay_threads(obj, assigned) -> KeptCut:
    """See that a woven cloth can be made of *obj*, whose entry in a Shell group is
    *assigned*: it has a UV map with the directions of its threads, or lies flat and
    gets one (:func:`keep_flat_cut`). "not_flat" comes with what is missing."""
    mesh = obj.data
    pattern = assigned.rest_shape_source == "UV_PATTERN"
    if not len(mesh.uv_layers) and mesh.library is not None:
        return KeptCut("not_flat", why=iface_("'{name}' has no UV map").format(name=obj.name))
    cut = keep_flat_cut(obj, assigned, rest=False)
    if cut.state == "not_flat":
        return cut._replace(why=iface_("'{name}' is curved and has no UV map").format(name=obj.name))
    if cut.state == "has":
        # The first edge of each triangle is what the solver reads the warp from.
        uv = np.asarray(triangle_uvs(obj, assigned.pattern_uv_map if pattern else "")[1]).reshape(-1, 3, 2)
        if not len(uv) or not (np.linalg.norm(uv[:, 1] - uv[:, 0], axis=1) > 0.0).all():
            return KeptCut("not_flat", why=iface_("The UV map of '{name}' is empty in places").format(name=obj.name))
    return cut


def assigned_pattern(assigned, obj):
    """:func:`read_pattern` with the settings of *assigned*."""
    return read_pattern(obj, assigned.pattern_uv_map, assigned.pattern_scale)


def pattern_threads(assigned, obj):
    """The flat pattern as corners along warp and weft, in meters ``(M, 3, 2)``."""
    from .numpy_mesh_utils import loop_triangulate_mesh

    return thread_uv(loop_triangulate_mesh(obj.data, assigned.pattern_uv_map)[1].reshape(-1, 3, 2),
                     assigned.grain_angle) * assigned.pattern_scale


def refuse_overstretched_start(obj, start, rest, tri, strain_limit=None, ease_in=False, shear_limit=0.0, threads=None):
    """Refuse a start pose *start* (world positions, meters) far from the
    pattern *rest*, and one past *strain_limit* (a fraction). With *ease_in*
    the cloth may start past the limit by up to ``EASE_IN_LIMIT`` over the
    pattern. Returns ``(vertex, vertex, ratio)`` of the edge farthest from its
    pattern length.

    With a *shear_limit* (degrees) the Strain Limit is one along the threads,
    *threads* being the pattern laid along them (:func:`pattern_threads`)."""
    edges, ratio = edge_stretch(start, rest, tri)
    k = worst_edge(ratio)
    a, b = (int(v) for v in edges[k])
    low, high = START_STRETCH
    if not low <= ratio[k] <= high:
        raise PatternError(iface_(
            "'{object}' starts far from its flat pattern: the edge between vertices {a} and "
            "{b} is {ratio:.2f} times its length in the UV map. Check the Pattern Scale "
            "(meters per UV unit), or place the piece closer to its cut size"
        ).format(object=obj.name, a=a, b=b, ratio=float(ratio[k])))
    if strain_limit or ease_in:
        if shear_limit and not ease_in:
            stretch, shear = thread_strain(np.asarray(start)[tri], threads)
            slanted = np.flatnonzero(shear >= shear_limit)
            if len(slanted):
                i = int(np.argmax(shear))
                raise PatternError(iface_(
                    "'{object}' starts past its Shear Limit: {count} triangles are pushed out of square "
                    "too far, such as the one on vertices {vertices}, by {shear:.1f} degrees. Turn on Ease "
                    "In, place the piece closer to its cut shape, or raise the Shear Limit"
                ).format(object=obj.name, count=len(slanted), vertices=", ".join(str(v) for v in tri[i]),
                         shear=float(shear[i])))
        else:
            stretch = principal_stretch(start, rest, tri)
        allowed = max(strain_limit or 0.0, EASE_IN_LIMIT) if ease_in else strain_limit
        over = np.flatnonzero(stretch >= 1.0 + allowed)
        i = int(np.argmax(stretch))
        if len(over) and ease_in:
            raise PatternError(iface_(
                "'{object}' starts too far from its flat pattern to ease in: {count} "
                "triangles are stretched by more than {allowed:.0f}%, such as the one on "
                "vertices {vertices}, by {stretch:.1f}%. Place the piece closer to its cut size"
            ).format(object=obj.name, count=len(over), allowed=100.0 * allowed,
                     vertices=", ".join(str(v) for v in tri[i]),
                     stretch=100.0 * (float(stretch[i]) - 1.0)))
        if len(over):
            # Ease In is no cure past what it takes.
            text = iface_(
                "'{object}' is stretched {stretch:.1f}% over its cut, past its Strain Limit: {count} "
                "triangles, such as the one on vertices {vertices}. Turn on Ease In, or scale the piece up"
            ) if stretch[i] < 1.0 + EASE_IN_LIMIT else iface_(
                "'{object}' is stretched {stretch:.1f}% over its cut, past its Strain Limit: {count} "
                "triangles, such as the one on vertices {vertices}. Scale the piece up")
            raise PatternError(text.format(object=obj.name, count=len(over),
                     vertices=", ".join(str(v) for v in tri[i]),
                     stretch=100.0 * (float(stretch[i]) - 1.0)))
    return a, b, float(ratio[k])


def touches(uv, middle, half) -> np.ndarray:
    """Which of the triangles *uv* (``(N, 3, 2)``) share a spot with the rectangle round
    *middle* that reaches *half* to each side. Two such shapes are apart only if they are
    along x, y or square to a side of the triangle."""
    at = np.asarray(uv, dtype=np.float64) - middle
    # A corner each: ``max`` over an axis of three takes ten times as long.
    a, b, c = (at[:, k] for k in range(3))
    low, high = np.minimum(np.minimum(a, b), c), np.maximum(np.maximum(a, b), c)
    met = (np.abs(high + low) <= 2.0 * np.asarray(half) + (high - low)).all(axis=1)
    # What lies under something small is a small part of a piece.
    some = np.flatnonzero(met)
    at = at[some]
    for k in range(3):
        side = at[:, (k + 1) % 3] - at[:, k]
        square = np.stack([-side[:, 1], side[:, 0]], axis=1)
        far = np.einsum("nij,nj->ni", at, square)
        reach = np.abs(square) @ half
        met[some] &= (far.min(axis=1) <= reach) & (far.max(axis=1) >= -reach)
    return met
