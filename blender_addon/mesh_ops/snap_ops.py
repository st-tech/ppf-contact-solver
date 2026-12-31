# File: snap_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import json

import numpy as np

import bpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore
from ..i18n.text import iface_, tip_
from mathutils import Vector, kdtree  # pyright: ignore

from ..core import stitch_cache
from ..models.collection_utils import find_merge_pair_index
from ..models.groups import get_addon_data, iterate_active_object_groups, member_memo, member_row, member_rows, pair_supports_cross_stitch
from ..core.uuid_registry import with_object_index
from ..ui.state import get_snap_objects
from ..core.availability import refuse_when_unavailable
from ..core.selected_row import name_key
from ..core.selection import active_object
from ..core.stepped import Job, drain
from ..core.op_reports import told
from ..core.stepped_op import SteppedOperator

# How far a vertex may be from its partner to join a welded seam, as a fraction
# of its shortest edge: the reach the scene build welds within (WELD_REACH in
# frontend/_weld_.py).
_WELD_REACH = 0.25

# Vertices a Python loop handles between two yields, a few milliseconds of work.
_CHUNK = 2000
# Points anchored on the target's triangles between two yields: each takes
# tens of microseconds in Python.
_ANCHOR_CHUNK = 500


def _get_group_type_by_obj(scene, obj):
    from ..core.uuid_registry import get_object_uuid
    group, _row = member_row(scene, get_object_uuid(obj))
    return group.object_type if group is not None else None


def _get_snap_points(scene, obj):
    return drain(_snap_point_steps(scene, obj))


def _snap_point_steps(scene, obj):
    if obj.type == "MESH":
        return (yield from _shipped_world_point_steps(scene, obj))
    if obj.type == "CURVE" and _get_group_type_by_obj(scene, obj) == "ROD":
        from ..core.curve_rod import sample_curve

        vert, _, _ = sample_curve(obj, obj.matrix_world)
        return [Vector(v) for v in vert]
    raise ValueError(
        f"Object '{obj.name}' is not supported for snapping. "
        "Only meshes and curve rods are supported."
    )


def _shipped_world_points(scene, obj):
    return drain(_shipped_world_point_steps(scene, obj))


def _shipped_world_point_steps(scene, obj):
    """World-space positions of a mesh's vertices in the pose the encoder
    ships, one per vertex of ``obj.data`` in its order.

    The snap places the objects and writes stitch indices against the
    deformed surface the artist sees and the solver runs on, so it reads the
    pose the encoder reads: the modifier stack evaluated with the add-on's
    display-only modifiers hidden (a ROD's Wireframe turns an edge-only mesh
    into no vertices at all, and a faced one into different vertices) and cut
    in front of the first topology-changing modifier, or the rest positions
    where no evaluation keeps the vertex count. The indices therefore match
    the vertex buffer the solver receives and the base mesh's edges and
    triangles.
    """
    local = _shipped_local_positions(scene, obj)
    mat = obj.matrix_world
    points = []
    if local is None:
        vertices = obj.data.vertices
        for start in range(0, len(vertices), _CHUNK):
            yield
            stop = min(start + _CHUNK, len(vertices))
            points.extend(mat @ vertices[i].co for i in range(start, stop))
        return points
    for start in range(0, len(local), _CHUNK):
        yield
        points.extend(mat @ Vector(co) for co in local[start:start + _CHUNK])
    return points


def _shipped_local_positions(scene, obj, synced=False):
    """``(N, 3)`` local positions of the pose the encoder ships, or None where
    no evaluation keeps the vertex count (then the rest positions stand).
    *synced*: ``eval_deform_local_positions``."""
    from ..core.pc2 import display_only_modifier_names
    from ..core.utils import eval_deform_local_positions

    return eval_deform_local_positions(
        obj, bpy.context,
        exclude_modifier_names=display_only_modifier_names(
            obj, _get_group_type_by_obj(scene, obj),
        ),
        synced=synced,
    )


def _shipped_world_array(scene, obj, synced=False):
    """``_shipped_world_points`` of a mesh as an ``(N, 3)`` float64 array,
    computed with numpy, bit for bit what ``matrix_world @ co`` gives: the
    products in float32, the sum in float64, the result rounded to float32."""
    import numpy as np

    local = _shipped_local_positions(scene, obj, synced)
    if local is None:
        vertices = obj.data.vertices
        local = np.empty(len(vertices) * 3, dtype=np.float32)
        vertices.foreach_get("co", local)
    co = np.asarray(local, dtype=np.float32).reshape(-1, 3)
    mat = np.array(obj.matrix_world, dtype=np.float32)
    out = np.empty(co.shape, dtype=np.float64)
    for row in range(3):
        acc = (mat[row, 0] * co[:, 0]).astype(np.float64)
        acc += mat[row, 1] * co[:, 1]
        acc += mat[row, 2] * co[:, 2]
        acc += float(mat[row, 3])
        out[:, row] = acc.astype(np.float32)
    return out


def _get_pair_contact_gaps(scene, obj_a, obj_b):
    """Return the per-object contact keep-out distance = contact_gap +
    contact_offset.

    The solver maps ghat=contact_gap, offset=contact_offset (scene.rs). The
    contact barrier between two elements activates at ``ghat + offset`` and
    asserts on a pair starting inside ``offset`` (the minimum separation), where
    both terms SUM the two objects' values; the build contact-offset gate also
    rejects pairs closer than the SUM of the two objects' offsets. So the soft
    stitch must start the closest pair beyond ``(offset_a+offset_b)`` to clear
    both gates, and beyond ``(ghat_a+ghat_b)+(offset_a+offset_b)`` to start
    OUTSIDE the barrier's activation band. Returning ``gap+offset`` per object
    and summing the pair gives that safe separation. The value also seeds the
    cross-stitch search radius.

    Each object is asked for ITS OWN distances, which is what the solver will
    hold it to: in relative mode they follow the object's own size, so two
    objects of one group need not agree."""
    from ..core.encoder.params import object_contact_lengths
    from ..core.uuid_registry import get_object_uuid
    uid_a = get_object_uuid(obj_a)
    uid_b = get_object_uuid(obj_b)

    def gap_of(uid):
        rows = list(member_rows(scene, uid))
        return sum(object_contact_lengths(*rows[-1])) if rows else 0.0

    gap_a = member_memo(("contact gap", scene.session_uid, uid_a), lambda: gap_of(uid_a))
    # An object paired with itself has its gap once.
    return gap_a, 0.0 if uid_a == uid_b else member_memo(("contact gap", scene.session_uid, uid_b), lambda: gap_of(uid_b))


def _apply_world_translation(obj, world_translation):
    if obj.parent is None:
        obj.location += world_translation
        return

    # ``obj.location`` is the translation of ``matrix_basis``, and the object's
    # world position maps it through ``parent.matrix_world @
    # matrix_parent_inverse``. A world translation therefore needs the inverse
    # of THAT combined 3x3, not the parent's alone: for a mesh parented to a
    # scaled rig (an armature imported at 0.01, say) ``matrix_parent_inverse``
    # carries the compensating 100x scale, so omitting it moves the object 100x
    # too far, a 2 cm snap becomes a 2 m fling across the scene.
    basis = (obj.parent.matrix_world @ obj.matrix_parent_inverse).to_3x3()
    obj.location += basis.inverted_safe() @ world_translation


def _closest_point_on_segment(point, a, b):
    """Return the world-space point on segment [a, b] closest to ``point``."""
    ab = b - a
    denom = ab.dot(ab)
    if denom < 1e-20:
        return Vector(a)
    t = (point - a).dot(ab) / denom
    t = max(0.0, min(1.0, t))
    return a + ab * t


def _closest_segment_candidates(source_points, segments):
    """Yield the ``(source, segment)`` index pairs that can be the closest, in
    the order a loop over sources and then segments meets them.

    Comparing every source with every segment in Python froze the UI on two
    long rods. The distances are computed here in bulk and double precision,
    and every pair within the rounding of the single-precision ``Vector``
    arithmetic of the smallest so far is yielded, for the caller to measure as
    it always has, so the pair it picks is the same one. One block of sources
    is held at a time.
    """
    src = np.array(source_points, dtype=np.float64)
    ends = np.array(segments, dtype=np.float64)
    a, ab = ends[:, 0], ends[:, 1] - ends[:, 0]
    denom = np.einsum("ij,ij->i", ab, ab)
    inverse = np.divide(1.0, denom, out=np.zeros_like(denom), where=denom > 0.0)
    finite = np.abs(ends[np.isfinite(ends)])
    extent = max(
        float(finite.max()) if finite.size else 0.0,
        float(np.abs(src[np.isfinite(src)]).max(initial=0.0)),
    )
    margin = 64.0 * float(np.finfo(np.float32).eps) * (1.0 + extent)

    step = max(1, 1_000_000 // len(segments))
    best = np.inf
    for start in range(0, len(src), step):
        rel = src[start:start + step, None, :] - a[None, :, :]
        t = np.clip(np.einsum("ijk,jk->ij", rel, ab) * inverse, 0.0, 1.0)
        rel -= t[:, :, None] * ab[None, :, :]
        dist = np.sqrt(np.einsum("ijk,ijk->ij", rel, rel))
        dist[np.isnan(dist)] = np.inf
        best = min(best, float(dist.min()))
        si, ei = np.nonzero(dist <= best + margin)
        yield from zip((si + start).tolist(), ei.tolist())


def _iter_rod_segments(scene, obj):
    """Yield world-space (p0, p1) endpoint pairs for each rod edge of a ROD
    target, so the closest point on a target edge can be computed: the
    sampled segments of a curve, the edges of a mesh (the segments the
    encoder ships for it)."""
    if obj.type == "CURVE" and _get_group_type_by_obj(scene, obj) == "ROD":
        from ..core.curve_rod import sample_curve

        vert, edges, _ = sample_curve(obj, obj.matrix_world)
        for e in edges:
            yield Vector(vert[int(e[0])]), Vector(vert[int(e[1])])
        return
    pts = _get_snap_points(scene, obj)
    for edge in obj.data.edges:
        yield pts[edge.vertices[0]], pts[edge.vertices[1]]


def _closest_source_target_pair(scene, source_points, target_obj, target_type):
    return drain(_closest_pair_steps(scene, source_points, target_obj, target_type))


def _closest_pair_steps(scene, source_points, target_obj, target_type):
    """Return (source_point, target_point, dist): the globally-closest pair
    between the SOURCE object's points *source_points* (as
    ``_get_snap_points`` returns them) and the closest point on the TARGET
    object's nearest feature (edge for ROD targets, triangle for MESH/SOLID
    targets). This is feature-based (closest point on edge/triangle), NOT
    nearest vertex-to-vertex. Returns (None, None, inf) if no pair is found."""
    if not source_points:
        return None, None, float("inf")

    best_src = best_tgt = None
    best_dist = float("inf")

    if target_type == "ROD":
        segments = list(_iter_rod_segments(scene, target_obj))
        if not segments:
            return None, None, float("inf")
        candidates = _closest_segment_candidates(source_points, segments)
        for n, (si, ei) in enumerate(candidates):
            if not n % _CHUNK:
                yield
            src = source_points[si]
            proj = _closest_point_on_segment(src, *segments[ei])
            dist = (src - proj).length
            if dist < best_dist:
                best_dist = dist
                best_src = src
                best_tgt = proj
        return best_src, best_tgt, best_dist

    # MESH / SOLID target: closest point on the nearest triangle, found through
    # a world-space BVH over the target's loop-triangles (O(N log M)). The
    # nearest triangle by surface distance is exactly the minimum the old
    # per-triangle scan picked.
    bvh, _tris, _verts_world = yield from _triangle_bvh_steps(scene, target_obj)
    if bvh is None:
        return None, None, float("inf")
    for n, src in enumerate(source_points):
        if not n % _CHUNK:
            yield
        loc, _normal, idx, dist = bvh.find_nearest(src)
        if idx is None:
            continue
        if dist < best_dist:
            best_dist = dist
            best_src = src
            best_tgt = loc
    return best_src, best_tgt, best_dist


def _vertex_tree_steps(points):
    tree = kdtree.KDTree(len(points))
    for i, point in enumerate(points):
        if not i % _CHUNK:
            yield
        tree.insert(point, i)
    tree.balance()
    return tree


def _closest_vertices_steps(source_points, target_points):
    """The closest vertex of each side and their distance, as
    :func:`_closest_pair_steps` returns its pair: a weld joins vertex to
    vertex, so it is the vertices that must meet."""
    tree = yield from _vertex_tree_steps(target_points)
    best = (None, None, float("inf"))
    for n, point in enumerate(source_points):
        if not n % _CHUNK:
            yield
        found, _index, dist = tree.find(point)
        if found is not None and dist < best[2]:
            best = (point, found, dist)
    return best


def _weld_seam_steps(scene, obj_a, obj_b):
    """The stitch of a welded pair: every vertex of *obj_a* that stands on a
    vertex of *obj_b*, one to one, in the layout of
    :func:`_cross_stitch_steps`. None when no vertex does."""
    from ..core.numpy_mesh_utils import edge_vertex_indices
    from ..core.uuid_registry import get_or_create_object_uuid

    source_points = yield from _snap_point_steps(scene, obj_a)
    target_points = yield from _snap_point_steps(scene, obj_b)
    yield
    at = np.array(source_points, dtype=np.float64).reshape(-1, 3)
    edges = edge_vertex_indices(obj_a.data)
    length = np.linalg.norm(at[edges[:, 0]] - at[edges[:, 1]], axis=1)
    shortest = np.full(len(at), np.inf)
    np.minimum.at(shortest, edges[:, 0], length)
    np.minimum.at(shortest, edges[:, 1], length)
    tree = yield from _vertex_tree_steps(target_points)
    taken = {}
    for si, point in enumerate(source_points):
        if not si % _CHUNK:
            yield
        if not np.isfinite(shortest[si]):
            continue
        _found, ti, dist = tree.find(point)
        if ti is None or dist > _WELD_REACH * shortest[si]:
            continue
        if ti not in taken or dist < taken[ti][0]:
            taken[ti] = (dist, si)
    rows = sorted((si, ti) for ti, (_dist, si) in taken.items())
    if not rows:
        return None
    src_uid = get_or_create_object_uuid(obj_a)
    tgt_uid = get_or_create_object_uuid(obj_b)
    if not src_uid or not tgt_uid:
        return None
    ind = [[si, si, si, ti, ti, ti] for si, ti in rows]
    sources = yield from _point_list_steps(source_points, ind, 0)
    targets = yield from _point_list_steps(target_points, ind, 3)
    return {
        "source_uuid": src_uid,
        "target_uuid": tgt_uid,
        "ind": ind,
        "w": [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]] * len(ind),
        "source_points": sources,
        "target_points": targets,
    }


def _resolve_stitch_source_target(scene, obj_a, obj_b):
    """Mirror the source/target-type determination in
    :func:`_build_explicit_cross_stitch`: pick which of the pair is the stitch
    SOURCE (its vertices are projected) and which is the TARGET, plus the
    target type. Returns (source_obj, target_obj, target_type) or
    (None, None, None) when the pair does not support cross-stitch."""
    type_a = _get_group_type_by_obj(scene, obj_a)
    type_b = _get_group_type_by_obj(scene, obj_b)
    if not pair_supports_cross_stitch(type_a, type_b):
        return None, None, None
    if {type_a, type_b} == {"SHELL", "SOLID"}:
        source_obj = obj_a if type_a == "SHELL" else obj_b
        target_obj = obj_b if type_a == "SHELL" else obj_a
        return source_obj, target_obj, "SOLID"
    if {type_a, type_b} == {"SHELL"}:
        return obj_a, obj_b, "SHELL"
    if {type_a, type_b} == {"ROD", "SHELL"}:
        source_obj = obj_a if type_a == "ROD" else obj_b
        target_obj = obj_b if type_a == "ROD" else obj_a
        return source_obj, target_obj, "SHELL"
    if {type_a, type_b} == {"ROD", "SOLID"}:
        source_obj = obj_a if type_a == "ROD" else obj_b
        target_obj = obj_b if type_a == "ROD" else obj_a
        return source_obj, target_obj, "SOLID"
    if {type_a, type_b} == {"SOLID"}:
        # Solid-solid: project obj_a's surface vertices onto obj_b's surface
        # triangles. Interior vertices are excluded by the distance threshold
        # in the builder (they sit far from the other solid's surface).
        return obj_a, obj_b, "SOLID"
    if "STATIC" in {type_a, type_b}:
        # Dynamic-to-static: the STATIC is always the TARGET and is treated
        # like a SHELL target (plain triangle mesh, 1:1 indices, no
        # re-projection). The dynamic object is the SOURCE; a SOLID source is
        # re-projected onto its tet surface downstream, a SHELL/ROD source
        # passes through. The STATIC must never be the moved object at snap.
        source_obj = obj_b if type_a == "STATIC" else obj_a
        target_obj = obj_a if type_a == "STATIC" else obj_b
        return source_obj, target_obj, "SHELL"
    # ROD-ROD
    return obj_a, obj_b, "ROD"


def _build_target_triangle_bvh(scene, obj):
    return drain(_triangle_bvh_steps(scene, obj))


def _triangle_bvh_steps(scene, obj):
    """World-space BVH over a target mesh's loop-triangles, with parallel
    ``(tris, verts_world)`` tables.

    Returns ``(bvh, tris, verts_world)``, or ``(None, None, None)`` when the
    target is not a mesh or has no triangles. The positions are
    ``_shipped_world_points``: anchors land on the deformed target the solver
    runs on, not the bind pose. ``tris`` is the ``(M, 3)`` list of
    mesh-vertex indices from Blender's loop-triangle tessellation of the base
    mesh (via ``numpy_mesh_utils.loop_triangle_indices``, the split the
    encoder ships), so a ``bvh.find_nearest`` hit indexes the exact triangle
    the solver has.

    Building the tree once and querying it is O(N log M). The previous path
    compared every source point against every target triangle (O(N*M)) and
    froze the UI on dense targets, e.g. a cape against a 50k-triangle collider.
    """
    from mathutils.bvhtree import BVHTree
    from ..core.numpy_mesh_utils import loop_triangle_indices
    if obj.type != "MESH":
        return None, None, None
    verts_world = yield from _shipped_world_point_steps(scene, obj)
    yield
    tris = loop_triangle_indices(obj.data).tolist()
    if not tris:
        return None, None, None
    yield
    bvh = BVHTree.FromPolygons(verts_world, tris, all_triangles=True)
    return bvh, tris, verts_world


def _closest_point_on_triangle(point, p0, p1, p2):
    e1 = p1 - p0
    e2 = p2 - p0
    v0 = point - p0
    d00 = e1.dot(e1)
    d01 = e1.dot(e2)
    d11 = e2.dot(e2)
    d20 = v0.dot(e1)
    d21 = v0.dot(e2)
    denom = d00 * d11 - d01 * d01
    if abs(denom) < 1e-20:
        return None
    beta = (d11 * d20 - d01 * d21) / denom
    gamma = (d00 * d21 - d01 * d20) / denom
    alpha = 1.0 - beta - gamma
    alpha = max(0.0, min(1.0, alpha))
    beta = max(0.0, min(1.0, beta))
    gamma = max(0.0, min(1.0, gamma))
    s = alpha + beta + gamma
    if s > 0.0:
        alpha /= s
        beta /= s
        gamma /= s
    proj = alpha * p0 + beta * p1 + gamma * p2
    return proj, [alpha, beta, gamma]


# Credit: ilisho reported snapped parts drifting (GitHub issue #57) and
# Geetaur that solids and static objects could not be snapped (GitHub issue
# #70).
def _build_explicit_cross_stitch(scene, obj_a, obj_b, threshold):
    return drain(_cross_stitch_steps(scene, obj_a, obj_b, threshold))


def _point_list_steps(points, rows, slot):
    """``[x, y, z]`` of the point each row names in *slot*, as steps."""
    listed = []
    for start in range(0, len(rows), _CHUNK):
        yield
        listed.extend(
            [float(points[row[slot]].x), float(points[row[slot]].y), float(points[row[slot]].z)]
            for row in rows[start:start + _CHUNK]
        )
    return listed


def _stitch_json_steps(stitch: dict):
    """``json.dumps(stitch, separators=(",", ":"))``, one run of rows at a
    time: the encoder holds the interpreter for as long as one call takes."""
    fields = []
    for key, value in stitch.items():
        if isinstance(value, list):
            runs = []
            for start in range(0, len(value), _CHUNK):
                yield
                runs.append(json.dumps(
                    value[start:start + _CHUNK], separators=(",", ":"))[1:-1])
            text = "[" + ",".join(runs) + "]"
        else:
            text = json.dumps(value)
        fields.append(f"{json.dumps(key)}:{text}")
    yield
    return "{" + ",".join(fields) + "}"


def _cross_stitch_steps(scene, obj_a, obj_b, threshold):
    source_obj, target_obj, target_type = _resolve_stitch_source_target(
        scene, obj_a, obj_b,
    )
    if source_obj is None:
        return None

    source_points = yield from _snap_point_steps(scene, source_obj)
    yield
    if target_type == "ROD":
        target_points = yield from _snap_point_steps(scene, target_obj)
        if not source_points or not target_points:
            return None
        kd = kdtree.KDTree(len(target_points))
        for i, point in enumerate(target_points):
            kd.insert(point, i)
        kd.balance()
        ind = []
        w = []
        for si, source_point in enumerate(source_points):
            if not si % _CHUNK:
                yield
            _, ti, dist = kd.find(source_point)
            if dist > threshold:
                continue
            # 6-wide baseline: degenerate source [si, si, si] / [1, 0, 0]
            # and a single target rod vertex ti -> degenerate target bary
            # [ti, ti, ti] / [1, 0, 0]. A SOLID source/target side is
            # re-projected onto its tet surface in the PyO3 decoder.
            ind.append([si, si, si, ti, ti, ti])
            w.append([1.0, 0.0, 0.0, 1.0, 0.0, 0.0])
        if not ind:
            return None
        from ..core.uuid_registry import get_or_create_object_uuid
        src_uid = get_or_create_object_uuid(source_obj)
        tgt_uid = get_or_create_object_uuid(target_obj)
        if not src_uid or not tgt_uid:
            return None
        sources = yield from _point_list_steps(source_points, ind, 0)
        targets = yield from _point_list_steps(target_points, ind, 3)
        return {
            "source_uuid": src_uid,
            "target_uuid": tgt_uid,
            "ind": ind,
            "w": w,
            "source_points": sources,
            "target_points": targets,
        }

    if target_obj.type != "MESH":
        return None

    # World-space BVH over the target loop-triangles: one nearest-triangle
    # query per source point (O(N log M)) replaces the per-source scan over
    # every target triangle that froze the UI on dense targets. The BVH nearest
    # triangle by surface distance is the same minimum the brute force picked;
    # _closest_point_on_triangle then yields the barycentric anchor and the
    # projected target point exactly as before.
    bvh, tris, verts_world = yield from _triangle_bvh_steps(scene, target_obj)
    if bvh is None:
        return None

    ind = []
    w = []
    target_positions = []
    for si, source_point in enumerate(source_points):
        if not si % _ANCHOR_CHUNK:
            yield
        _loc, _normal, idx, dist = bvh.find_nearest(source_point, threshold)
        if idx is None or dist > threshold:
            continue
        tri = tris[idx]
        result = _closest_point_on_triangle(
            source_point, verts_world[tri[0]], verts_world[tri[1]], verts_world[tri[2]],
        )
        if result is None:
            continue
        proj, bary = result
        # 6-wide baseline: degenerate source [si, si, si] / [1, 0, 0] and
        # the snap-time target barycentric on the Blender mesh. A SOLID
        # source/target side is re-projected onto its tet surface in the
        # PyO3 decoder (using source_points / target_points below).
        ind.append([si, si, si, int(tri[0]), int(tri[1]), int(tri[2])])
        w.append([1.0, 0.0, 0.0, float(bary[0]), float(bary[1]), float(bary[2])])
        target_positions.append([float(proj.x), float(proj.y), float(proj.z)])

    if not ind:
        return None
    from ..core.uuid_registry import get_or_create_object_uuid
    src_uid = get_or_create_object_uuid(source_obj)
    tgt_uid = get_or_create_object_uuid(target_obj)
    if not src_uid or not tgt_uid:
        return None
    sources = yield from _point_list_steps(source_points, ind, 0)
    return {
        "source_uuid": src_uid,
        "target_uuid": tgt_uid,
        "ind": ind,
        "w": w,
        "source_points": sources,
        "target_points": target_positions,
    }


def _snap_pair(operator, context, obj_a, obj_b) -> set:
    """:func:`_snap_pair_steps` in one call."""
    return drain(_snap_pair_steps(operator, context, obj_a, obj_b, Job("")))


def _snap_pair_steps(operator, context, obj_a, obj_b, job):
    """Snap ``obj_a`` to ``obj_b`` and (re)build the merge pair entry, as steps.

    The object is moved and the pair written only once: a run canceled or
    failed after the move puts the object back where it was.

    Shared by :class:`OBJECT_OT_SnapToVertices` (driven by the snap-A /
    snap-B dropdowns) and :class:`OBJECT_OT_ResnapMergePair` (driven by
    the active merge-pairs UIList entry). Returns the Blender operator
    return set; reports go through ``operator``.
    """
    state = get_addon_data(context.scene).state

    if not obj_a or not obj_b:
        # [feature] msg:_snap_pair_steps.one_or_both_objects_not_found
        told(operator).report({"ERROR"}, iface_("One or both objects not found"))
        return {"CANCELLED"}

    # A capture, a bake and Render Animation walk the current frame, so where
    # the two objects are now is a pose nobody chose; an encode reads the
    # object the snap moves, and a Resolve run moves both.
    refusal = snap_refusal()
    if refusal:
        told(operator).report({"ERROR"}, refusal)
        return {"CANCELLED"}

    # Blender does not evaluate an object disabled in viewports or excluded
    # from the view layer: its world matrix stays where it was, so the snap
    # moved it and built the stitch from where it had been, with no stitch
    # point left.
    depsgraph = context.evaluated_depsgraph_get()
    for obj in (obj_a, obj_b):
        if not obj.evaluated_get(depsgraph).is_evaluated:
            # [feature] msg:_snap_pair_steps.is_disabled_in_viewports_or_excluded
            told(operator).report({"ERROR"}, iface_(
                "'{name}' is disabled in viewports or excluded from the view "
                "layer, so where it is cannot be read. Enable it first."
            ).format(name=obj.name))
            return {"CANCELLED"}

    # A pair with tailored seams is rebuilt from them: the stitch follows the
    # seams, nothing moves, and no nearest-point search runs.
    from ..core.uuid_registry import get_object_uuid
    from .seam_ops import read_seams, rebuild_pair

    seam_pair_index = find_merge_pair_index(
        state.merge_pairs, get_object_uuid(obj_a), get_object_uuid(obj_b),
    )
    if seam_pair_index >= 0 and read_seams(state.merge_pairs[seam_pair_index]):
        seam_pair = state.merge_pairs[seam_pair_index]
        try:
            rebuild_pair(context.scene, seam_pair)
        except ValueError as exc:
            told(operator).report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        job.wrote = True
        # [feature] msg:_snap_pair_steps.rebuilt_the_stitch_of_and_from
        told(operator).report({"INFO"}, iface_(
            "Rebuilt the stitch of {object_a} and {object_b} from {count} seams"
        ).format(object_a=obj_a.name, object_b=obj_b.name,
                 count=len(read_seams(seam_pair))))
        return {"FINISHED"}

    frame = context.scene.frame_current
    try:
        points_a = yield from _snap_point_steps(context.scene, obj_a)
        job.progress = 0.15
        yield
        points_b = yield from _snap_point_steps(context.scene, obj_b)
        job.progress = 0.3
        yield
    except ValueError as exc:
        told(operator).report({"ERROR"}, str(exc))
        return {"CANCELLED"}

    if not points_a or not points_b:
        # [feature] msg:_snap_pair_steps.could_not_find_snap_points_on
        told(operator).report({"ERROR"}, iface_("Could not find snap points on one or both objects"))
        return {"CANCELLED"}

    # Soft stitch (NOT a weld): find the SOURCE object's vertex whose closest
    # point on the TARGET object's nearest edge/triangle is globally minimal
    # (feature-based, NOT nearest vertex-to-vertex), then position obj_a so that
    # closest source-vertex / target-feature pair starts a small GAP apart,
    # roughly equal to the contact offset. The objects must NOT end coincident
    # or overlapping: a coincident/overlapping start trips a contact-offset
    # assert in the solver, and the soft stitch plus the contact barrier are
    # meant to equilibrate across this small gap rather than be merged.
    source_obj, target_obj, target_type = _resolve_stitch_source_target(
        context.scene, obj_a, obj_b,
    )
    if source_obj is None:
        # [feature] msg:_snap_pair_steps.this_object_pair_does_not_support
        told(operator).report(
            {"ERROR"}, iface_("This object pair does not support stitching"),
        )
        return {"CANCELLED"}

    welds = _pair_welds(context.scene, obj_a, obj_b)

    # Nothing has moved since points_a / points_b were read, so the source's
    # points are one of them rather than a second evaluation of its mesh.
    if welds:
        source_point, target_point, min_distance = yield from _closest_vertices_steps(
            points_a, points_b,
        )
    else:
        source_point, target_point, min_distance = yield from _closest_pair_steps(
            context.scene,
            points_a if source_obj is obj_a else points_b,
            target_obj,
            target_type,
        )
    job.progress = 0.55
    yield
    if source_point is None or target_point is None:
        # [feature] msg:_snap_pair_steps.could_not_find_a_closest_source
        told(operator).report({"ERROR"}, iface_("Could not find a closest source/target feature"))
        return {"CANCELLED"}

    gap_a, gap_b = _get_pair_contact_gaps(context.scene, obj_a, obj_b)
    # SUM the two objects' (gap+offset): the build gate and the runtime barrier
    # both compare against the SUM of the two contact offsets, so the closest
    # pair must start beyond gap_a + gap_b. The 1.1 factor keeps it strictly
    # above the barrier activation band even when contact_gap is ~0 (so it never
    # trips the dist > offset assert), and the 1e-5 floor avoids exact
    # coincidence when an object has no contact params.
    # A welded seam closes: its two sides become one vertex row, which has no
    # contact with itself.
    keep = 0.0 if welds else (gap_a + gap_b) * 1.1 + 1e-5

    # Decide which object to translate. Normally obj_a (the "Object A moves"
    # convention), but a STATIC collider must NEVER be moved: the encoder
    # ships the STATIC's rest-pose geometry and the stitch indices are keyed
    # to it, so translating the STATIC would silently desync its geometry from
    # the stitch. When obj_a is the STATIC, move the other (dynamic) object
    # instead. STATIC-STATIC pairs are rejected by pair_supports_cross_stitch,
    # so the non-STATIC side is always the one to move.
    move_obj = obj_b if _get_group_type_by_obj(context.scene, obj_a) == "STATIC" else obj_a

    # Move ``move_obj`` so the globally-closest source-vertex / target-feature
    # pair ends at distance ``keep`` (a small positive separation), not
    # coincident. The approach vector points from source to target; moving the
    # source toward the target leaves the gap, moving the target toward the
    # source needs the inverse.
    approach = target_point - source_point
    approach_len = approach.length
    # Playback, or a script, can move the frame between two steps, and the
    # positions read so far are of the frame the run began on.
    if context.scene.frame_current != frame:
        # [feature] msg:_snap_pair_steps.the_frame_changed_nothing_was_moved
        told(operator).report({"ERROR"}, iface_("The frame changed; nothing was moved"))
        return {"CANCELLED"}
    before = move_obj.location.copy()
    if approach_len > 1e-9:
        translation = approach - approach.normalized() * keep
        if move_obj is target_obj:
            # The moved object is the target: invert so the target is pulled
            # toward the source instead of the source toward the target.
            translation = -translation
        _apply_world_translation(move_obj, translation)

    written = False
    try:
        if approach_len > 1e-9:
            context.view_layer.update()
        yield

        # Threshold for selecting which source vertices participate in the
        # cross-stitch. Now that the closest pair sits ``keep`` apart, a vertex
        # belongs to the seam only if it is within a couple of contact bands of
        # the target. Key the radius to ``keep`` (the contact-derived gap), NOT
        # the object's size: a mesh-scale radius (a fraction of the bounding-box
        # diagonal) balloons on large sheets and wrongly stitches far corners
        # whose gap is many times offset+gap. The small absolute floor only
        # guards the degenerate case where contact params are ~0 (so ``keep``
        # collapses to ~1e-5); it is far below any real seam spacing.
        threshold = max(2.5 * keep, 1e-4)
        explicit_cross_stitch = yield from (
            _weld_seam_steps(context.scene, obj_a, obj_b) if welds
            else _cross_stitch_steps(
                context.scene, obj_a, obj_b, threshold=threshold,
            )
        )
        stitch_json = ""
        if explicit_cross_stitch:
            # Stamp the source-mesh vertex counts into the JSON so
            # cleanup_stale_merge_pairs can detect a topology edit after
            # snap (changing vertex count) and clear the stale indices.
            if obj_a.type == "MESH":
                explicit_cross_stitch["a_vert_count"] = len(obj_a.data.vertices)
            if obj_b.type == "MESH":
                explicit_cross_stitch["b_vert_count"] = len(obj_b.data.vertices)
            stitch_json = yield from _stitch_json_steps(explicit_cross_stitch)
            # Kept for the panel and the overlay, which would otherwise parse
            # the string whole in the draw that follows.
            facts = yield from stitch_cache.facts_steps(explicit_cross_stitch)
        job.progress = 0.9
        yield

        from ..core.uuid_registry import get_or_create_object_uuid
        uuid_a = get_or_create_object_uuid(obj_a)
        uuid_b = get_or_create_object_uuid(obj_b)
        if not uuid_a or not uuid_b:
            written = True
            # [feature] msg:_snap_pair_steps.cannot_snap_one_or_both_objects
            told(operator).report(
                {"ERROR"},
                iface_("Cannot snap: one or both objects are library-linked (unwritable)"),
            )
            return {"CANCELLED"}
        pair_index = find_merge_pair_index(state.merge_pairs, uuid_a, uuid_b)
        if pair_index >= 0:
            pair_item = state.merge_pairs[pair_index]
        else:
            pair_item = state.merge_pairs.add()
            state.merge_pairs_index = len(state.merge_pairs) - 1
        # A pair found in the other order takes this snap's: the vertex counts
        # stamped in the stitch are read as A's and B's.
        pair_item.object_a = obj_a.name
        pair_item.object_b = obj_b.name
        pair_item.object_a_uuid = uuid_a
        pair_item.object_b_uuid = uuid_b
        pair_item.cross_stitch_json = stitch_json
        if stitch_json:
            stitch_cache.keep(
                stitch_cache.slot_of(context.scene, pair_item), stitch_json, facts,
            )
        written = job.wrote = True
    finally:
        if not written and not job.stale:
            move_obj.location = before

    from ..ui.dynamics.overlay import apply_object_overlays

    apply_object_overlays()

    if welds:
        message = iface_(
            "Closed the seam of {object_a} and {object_b} ({count} vertices to weld)"
        ).format(
            object_a=obj_a.name, object_b=obj_b.name,
            count=len(explicit_cross_stitch["ind"]) if explicit_cross_stitch else 0,
        )
    elif approach_len > 1e-9:
        message = iface_(
            "Stitched {object_a} to {object_b} (was {distance:.4f} apart, positioned at gap {gap:.4g})"
        ).format(object_a=obj_a.name, object_b=obj_b.name, distance=min_distance, gap=keep)
    else:
        # The closest points coincide: there is no direction to move along,
        # so nothing moved and the gap was not applied.
        message = iface_(
            "Stitched {object_a} to {object_b} without moving either: the closest points coincide"
        ).format(object_a=obj_a.name, object_b=obj_b.name)
    told(operator).report({"INFO"}, message)
    return {"FINISHED"}


def _pair_welds(scene, obj_a, obj_b) -> bool:
    """Whether the merge pair these two objects already form is welded."""
    from ..core.uuid_registry import get_object_uuid
    from .merge_ops import pair_welds

    pairs = get_addon_data(scene).state.merge_pairs
    uuid_a, uuid_b = get_object_uuid(obj_a), get_object_uuid(obj_b)
    if not uuid_a or not uuid_b:
        return False
    index = find_merge_pair_index(pairs, uuid_a, uuid_b)
    return index >= 0 and pair_welds(scene, pairs[index])


def snap_refusal() -> str:
    """Why a snap cannot run now, or "".

    A snap reads both objects where they stand at the current frame and moves
    one of them, so it waits for every job :func:`mesh_edit_refusal` names: a
    bake, a capture and Render Animation step the frame, an encode reads the
    object being moved, and a Resolve run moves both. ``scene_job_refusal``,
    which the snap read before, leaves out Render Animation and the encode.
    """
    from .cleaning_ops import mesh_edit_refusal

    return mesh_edit_refusal()


def _frame_job_running(cls) -> bool:
    """Grey a snap button, with the reason, while a job walks the frame."""
    refusal = snap_refusal()
    if refusal:
        cls.poll_message_set(refusal)
    return bool(refusal)


# [node] merge.snap
# [feature] op:object.snap_to_vertices
@refuse_when_unavailable
class OBJECT_OT_SnapToVertices(SteppedOperator, Operator):
    """Snap object A to object B based on nearest vertices"""

    bl_idname = "object.snap_to_vertices"
    bl_label = "Snap A to B"
    bl_options = {"REGISTER", "UNDO"}

    # Each pulldown read lists every object, and Blender polls a button three
    # times a press: in one ``object_index`` block the reads share one walk.
    @classmethod
    @with_object_index
    def poll(cls, context):
        if _frame_job_running(cls):
            return False
        state = get_addon_data(context.scene).state
        # With nothing chosen, which is how it mostly is, no list is read.
        if any(state.get(name_key(prop)) in (None, "", "NONE")
               for prop in ("snap_object_a", "snap_object_b")):
            return False
        return (
            state.snap_object_a != "NONE"
            and state.snap_object_b != "NONE"
            and state.snap_object_a != state.snap_object_b
        )

    def steps(self, context, job):
        from ..core.uuid_registry import get_object_by_uuid, object_index

        state = get_addon_data(context.scene).state
        # Dropdown identifiers are UUIDs (see ui/state.py::get_snap_objects).
        with object_index():
            obj_a = get_object_by_uuid(state.snap_object_a)
            obj_b = get_object_by_uuid(state.snap_object_b)
        return (yield from _snap_pair_steps(self, context, obj_a, obj_b, job))


# [node] action.resnap_merge_pair
# [feature] op:object.resnap_merge_pair
@refuse_when_unavailable
class OBJECT_OT_ResnapMergePair(SteppedOperator, Operator):
    """Re-run snap on the active merge pair to rebuild its stitch
    indices (useful after the addon's curve sampling rule changes or
    after edits that invalidated the cached cross-stitch JSON)."""

    bl_idname = "object.resnap_merge_pair"
    bl_label = "Re-snap"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        if _frame_job_running(cls):
            return False
        state = get_addon_data(context.scene).state
        idx = state.merge_pairs_index
        if not (0 <= idx < len(state.merge_pairs)):
            return False
        pair = state.merge_pairs[idx]
        return bool(pair.object_a_uuid and pair.object_b_uuid)

    def steps(self, context, job):
        from ..core.uuid_registry import get_object_by_uuid

        state = get_addon_data(context.scene).state
        idx = state.merge_pairs_index
        if not (0 <= idx < len(state.merge_pairs)):
            # [feature] msg:OBJECT_OT_ResnapMergePair.no_merge_pair_selected
            told(self).report({"ERROR"}, iface_("No merge pair selected"))
            return {"CANCELLED"}
        pair = state.merge_pairs[idx]
        obj_a = get_object_by_uuid(pair.object_a_uuid)
        obj_b = get_object_by_uuid(pair.object_b_uuid)
        return (yield from _snap_pair_steps(self, context, obj_a, obj_b, job))


# [node] merge.a, merge.b
# [feature] op:object.pick_snap_object
@refuse_when_unavailable
class OBJECT_OT_PickSnapObject(Operator):
    """Set snap object from the active selection"""

    bl_idname = "object.pick_snap_object"
    bl_label = "Pick from Selection"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_PickSnapObject.target
    target: bpy.props.StringProperty(options={'HIDDEN'})  # pyright: ignore  # "A" or "B"

    @classmethod
    def poll(cls, context):
        return active_object(context) is not None

    def execute(self, context):
        from ..core.utils import drawn_only_refusal
        from ..core.uuid_registry import get_object_uuid, get_or_create_object_uuid

        obj = active_object(context)
        state = get_addon_data(context.scene).state
        # The snap enum identifies items by UUID (see ui/state.py::get_snap_objects),
        # and lists every mesh that has one: a mesh is eligible before it is
        # given one, and nothing is stamped on an object that is refused.
        valid = {item[0] for item in get_snap_objects(state, context)}
        refusal = drawn_only_refusal(obj)
        if refusal:
            self.report({"WARNING"}, refusal)
            return {"CANCELLED"}
        if obj.type != "MESH" and get_object_uuid(obj) not in valid:
            # [feature] msg:OBJECT_OT_PickSnapObject.is_not_a_snap_eligible_object
            self.report({"WARNING"}, iface_("'{name}' is not a snap-eligible object").format(name=obj.name))
            return {"CANCELLED"}
        identifier = get_or_create_object_uuid(obj)
        if not identifier:
            # [feature] msg:OBJECT_OT_PickSnapObject.is_not_writable_library_linked
            self.report({"WARNING"}, iface_("'{name}' is not writable (library-linked)").format(name=obj.name))
            return {"CANCELLED"}
        if self.target == "A":
            state.snap_object_a = identifier
        elif self.target == "B":
            state.snap_object_b = identifier
        return {"FINISHED"}


classes = (
    OBJECT_OT_SnapToVertices,
    OBJECT_OT_ResnapMergePair,
    OBJECT_OT_PickSnapObject,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    from ..ui.dynamics.utils import unregister_classes

    unregister_classes(classes)
