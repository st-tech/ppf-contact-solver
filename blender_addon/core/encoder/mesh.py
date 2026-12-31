# File: encoder/mesh.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import hashlib
from contextlib import contextmanager

import numpy as np
from mathutils import Vector  # pyright: ignore

from ..stepped import drain, in_thread
from ...models.groups import decode_vertex_group_identifier, get_addon_data, iterate_object_groups
from ..numpy_mesh_utils import (
    edge_vertex_indices,
    loop_edge_indices,
    loop_vertex_indices,
    mesh_vertex_positions,
    points_through,
)
from ..utils import (
    get_id_fcurves,
    slot_fcurve_bags,
    _may_move,
    eval_deform_local_positions,
    get_vertices_in_group,
    group_pins,
    has_deforming_modifier_stack,
    has_transform_fcurves,
    transform_animation_steps,
    static_mesh_deforms,
    vertex_group_reads,
    vertices_in_any_group,
    pin_group_reads_steps,
    world_matrix,
)
from . import (
    _swap_axes,
    _to_solver,
    check_frame_window,
    op_type_label,
    resolve_start_frame,
)
from .pin import pin_vertex_indices
from ..frame_mark import frame_mark
from .. import edit_record
from ..grain import thread_uv
from .steps import drain, restore_frame, sha256_steps
from ...i18n.text import iface_, join

# Minimal diagonal used for an object with no usable extent: one that does
# not resolve, carries no geometry, or whose vertices all sit at one point.
# A single floor for all three, so a sizeless object always yields the same
# minimal diagonal and the contact gap and offset derived from it stay
# positive rather than reaching the solver as zero or NaN.
MIN_OBJECT_DIAGONAL = 1e-6


@contextmanager
def evaluate_at_start_frame(context, state):
    """Temporarily move the timeline to the starting frame, then restore it.

    Geometry-derived encodings must not depend on where the artist parked
    the playhead. The data payload (vertex buffers) and the param payload
    (each object's bounding-box diagonal, which scales its contact-gap /
    contact-offset) both read live mesh state, which for an animated
    collider changes frame to frame. Evaluating them at the starting frame
    (simulated time zero, see ``resolve_start_frame``) is the single source
    of truth shared by the upload and the later drift check, so
    ``compute_data_hash`` / ``compute_param_hash`` reproduce exactly the
    fingerprint the server stored at upload. Without it, scrubbing the
    timeline silently shrinks an animated object's bounding box and the
    param fingerprint drifts, surfacing as a spurious "Parameters have
    changed since the last transfer" on Run / Resume.
    """
    scene = context.scene
    saved = frame_mark(scene)
    try:
        with _evaluated_objects(context):
            scene.frame_set(resolve_start_frame(state))
            yield
    finally:
        restore_frame(scene, *saved)


def _disable_animation(obj) -> list:
    """The unmuted curves and drivers that animate *obj*'s Disable in
    Viewports, which every ``frame_set`` would apply again."""
    ad = obj.animation_data
    if ad is None:
        return []
    curves = get_id_fcurves(obj) + list(ad.drivers)
    for track in ad.nla_tracks:
        for strip in track.strips:
            if strip.action is not None:
                for bag in slot_fcurve_bags(strip.action, strip.action_slot):
                    curves.extend(bag)
    return [c for c in curves if c.data_path == "hide_viewport" and not c.mute]


@contextmanager
def _evaluated_objects(context):
    """Have Blender evaluate every object in a group while the block runs.

    An object disabled in viewports, or in a collection the view layer leaves
    out, is not evaluated: its ``matrix_world`` and modifiers stay where they
    were last seen, whatever the frame. A collider hidden that way was sent
    frozen although a render shows it move. It is enabled, with the animation
    of the switch muted, and linked to the scene's own collection when the
    view layer lacks it, then put back.
    """
    from ..uuid_registry import object_index, resolve_assigned

    scene = context.scene
    enabled, linked, muted = [], [], []
    try:
        # One walk of the file finds every object of every group.
        with object_index():
            seen = set(context.view_layer.objects) | set(scene.collection.objects)
            for group in iterate_object_groups(scene):
                if not group.active:
                    continue
                for assigned in group.assigned_objects:
                    obj = resolve_assigned(assigned) if assigned.included else None
                    if obj is None:
                        continue
                    curves = _disable_animation(obj)
                    for curve in curves:
                        curve.mute = True
                    muted.extend(curves)
                    if obj.hide_viewport or curves:
                        enabled.append((obj, obj.hide_viewport))
                        obj.hide_viewport = False
                    if obj not in seen:
                        scene.collection.objects.link(obj)
                        linked.append(obj)
                        seen.add(obj)
        if enabled or linked:
            context.view_layer.update()
        yield
    finally:
        for obj in linked:
            scene.collection.objects.unlink(obj)
        for obj, hidden in enabled:
            obj.hide_viewport = hidden
        for curve in muted:
            curve.mute = False
        if enabled or linked:
            # Membership is read from the view layer, which the next caller
            # would otherwise find as it was before the unlink.
            context.view_layer.update()


def _start_frame_eval_local_verts(obj, context, state, object_type):
    """Starting-frame deform-evaluated local verts for *obj*, or ``None``
    in the cases ``eval_deform_local_positions`` lists, where no evaluation
    keeps the base vertex count (caller keeps the rest mesh).

    Honors a deform-only Geometry Nodes / Armature / Lattice stack so
    the solver starts in the shape the artist sees at the starting frame.
    Pinned vertices are included: the decoder integrates a captured pin
    track as deltas from each vertex's INITIAL position, and the captured
    cache's frame-0 row IS the starting-frame deform pose, so initial ==
    cache[0] telescopes to the exact wave (start + (cache[k] - cache[0]) =
    cache[k]). Holding pinned verts at rest instead would shift the whole
    track by the starting-frame displacement. The addon's display-only
    modifiers are hidden (``display_only_modifier_names``), the same set
    Capture Deformation hides, so the cache's row 0 is this pose.
    """
    from ..pc2 import display_only_modifier_names
    return eval_deform_local_positions(
        obj, context,
        exclude_modifier_names=display_only_modifier_names(obj, object_type),
    )


# Credit: c8ff reported the Armature modifier missing from the starting pose
# (GitHub issue #49).
def _shipped_local_verts(obj, context, state, group, rest_verts):
    """The object-local pose *obj* ships at: its starting-frame evaluation, or
    *rest_verts* when no evaluation keeps the vertex count.

    A stack that changes the vertex count is evaluated cut where the output
    cache is placed (``eval_deform_local_positions``), so an Armature or
    Lattice in front of a Subdivision still reaches this pose. Only a
    modifier in front of that cut that changes the count itself leaves
    *rest_verts*, and that fallback leaves every deformer out, so it is
    refused for an object holding a pin with a captured deformation: the
    decoder integrates the captured track from this pose, and the track's row
    0 is the evaluated one.
    """
    eval_verts = _start_frame_eval_local_verts(
        obj, context, state, group.object_type,
    )
    if eval_verts is not None:
        return eval_verts
    from ..uuid_registry import get_or_create_object_uuid
    obj_uuid = get_or_create_object_uuid(obj)
    for pin_item in group_pins(group).get(obj_uuid, ()):
        if getattr(pin_item, "has_captured_anim", False):
            raise ValueError(
                iface_(
                    "Object '{object}' in group '{group}' has a pin with a "
                    "captured deformation, but a modifier on it changes the vertex "
                    "count in front of the cache, where only a modifier the add-on "
                    "does not count as topology-changing can sit (a Fluid domain, "
                    "an Ocean in Generate mode, or a Mesh Sequence Cache of "
                    "different topology), so the pose the capture starts from "
                    "cannot be shipped. Remove or disable that modifier, or clear "
                    "the capture."
                ).format(object=obj.name, group=group.name)
            )
    return rest_verts


@vertex_group_reads()
def compute_mesh_hash(context):
    """Compute a fast hash of mesh topology for validation
    (:func:`mesh_hash_steps` run to its end)."""
    return drain(mesh_hash_steps(context))


def mesh_hash_steps(context):
    """Compute a fast hash of mesh topology for validation, one object per
    step (``steps.drain``).

    Returns a dictionary with hash per group type containing:
    - vertex_count: total vertices across all objects in group
    - triangle_count: total triangles (for STATIC/SHELL/SOLID)
    - edge_count: total edges (for ROD, or pure edges for others)
    - object_count: number of objects in group
    - pin_groups: dictionary of pin vertex group info {group_name: vertex_count}
    """
    scene = context.scene
    hash_data = {}

    for group in [group for group in iterate_object_groups(scene) if group.active]:
        group_hash = {
            "vertex_count": 0,
            "triangle_count": 0,
            "edge_count": 0,
            "object_count": sum(1 for obj in group.assigned_objects if obj.included),
            "pin_groups": {},
            # Per-object hashes of static-deform PC2 sidecars so a re-
            # capture flips the upload hash even though the rest mesh
            # topology stayed identical. Keyed by object UUID, value
            # is (n_frames, n_verts) plus a sha256 of the cache bytes.
            "static_deform": {},
        }

        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            yield
            from ..uuid_registry import resolve_assigned
            obj = resolve_assigned(assigned)
            if obj is None or obj.type not in ("MESH", "CURVE", "CURVES"):
                continue

            if obj.type == "CURVE" and group.object_type == "ROD":
                # Hash based on original curve structure (stable across runs)
                for s in obj.data.splines:
                    n_pts = len(s.bezier_points) if s.type == "BEZIER" else len(s.points)
                    group_hash["vertex_count"] += n_pts
                    group_hash["edge_count"] += max(0, n_pts - 1)
                continue

            if obj.type == "CURVES":
                # Hair Curves: a point is a rod vertex, so the original
                # point and segment counts are the topology.
                from ..hair_curves import point_count, rod_edges
                group_hash["vertex_count"] += point_count(obj)
                group_hash["edge_count"] += len(rod_edges(obj))
                continue

            mesh = obj.data
            group_hash["vertex_count"] += len(mesh.vertices)

            if group.object_type == "ROD":
                # ROD objects only have edges
                group_hash["edge_count"] += len(mesh.edges)
            else:
                # STATIC, SHELL, SOLID have polygons. Count polygons (not
                # loop triangles) so this fingerprint stays stable across
                # the loop_triangles encoder switch: it only needs to flip
                # when topology changes, and a polygon count already does
                # that (it is also more sensitive than a triangle count to
                # a quad->two-tris edit, which leaves the triangle count
                # unchanged). Avoids a spurious one-time "topology changed"
                # warning for every existing quad/N-gon scene on upgrade.
                group_hash["triangle_count"] += len(mesh.polygons)
                # Also count pure edges (stitch edges)
                stitch_data = detect_stitch_edges(mesh)
                if stitch_data is not None:
                    group_hash["edge_count"] += len(stitch_data[0])

            # Static-deform PC2 fingerprint (STATIC group only). Hash
            # the in-memory cache bytes when present so re-capturing
            # the modifier stack changes the upload hash; without
            # this, the encoder would happily ship the OLD cache after
            # an Armature tweak because the rest mesh is unchanged.
            if group.object_type == "STATIC" and obj.type == "MESH":
                from ..pc2 import get_static_deform_cache
                cache = get_static_deform_cache(obj)
                if cache is not None:
                    from ..uuid_registry import get_or_create_object_uuid
                    obj_uuid = get_or_create_object_uuid(obj)
                    digest = yield from sha256_steps(cache)
                    group_hash["static_deform"][obj_uuid] = {
                        "n_frames": int(cache.shape[0]),
                        "n_verts": int(cache.shape[1]),
                        "sha256": digest,
                    }

        # Include pin vertex group information
        from ..uuid_registry import resolve_pin as _resolve_pin
        for pin_item in group.pin_vertex_groups:
            yield
            obj = _resolve_pin(pin_item)
            if obj is None or obj.type != "MESH":
                continue
            _, vg_name = decode_vertex_group_identifier(pin_item.name)
            if not vg_name:
                continue
            vg = obj.vertex_groups.get(vg_name)
            if vg:
                yield from pin_group_reads_steps(obj)
                # Count vertices in this vertex group.
                # Key on (object_uuid, vg_hash) so the mesh-hash is stable
                # across object/vertex-group renames.
                vg_vertex_count = len(get_vertices_in_group(obj, vg))
                pin_key = f"{pin_item.object_uuid}:{pin_item.vg_hash}"
                group_hash["pin_groups"][pin_key] = vg_vertex_count

        # Create a simple hash key using group type and UUID
        group_key = f"{group.object_type}_{group.ensure_uuid()}"
        hash_data[group_key] = group_hash

    return hash_data


def compute_object_bounding_box_diagonal(obj):
    """Diagonal of the world-space axis-aligned box around ONE object.

    This is the length a relative contact gap or offset is a fraction of. It
    is the object's own, never the box around the group the object is
    assigned to: a contact distance is a property of the surface that carries
    it, and the box around a group also measures how far apart its objects
    were placed, which says nothing about any of them. Twenty-eight objects
    of 8.6 stacked 290 high would otherwise each carry the gap of a 290
    object.

    A mesh is measured over its vertices, a curve over its ``bound_box`` and
    a Hair Curves object over its points, all through ``matrix_world``, so an
    object scaled in object mode is measured at the size it has in the scene.
    Anything else, and an object with no extent, yields
    ``MIN_OBJECT_DIAGONAL``.
    """
    if obj is None or obj.type not in ("MESH", "CURVE", "CURVES"):
        return MIN_OBJECT_DIAGONAL

    world_mat = obj.matrix_world
    if obj.type == "CURVES":
        # Measured over the points rather than ``bound_box``, which also
        # counts each strand's display radius.
        from ..hair_curves import local_positions
        local = local_positions(obj)
        if len(local) == 0:
            return MIN_OBJECT_DIAGONAL
        mat = np.array(world_mat, dtype=np.float64)
        # One contiguous row per axis: a reduction down the rows of an
        # (N, 3) array runs about 200 times slower than along a row.
        world = np.ascontiguousarray(
            (local.astype(np.float64) @ mat[:3, :3].T + mat[:3, 3]).T)
        extent = world.max(axis=1) - world.min(axis=1)
        return max(float(np.linalg.norm(extent)), MIN_OBJECT_DIAGONAL)
    if obj.type == "CURVE":
        axes = np.ascontiguousarray(np.array(
            [world_mat @ Vector(corner) for corner in obj.bound_box],
            dtype=np.float32,
        ).T)
    else:
        axes = _world_vertex_axes(obj.data, world_mat)
    if axes.shape[1] == 0:
        return MIN_OBJECT_DIAGONAL

    # The box is what comparing the points one by one gives: a point replaces
    # the bound only when it is strictly beyond it, so a coordinate that is
    # not a number is ignored unless it is the first one, which then stays.
    first = axes[:, 0]
    low = np.where(np.isnan(first), first, np.fmin.reduce(axes, axis=1))
    high = np.where(np.isnan(first), first, np.fmax.reduce(axes, axis=1))
    return max(Vector(high - low).length, MIN_OBJECT_DIAGONAL)


def _world_vertex_axes(mesh, world_mat):
    """Every vertex of *mesh* in world space, as ``world_mat @ vertex.co``
    computes it (``points_through``), read in bulk: this runs for each object
    on every encode and on every frame a fetch closes stitches on. The result
    is ``(3, count)``, one contiguous row per axis, which is the layout the
    box is reduced in.
    """
    return points_through(mesh_vertex_positions(mesh), world_mat)


def detect_stitch_edges(mesh):
    """Detect stitch edges (pure edge elements not connected to any triangles).

    Args:
        mesh: Blender mesh object

    Returns:
        tuple: (Ind, W) where Ind is indices array (#x3) and W is weights array (#x2)
               Returns None if no stitch edges are found
    """
    n_edges = len(mesh.edges)
    if n_edges == 0:
        return None

    # A stitch (sewing) edge is a pure edge element used by no face. Every
    # face-boundary edge is referenced by at least one mesh loop via its
    # ``edge_index``; an edge no loop references is therefore loose. Reading
    # the loop->edge map and the edge vertices in bulk keeps
    # this O(loops + edges) in C instead of a per-edge / per-poly Python scan
    # (the prior set-based form dominated ``compute_mesh_hash`` on scenes
    # with many objects). The result is byte-identical: edges stay in
    # ascending index order and each pair is sorted ascending, matching the
    # old ``tuple(sorted(...))`` per edge.
    used = np.zeros(n_edges, dtype=bool)
    if len(mesh.loops):
        used[loop_edge_indices(mesh)] = True

    stitch_idx = np.nonzero(~used)[0]
    if stitch_idx.size == 0:
        return None

    edge_verts = edge_vertex_indices(mesh)
    se = np.sort(edge_verts[stitch_idx], axis=1)  # each pair ascending

    n = se.shape[0]
    Ind = np.empty((n, 4), dtype=np.uint32)
    Ind[:, 0] = se[:, 0]
    Ind[:, 1] = se[:, 1]
    Ind[:, 2] = se[:, 1]
    Ind[:, 3] = se[:, 1]
    W = np.tile(np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32), (n, 1))

    return (Ind, W)


# Credit: recappingdude-code reported a sewing scene that stopped silently on
# a vertex midway along a seam (GitHub issue #72).
def detect_hanging_stitch_vertices(mesh, pinned=None):
    return drain(hanging_stitch_steps(mesh, pinned))


def hanging_stitch_steps(mesh, pinned=None):
    """Return vertices that sit midway along a stitch (loose) edge with no face.

    A stitch edge is a pure edge element (an edge shared by no polygon);
    these act as sewing seams (see ``detect_stitch_edges``). A normal seam
    runs between two boundary vertices that are themselves corners of cloth
    triangles, so both endpoints pick up surface mass. Subdividing a seam
    (or otherwise leaving a vertex partway along it) inserts a vertex that
    touches only loose edges and belongs to no face.

    The solver aggregates vertex mass from faces, rod edges and tets only;
    a stitch edge contributes none. A face-less stitch vertex therefore ends
    up with zero mass, so its momentum (inertia) Hessian block is zero and
    the linear solve goes singular. The simulation then aborts before the
    first frame with no error, which is exactly the silent failure reported
    for subdivided sewing lines (dissolving the midway vertices fixes it).

    Pinned vertices are exempt. A pin is a Dirichlet condition: the solver
    prescribes the vertex's position, so it carries no free momentum DOF and
    cannot make the system singular even with zero face mass. A curtain that
    hangs by sewing a row of pinned hook vertices to its top edge is the
    canonical valid case (each hook is a face-less stitch vertex, yet fixed).

    Args:
        mesh: Blender mesh data block.
        pinned: optional iterable of vertex indices held fixed by a pin; these
            are excluded from the result.

    Returns:
        list[int]: sorted vertex indices that lie on a stitch edge but on no
        face and on no pin. Empty when the mesh has no such hanging seam
        vertex.
    """
    pinned = set() if pinned is None else set(pinned)
    n_edges = len(mesh.edges)
    if n_edges == 0:
        return []
    # A polygon's corner i is loop ``loop_start + i``, and its side i runs
    # from corner i to corner (i + 1) % loop_total, read here for every
    # polygon at once.
    n_polys = len(mesh.polygons)
    starts = np.empty(n_polys, dtype=np.int32)
    totals = np.empty(n_polys, dtype=np.int32)
    mesh.polygons.foreach_get("loop_start", starts)
    mesh.polygons.foreach_get("loop_total", totals)
    loop_verts = loop_vertex_indices(mesh)
    edge_verts = edge_vertex_indices(mesh)
    yield
    return (yield from in_thread(lambda: _hanging_ends(
        starts, totals, loop_verts, edge_verts, pinned), len(loop_verts)))


def _hanging_ends(starts, totals, loop_verts, edge_verts, pinned) -> list:
    """:func:`hanging_stitch_steps` over the mesh's arrays."""
    starts = starts.astype(np.int64)
    totals = totals.astype(np.int64)
    poly_start = np.repeat(starts, totals)
    poly_total = np.repeat(totals, totals)
    corner = np.arange(len(poly_start), dtype=np.int64) - np.repeat(
        np.cumsum(totals) - totals, totals,
    )
    v1 = loop_verts[poly_start + corner].astype(np.int64)
    v2 = loop_verts[poly_start + (corner + 1) % poly_total].astype(np.int64)
    # An unordered vertex pair as one integer: vertex indices are 32-bit,
    # so (low << 32) | high is distinct for distinct pairs.
    face_sides = (np.minimum(v1, v2) << 32) | np.maximum(v1, v2)

    edge_verts = edge_verts.astype(np.int64)
    e1, e2 = edge_verts[:, 0], edge_verts[:, 1]
    loose = ~np.isin((np.minimum(e1, e2) << 32) | np.maximum(e1, e2), face_sides)
    ends = np.concatenate((e1[loose], e2[loose]))
    ends = ends[~np.isin(ends, v1)]
    return sorted({v for v in ends.tolist() if v not in pinned})


def _group_pinned_vertex_indices(group, obj, strict=False):
    """Vertex indices of ``obj`` held fixed by any of ``group``'s pin groups.

    Resolves each pin item to its object (syncing object/vertex-group
    renames) and, when it targets ``obj``, collects the pinned vertices.
    Used to exempt pinned vertices from the hanging-stitch rejection: a
    pinned vertex is a fixed Dirichlet point and never goes singular.

    ``strict``: a malformed pin raises instead of being skipped. The mesh
    repairs ask for it: a pin skipped there would leave its vertices looking
    stray, and the repair would delete them.
    """
    from ...models.groups import decode_vertex_group_identifier
    from ..uuid_registry import get_object_by_uuid, get_object_uuid, resolve_pin

    wanted = set()
    index = group_pins(group)
    # A malformed pin (empty object_uuid) names no object and is skipped here
    # rather than fail the obj-encode path. The genuine pin-encode path still
    # surfaces the error, and ``strict`` asks ``resolve_pin`` for it.
    if strict:
        for pin_item in index.get("", ()):
            resolve_pin(pin_item)
    uid = get_object_uuid(obj)
    pins = index.get(uid, ()) if uid else ()
    if pins:
        pin_obj = get_object_by_uuid(uid)
        if pin_obj is None or pin_obj.name != obj.name:
            pins = ()
    for pin_item in pins:
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        if not vg_name:
            continue
        vg = obj.vertex_groups.get(vg_name)
        if vg is None:
            continue
        wanted.add(vg.index)
    # One walk over the vertices for every pin: a walk per pin made this grow
    # with pins times vertices.
    if wanted and hasattr(obj.data, "vertices"):
        return vertices_in_any_group(obj, wanted)
    return set()


# Credit: heyitsmeniraj reported a car drape stuck on the first frame, caused
# by isolated vertices (GitHub discussion #68, issue #69).
def detect_isolated_vertices(mesh, pinned=None):
    """Return vertices present in the mesh but in no triangle (in no face).

    The solver derives a collider vertex's contact parameters by averaging
    over its incident faces (and a dynamic vertex's mass likewise comes from
    faces). A vertex that belongs to no face contributes nothing to that
    average: for a STATIC collider the area-weighted average divides by zero
    and the solver aborts the build; for a dynamic mesh the vertex is
    silently dropped. These are stray points left in a model (e.g. detached
    vertices in an imported car body) and should be removed before transfer.

    Pinned vertices are exempt: a pin holds the vertex at a fixed position,
    so a faceless pinned point (e.g. a sewn curtain hook) is valid, not
    stray. The detection keys on ``loop_triangles`` (the same triangulation
    the encoder ships), so it matches exactly the per-face data the solver
    builds on; a vertex on a loose edge but in no face is the separate
    hanging-seam case handled by ``detect_hanging_stitch_vertices``.

    Args:
        mesh: Blender mesh data block.
        pinned: optional iterable of vertex indices held fixed by a pin;
            these are excluded from the result.

    Returns:
        list[int]: sorted vertex indices that lie in no triangle and on no
        pin. Empty when the mesh has no stray vertex.
    """
    from ..numpy_mesh_utils import loop_triangle_indices

    tri = loop_triangle_indices(mesh)
    used = np.unique(tri)
    isolated = np.setdiff1d(
        np.arange(len(mesh.vertices), dtype=used.dtype), used
    )
    pinned = set() if pinned is None else set(pinned)
    return sorted(int(i) for i in isolated if int(i) not in pinned)


def _local_mesh_hash(obj):
    """Compute a content hash of an object's local-space triangulated mesh,
    returned with the arrays it hashes: ``(digest, vertices, tri, uv)``.

    Two non-linked duplicates with identical geometry (same vertices + the
    same loop-triangle tessellation in local space) AND the same UVs produce
    the same hash, enabling deduplication. The triangulation is Blender's own
    ``loop_triangles`` split, matching the ``face`` array the encoder ships,
    so the hash keys on exactly the topology that reaches the solver.

    UV belongs in the key because it is part of the PHYSICS, not only of the
    shading: the solver orients each shell face's material frame from its UV,
    which is the frame ``shrink-x`` / ``shrink-y`` scale along and the one
    ``bend-warp`` / ``bend-weft`` measure each hinge edge against. Two objects
    alike in geometry but carrying different UV layouts are different
    materials, so collapsing them onto one canonical mesh would silently hand
    every one of them the first object's material directions.
    """
    from ..numpy_mesh_utils import loop_triangulate_mesh, mesh_vertex_positions

    mesh = obj.data
    vertices = mesh_vertex_positions(mesh)
    tri, uv = loop_triangulate_mesh(mesh)
    h = hashlib.sha256()
    h.update(vertices.tobytes())
    h.update(tri.tobytes())
    # A mesh with no active UV layer contributes nothing here, so its hash is
    # unchanged from before UV entered the key.
    if len(uv) > 0:
        h.update(np.ascontiguousarray(uv, dtype=np.float32).tobytes())
    return h.hexdigest(), vertices, tri, uv


def _encode_bend_reference_verts(group, assigned, source_obj, context):
    """Local-space reference vertices for a shell or rod object's bending
    rest angle, or ``None`` when the object has no enabled reference.

    Re-validates topology at encode time and raises ``ValueError`` on any
    mismatch (missing reference, vertex-count or connectivity deviation)
    so a bad reference fails the upload with a clear, actionable message
    instead of silently shipping a misaligned vertex buffer. The returned
    array is in the same vertex order as the object's shipped ``vert``,
    which ``validate_bend_reference`` has confirmed matches one-to-one:

    * Shape key (``bend_ref_source == "SHAPE_KEY"``): the key's stored
      local positions (``shape_key_local_positions``).
    * SHELL / mesh ROD: the reference's modifier-evaluated local verts.
    * Curve ROD: the reference curve sampled the same way the source curve
      rod is sampled (control-point level).
    """
    from ..uuid_registry import get_object_by_uuid
    from ..utils import (
        bend_reference_configured,
        bend_reference_missing,
        eval_reference_local_positions,
        shape_key_local_positions,
        validate_bend_reference,
    )

    if bend_reference_missing(group, assigned):
        raise ValueError(
            iface_(
                "Object '{object}' in group '{group}' has no bending reference, "
                "and the group's Rest Angle is From Reference Geometry, which "
                "every object in it reads. Pick a reference for it, or move it to "
                "a group with another Rest Angle."
            ).format(object=source_obj.name, group=group.name)
        )
    if not bend_reference_configured(group, assigned):
        return None

    # The object's whole shape-key mix: the static reference is the mix at
    # the starting frame, and an animated mix is shipped separately by
    # `_encode_bend_reference_anim`.
    if assigned.bend_ref_source == "SHAPE_KEY_MIX":
        from ..utils import shape_key_mix_local_positions
        try:
            ref_local = shape_key_mix_local_positions(source_obj)
        except ValueError as exc:
            raise ValueError(
                iface_(
                    "Reference Rest Angle for '{object}' in group '{group}': "
                    "{error}"
                ).format(
                    object=source_obj.name,
                    group=group.name,
                    error=exc,
                )
            ) from exc
        return np.ascontiguousarray(ref_local, dtype=np.float32)

    # Shape key of the object itself: its stored positions are in the base
    # mesh's vertex order, which is the order `vert` ships in.
    if assigned.bend_ref_source == "SHAPE_KEY":
        try:
            ref_local = shape_key_local_positions(
                source_obj, assigned.bend_ref_shape_key,
            )
        except ValueError as exc:
            raise ValueError(
                iface_(
                    "Reference Rest Angle for '{object}' in group '{group}': "
                    "{error}"
                ).format(
                    object=source_obj.name,
                    group=group.name,
                    error=exc,
                )
            ) from exc
        return np.ascontiguousarray(ref_local, dtype=np.float32)

    ref_obj = get_object_by_uuid(assigned.bend_ref_uuid)
    if ref_obj is None:
        raise ValueError(
            iface_(
                "Object '{object}' in group '{group}' takes its rest angle From "
                "Reference Geometry but its reference object ('{reference}') is "
                "missing. Re-pick the reference or change Rest Angle."
            ).format(
                object=source_obj.name,
                group=group.name,
                reference=assigned.bend_ref_name or assigned.bend_ref_uuid,
            )
        )
    ok, msg = validate_bend_reference(source_obj, ref_obj, context, group.object_type)
    if not ok:
        raise ValueError(
            iface_(
                "Reference Rest Angle for '{object}' in group '{group}': {msg}"
            ).format(
                object=source_obj.name,
                group=group.name,
                msg=msg,
            )
        )

    # Curve rod: sample the reference curve (control-point level), matching
    # how the source curve rod is shipped.
    if group.object_type == "ROD" and ref_obj.type == "CURVE":
        from mathutils import Matrix  # pyright: ignore
        from ..curve_rod import sample_curve
        ref_local, _, _ = sample_curve(ref_obj, Matrix.Identity(4))
        return np.ascontiguousarray(ref_local, dtype=np.float32)

    # Mesh shell or mesh rod: full modifier-evaluated local vertices.
    ref_local = eval_reference_local_positions(ref_obj, context)
    if ref_local is None:
        raise ValueError(
            iface_(
                "Could not evaluate reference object '{reference}' for '{object}' "
                "in group '{group}'."
            ).format(
                reference=ref_obj.name,
                object=source_obj.name,
                group=group.name,
            )
        )
    return np.ascontiguousarray(ref_local, dtype=np.float32)


def _sample_mix_frames(source_obj, context, state):
    """The shape-key mix of *source_obj* at every solve frame, one array per
    frame, by a sweep of its own. Used when the object was not sampled with
    the scene's shared sweep (:func:`_shape_key_mix_objects`)."""
    from ..utils import shape_key_mix_local_positions
    from . import resolve_start_frame

    scene = context.scene
    start = resolve_start_frame(state)
    count = max(1, int(state.frame_count))
    saved = frame_mark(scene)
    frames = []
    try:
        for k in range(count):
            scene.frame_set(start + k)
            frames.append(shape_key_mix_local_positions(source_obj))
            yield
    finally:
        restore_frame(scene, *saved)
    return frames


# Credit: PhysicalTesting noticed Transfer walking the animation several times
# for solids with an animated rest shape (GitHub discussion 176).
def _shape_key_mix_objects(scene):
    """The objects whose shape-key mix the encoder reads at every solve frame:
    a rest shape that follows the mix, or a bending reference that does and
    whose mix is animated. Only objects the mix can be read from are listed;
    one it cannot be read from is left for the encoder that needs it to
    refuse by name, as before. Each object once, in scene order.

    The scene samples them all in the one sweep it makes for moving colliders
    (``transform_animation_steps``), so a scene walks its timeline once however
    many objects follow a mix."""
    from ..utils import (
        bend_reference_configured, shape_key_mix_animated,
        validate_bend_shape_key_mix,
    )
    from ..uuid_registry import resolve_assigned

    found, seen = [], set()
    for group in iterate_object_groups(scene):
        if not group.active:
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            wants_rest = (
                group.object_type in ("SHELL", "SOLID")
                and rest_shape_configured(group, assigned)
            )
            wants_bend = (
                bend_reference_configured(group, assigned)
                and assigned.bend_ref_source == "SHAPE_KEY_MIX"
            )
            if not (wants_rest or wants_bend):
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.name in seen:
                continue
            if wants_bend and not wants_rest and not shape_key_mix_animated(obj):
                continue
            if not validate_bend_shape_key_mix(obj)[0]:
                continue
            seen.add(obj.name)
            found.append(obj)
    return found


# Credit: Rest angles from shape keys were requested by olliebarbs (GitHub
# issue #158).
def _encode_bend_reference_anim(group, assigned, source_obj, context, state,
                                sampled=None):
    """The animated bending reference of an object whose rest angle follows
    its shape-key mix, or ``None`` when the mix does not change over the solve.

    The mix is sampled at every solve frame (``scene.frame_set``, so curves,
    drivers and NLA on the shape keys all count), from the starting frame for
    ``frame_count`` frames, and the current frame is restored afterward. A
    frame equal to both neighbors is dropped: the solver interpolates linearly
    between the keyframes it receives, so a held stretch needs only its ends.
    Returns ``{"frame_offset": [...], "vert": [...]}`` with frame offsets from
    the starting frame, the convention ``transform_animation`` uses.

    A ROD group is refused here, by name: the solver animates shell hinge rest
    angles only. So is a group with Keeps Folds or Bend Plasticity, which
    change the rest angle too; a still reference goes with both.
    """
    from ...models.material_maps import changing_rest_angle
    from ..utils import bend_reference_configured, shape_key_mix_animated

    if not bend_reference_configured(group, assigned):
        return None
    if assigned.bend_ref_source != "SHAPE_KEY_MIX":
        return None
    if not shape_key_mix_animated(source_obj):
        return None

    count = max(1, int(state.frame_count))
    frames = (sampled or {}).get(source_obj.name)
    if frames is None:
        frames = yield from _sample_mix_frames(source_obj, context, state)
    if all(np.array_equal(f, frames[0]) for f in frames[1:]):
        return None

    label = (
        iface_("Reference Rest Angle for '{object}' in group '{group}'").format(object=source_obj.name, group=group.name)
    )
    if group.object_type != "SHELL":
        raise ValueError(
            iface_(
                "{label}: the shape-key mix is animated, and an animated rest "
                "angle applies to Shell groups only. Remove the shape-key "
                "animation, or use a Shell group."
            ).format(label=label)
        )
    changing = changing_rest_angle(group)
    if changing is not None:
        raise ValueError(
            iface_(
                "{label}: the shape-key mix is animated and {setting} is on; "
                "both change the rest angle. Turn {setting} off, or remove the "
                "shape-key animation."
            ).format(label=label, setting=iface_(changing))
        )

    keep = [
        k for k in range(count)
        if k in (0, count - 1)
        or not (np.array_equal(frames[k], frames[k - 1])
                and np.array_equal(frames[k], frames[k + 1]))
    ]
    return {
        "frame_offset": [float(k) for k in keep],
        "vert": [np.ascontiguousarray(frames[k], dtype=np.float32) for k in keep],
    }


def rest_shape_configured(group, assigned) -> bool:
    """Whether *assigned* takes its elastic rest shape from its shape-key mix.

    Read for SHELL groups only today; a mix chosen in another group is refused
    by name by :func:`_encode_rest_shape_anim` rather than ignored.
    """
    return getattr(assigned, "rest_shape_source", "INITIAL") == "SHAPE_KEY_MIX"


def pattern_configured(assigned) -> bool:
    """Whether *assigned* rests in a flat pattern read from a UV map."""
    return getattr(assigned, "rest_shape_source", "INITIAL") == "UV_PATTERN"


def grain_of(group, assigned) -> float:
    """The grain angle of *assigned* in radians, 0 outside a SHELL group, whose
    faces alone have threads."""
    return float(assigned.grain_angle) if group.object_type == "SHELL" else 0.0


def no_grain_reason(obj) -> str:
    """Why *obj* can have no grain angle: it has no UV map to measure it on."""
    return iface_("The Grain of '{object}' is an angle on its UV map, and it has none. "
                  "Unwrap it, or set its Grain to 0").format(object=obj.name)


def _encode_pattern(group, assigned, obj, vert, tri):
    """``(rest_vert, uv)`` of an object cut from a flat pattern: its rest shape
    in meters on a plane, and the pattern as the UV of each triangle, as it is
    drawn: ``core.grain.thread_uv`` lays the threads on it.

    Refused by name: a UV map that is no pattern
    (``core.pattern.read_pattern``), and a start pose far from the pattern or
    past the group's Strain Limit unless Ease In is on. A Strain Limit that varies over
    the cloth is checked triangle by triangle by the scene build, which has its
    values. The limit is measured against the pattern, and the pattern does not
    move, so unlike a shape-key rest shape the two go together.
    """
    from ...models.material_maps import eases_in, starting_shear_limit
    from ..numpy_mesh_utils import loop_triangulate_mesh
    from ..pattern import PatternError, assigned_pattern, pattern_threads, refuse_overstretched_start

    label = iface_("Rest Shape of '{object}' in group '{group}'").format(object=obj.name, group=group.name)
    try:
        rest, rest_tri = assigned_pattern(assigned, obj)
        if not np.array_equal(rest_tri, tri):
            raise PatternError(iface_(
                "The pattern of '{object}' has other triangles than its mesh. "
                "Apply the modifiers that change its faces").format(object=obj.name))
        matrix = np.array(obj.matrix_world, dtype=np.float64)
        start = np.asarray(vert, dtype=np.float64) @ matrix[:3, :3].T + matrix[:3, 3]
        limit = None
        if group.enable_strain_limit and not any(
                item.parameter == "strain-limit" for item in group.material_maps):
            limit = float(group.strain_limit_percent) / 100.0
        shear = starting_shear_limit(group)
        refuse_overstretched_start(obj, start, rest, rest_tri, limit, eases_in(group), shear,
                                   pattern_threads(assigned, obj) if shear else None)
    except PatternError as exc:
        raise ValueError(f"{label}: {exc}") from exc
    return (
        np.ascontiguousarray(rest, dtype=np.float32),
        loop_triangulate_mesh(obj.data, assigned.pattern_uv_map)[1] * np.float32(assigned.pattern_scale),
    )


def _encode_rest_shape_anim(group, assigned, source_obj, context, state,
                            sampled=None):
    """The animated rest shape of an object whose rest shape follows its
    shape-key mix, or ``None`` when its rest shape is its starting pose.

    The mix is sampled at every solve frame (``scene.frame_set``, so curves,
    drivers and NLA on the shape keys all count), from the starting frame for
    ``frame_count`` frames, and the current frame is restored afterward. A
    frame equal to both neighbors is dropped: the solver interpolates linearly
    between the keyframes it receives, so a held stretch needs only its ends.
    A mix that never changes still ships its one frame, so the rest shape is
    the mix even where a modifier makes the starting pose differ from it.
    Returns ``{"frame_offset": [...], "vert": [...]}`` with frame offsets from
    the starting frame, the convention ``transform_animation`` uses.

    A Solid group ships the mix over its Blender vertices; the decoder carries
    each frame onto the tetrahedra, interior included.

    Refused by name: a group other than a Shell or Solid group, a strain limit
    in a Shell group (a shrinking rest shape would leave the cloth past the
    limit before it can follow) and plasticity in the group (it rewrites the
    same rest shape). Plasticity elsewhere and a keyframed shrink are refused by the
    scene build, which sees every object of the scene.
    """
    from ..utils import validate_bend_shape_key_mix

    if not rest_shape_configured(group, assigned):
        return None
    label = iface_("Rest Shape of '{object}' in group '{group}'").format(object=source_obj.name, group=group.name)
    if group.object_type not in ("SHELL", "SOLID"):
        raise ValueError(
            iface_(
                "{label}: a shape-key rest shape applies to Shell and Solid groups "
                "only. Set its Rest Shape to Starting Pose, or use a Shell or "
                "Solid group."
            ).format(label=label)
        )
    ok, msg = validate_bend_shape_key_mix(source_obj)
    if not ok:
        raise ValueError(f"{label}: {msg}")
    if group.object_type == "SHELL" and getattr(group, "enable_strain_limit", False):
        raise ValueError(
            iface_(
                "{label}: the rest shape follows the shape-key mix and the group "
                "has a Strain Limit; a rest shape that shrinks would leave the "
                "cloth stretched past the limit before it can follow. Turn the "
                "Strain Limit off, or set the Rest Shape to Starting Pose."
            ).format(label=label)
        )
    if getattr(group, "enable_plasticity", False):
        raise ValueError(
            iface_(
                "{label}: the rest shape follows the shape-key mix and the group "
                "has Plasticity, which also rewrites the rest shape. Turn "
                "Plasticity off, or set the Rest Shape to Starting Pose."
            ).format(label=label)
        )

    count = max(1, int(state.frame_count))
    frames = (sampled or {}).get(source_obj.name)
    if frames is None:
        frames = yield from _sample_mix_frames(source_obj, context, state)
    keep = [
        k for k in range(count)
        if k in (0, count - 1)
        or not (np.array_equal(frames[k], frames[k - 1])
                and np.array_equal(frames[k], frames[k + 1]))
    ]
    if all(np.array_equal(f, frames[0]) for f in frames[1:]):
        keep = [0]
    return {
        "frame_offset": [float(k) for k in keep],
        "vert": [np.ascontiguousarray(frames[k], dtype=np.float32) for k in keep],
    }


@vertex_group_reads()
def _build_obj_data(context, *, persist_topology_hash: bool) -> list:
    """:func:`_obj_data_steps` run to its end."""
    return drain(_obj_data_steps(
        context, persist_topology_hash=persist_topology_hash))


def _obj_data_steps(context, *, persist_topology_hash: bool):
    """Construct the list-of-group dicts that ``encode_obj`` serializes to CBOR.

    Factored so ``compute_data_hash`` can fingerprint the same source
    of truth without committing the upload-time side effect of
    stamping ``state.mesh_hash_json``. ``persist_topology_hash``
    decides whether the topology summary should land on disk via
    ``state.set_mesh_hash``: ``True`` for upload encoding (so a later
    run can warn on stale topology), ``False`` for hash-only callers.
    """
    scene = context.scene
    state = get_addon_data(scene).state

    # The boundary a Hair Curves stack was measured at is read off modifier
    # inputs its signature does not cover: each encode measures it again.
    from ..hair_curves import forget_cache_boundary

    forget_cache_boundary()

    # An object still in Edit Mode keeps its edits in the edit mesh: its mesh
    # data holds the last flush, so the topology, vertex groups and pin
    # indices read below were those of the mesh before the edit, beside
    # positions that included it.
    for ob in scene.objects:
        if ob.type == "MESH" and ob.mode == "EDIT":
            ob.update_from_editmode()

    # Check for duplicate object names across active groups, and for
    # Linked Duplicates (Alt-D / shallow copies) sneaking in via paths
    # that bypass ``OBJECT_OT_AddObjectsToGroup`` (older saves, MCP
    # mutations, scripts directly mutating ``assigned_objects``). Both
    # are upload-fatal: the first lets a vertex be owned by two
    # groups, the second lets two different assigned objects scribble
    # over each other's mesh data because Blender shares the data
    # block.
    from ..uuid_registry import resolve_assigned
    from ..utils import (
        DegenerateTessellationError,
        duplicate_face_steps,
        find_linked_duplicate_siblings,
    )
    seen = {}
    for group in iterate_object_groups(scene):
        if not group.active:
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            uid = assigned.uuid
            if uid in seen:
                raise ValueError(
                    iface_(
                        "Object '{object}' is assigned to both '{other_group}' and "
                        "'{group}' groups. Each object can only belong to one "
                        "group."
                    ).format(
                        object=assigned.name,
                        other_group=seen[uid],
                        group=group.name,
                    )
                )
            seen[uid] = group.name
            if obj is None:
                # Transfer's pre-checks skip a member that resolves to no
                # object (deleted, or its UUID property removed), so say so
                # here as a refusal instead of failing an assertion later.
                raise ValueError(
                    iface_(
                        "Object '{object}' in group '{group}' cannot be found: "
                        "it was deleted, or its UUID property was removed. "
                        "Remove it from the group."
                    ).format(object=assigned.name, group=group.name)
                )
            from ..utils import accepts_object_type
            if not accepts_object_type(obj, group.object_type):
                # A group retyped after its objects were added (a curve left
                # in a group made STATIC) holds what its type cannot encode.
                raise ValueError(
                    iface_(
                        "Object '{object}' is a {kind} and group '{group}' is "
                        "{group_type}, which does not take it. Remove the "
                        "object from the group or change the group type back."
                    ).format(object=obj.name, kind=obj.type, group=group.name,
                             group_type=group.object_type)
                )
            yield
            if obj is not None:
                siblings = find_linked_duplicate_siblings(obj)
                if siblings:
                    raise ValueError(
                        iface_(
                            "Object '{object}' in group '{group}' is a Linked "
                            "Duplicate (shares mesh data with {sibling}). Make it "
                            "single-user (Object > Relations > Make Single User > "
                            "Object & Data) before transferring."
                        ).format(
                            object=obj.name,
                            group=group.name,
                            sibling=repr(siblings[0]),
                        )
                    )
                # SAND bodies are a faceless mesh of loose grain-center
                # vertices, so the duplicate-face / hanging-stitch surface
                # validators do not apply.
                dup_count = (
                    0 if group.object_type == "SAND"
                    else (yield from duplicate_face_steps(obj))
                )
                yield
                # Credit: SuvrangshuBarua reported the bare solver panic that
                # duplicate faces caused (GitHub issue #64).
                if dup_count > 0:
                    raise ValueError(
                        iface_(
                            "Object '{object}' in group '{group}' has {count} "
                            "duplicate face(s) (two triangles that share the same "
                            "three vertices). The solver builds a degenerate "
                            "bending element from coincident faces and aborts. "
                            "This usually means doubled geometry: select the mesh "
                            "in Edit Mode and run Mesh > Merge > By Distance (or "
                            "delete the duplicate faces) before transferring."
                        ).format(
                            object=obj.name,
                            group=group.name,
                            count=dup_count,
                        )
                    )
                # Triangles the tessellation ships whose rest shape does not
                # survive fp32. This gate runs in `_refuse_degenerate_tessellation`
                # instead, inside the starting-frame block, because it has to
                # judge the pose and the world matrix the encoder ships rather
                # than whatever the artist's playhead happens to show.
                yield from pin_group_reads_steps(obj)
                if obj.type == "MESH" and group.object_type in {"SHELL", "SOLID"}:
                    # A pinned faceless point is a valid SHELL vertex (a sewn
                    # hook), but a SOLID is rebuilt as tetrahedra from its
                    # faces alone, so a vertex in no face does not exist in the
                    # simulated mesh: neither its pin nor a seam to it reaches
                    # anything, and no pin exempts it there.
                    pinned = (
                        _group_pinned_vertex_indices(group, obj)
                        if group.object_type == "SHELL" else set()
                    )
                    hanging = yield from hanging_stitch_steps(obj.data, pinned)
                    if hanging:
                        preview = ", ".join(str(i) for i in hanging[:8])
                        if len(hanging) > 8:
                            preview += ", ..."
                        raise ValueError(
                            iface_(
                                "Object '{object}' in group '{group}' has {count} "
                                "vertex(es) sitting midway along a sewing (loose) "
                                "edge with no connected face (vertex index "
                                "{preview}). A sewing seam must run between two "
                                "face-connected vertices; a vertex left midway "
                                "along it carries no surface mass, so the solver "
                                "builds a singular system and silently aborts "
                                "before the first frame with no error. Select the "
                                "mesh in Edit Mode, select those vertices, and run "
                                "Mesh > Delete > Dissolve Vertices (or Limited "
                                "Dissolve) so each seam is a single edge between "
                                "two face-connected vertices before transferring."
                            ).format(
                                object=obj.name,
                                group=group.name,
                                count=len(hanging),
                                preview=preview,
                            )
                        )
                if obj.type == "MESH" and group.object_type == "PDRD" and detect_stitch_edges(obj.data):
                    # A rigid body moves as one, so the engine refuses its
                    # loose edges, which would be stitches of its own.
                    raise ValueError(
                        iface_("Object '{object}' in group '{group}' has edges without faces, "
                               "which a rigid body cannot take. Delete them or give the object to another group.")
                        .format(object=obj.name, group=group.name))
                if obj.type == "MESH" and group.object_type == "STATIC":
                    # A STATIC collider with stray vertices (in no triangle)
                    # crashes the solver's collision-mesh build, which averages
                    # each collider vertex's contact parameters over its faces
                    # and aborts when a vertex has none. STATIC colliders are
                    # never pinned, so no pin exemption. (A SOLID is rebuilt as
                    # tetrahedra from its faces, and the scene build refuses a
                    # faceless vertex of any other simulated mesh that nothing
                    # holds.) The
                    # "isolated vert" wording is the sentinel the Blender panel
                    # matches to offer the "Remove Isolated Vertices" button.
                    isolated = detect_isolated_vertices(obj.data)
                    if isolated:
                        preview = ", ".join(str(i) for i in isolated[:8])
                        if len(isolated) > 8:
                            preview += ", ..."
                        raise ValueError(
                            iface_(
                                "Object '{object}' in group '{group}' has {count} "
                                "isolated vertex(es) (present in the mesh but in "
                                "no triangle/face) at vertex index {preview}. The "
                                "solver averages each vertex's contact parameters "
                                "over its connected faces and aborts the build "
                                "when a vertex has none, so stray points left in "
                                "an imported model must be removed. Use the "
                                "\"Remove Isolated Vertices\" button below, or "
                                "select the mesh in Edit Mode and run Select > Select "
                                "All by Trait > Loose Geometry, then Mesh > Clean "
                                "Up > Delete Loose, before transferring."
                            ).format(
                                object=obj.name,
                                group=group.name,
                                count=len(isolated),
                                preview=preview,
                            )
                        )

    # The topology summary is COMPUTED here and stamped by the caller, once
    # the upload is actually accepted. Stamping here would record a topology as
    # transferred even when the Transfer went on to fail in the parameter
    # stage, and the stale-topology warning would then never fire.
    if persist_topology_hash:
        state.set_pending_mesh_hash((yield from mesh_hash_steps(context)))

    data = []
    with evaluate_at_start_frame(context, state):
        tree = yield from _encode_obj_inner(context, scene, state, data)
        # Held, like the topology summary, until the upload is accepted.
        if persist_topology_hash:
            state.set_pending_transfer_world(_transfer_world_matrices(scene))
            state.set_pending_transfer_edits(edit_record.digests(scene))
        return tree


def _transfer_world_matrices(scene) -> dict:
    """``{object uuid: 16 floats}``: every simulated object's solver-space
    world matrix (``world_matrix``, row-major) at the starting frame, the
    frame the caller has the scene on.

    This is where the solver was told each object stands, so its world-space
    output is placed by these matrices. A fetch compares them with where the
    objects stand now (``core.client``), which is what lets a parent moved
    after the run carry the fetched result with it.
    """
    from ..uuid_registry import resolve_assigned

    out = {}
    for group in iterate_object_groups(scene):
        if not group.active:
            continue
        for assigned in group.assigned_objects:
            if not assigned.included or not assigned.uuid:
                continue
            obj = resolve_assigned(assigned)
            if obj is None:
                continue
            m = world_matrix(obj)
            out[assigned.uuid] = [float(m[i][j]) for i in range(4) for j in range(4)]
    return out


def _refuse_degenerate_tessellation(context, scene, state):
    """Refuse a scene whose tessellation leaves the solver no usable rest shape.

    Runs inside the starting-frame evaluation block, which is what makes it
    judge the geometry the encoder ships: the starting frame's deform-evaluated
    pose through the starting frame's world matrix. Reading the base cage
    through the playhead's matrix instead lets a shape key, an armature or a
    keyed scale move a corner onto the line between its neighbors after this
    has already passed it, and the solver then refuses the build with an index
    into its own concatenated mesh.
    """
    from ..utils import (
        DegenerateTessellationError,
        degenerate_tessellation_steps,
    )
    from ..uuid_registry import resolve_assigned

    for group in iterate_object_groups(scene):
        if not group.active:
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.type != "MESH":
                continue
            yield
            # A near-collinear rest triangle carries an inverse the elastic
            # Hessian squares into a NaN. The solver refuses it too, either at
            # scene build ("degenerate face N: area is zero") or in
            # `invert_rest_or_panic2`, but both name an index into its own
            # concatenated mesh, which the artist cannot map back to an object.
            # Refuse here instead, where the object and the repair are known.
            # SAND is exempt: a grain cloud has no faces to tessellate.
            # Which test applies depends on whether these triangles become
            # ELASTIC elements. A SHELL's always do. A SOLID's do only under
            # TetGen, which preserves the input boundary; fTetWild remeshes it
            # and the surface goes to `make_collision_mesh`, whose only
            # per-triangle check is that the area is positive. A stationary
            # STATIC collider takes that same path. Refusing those on
            # conditioning would reject geometry the solver accepts.
            #
            # The tradeoff, stated rather than hidden: a STATIC group PROMOTED
            # into the solved namespace (static ops, a captured deformation, an
            # unpin time, soft constraints, a stitch endpoint) does reach
            # `invert_rest_or_panic2`. The addon deliberately does not
            # duplicate the decoder's promotion rule, so such a group loses
            # this object-named early refusal and falls back to the solver's
            # own named panic.
            if group.object_type == "SAND":
                degenerate = {"count": 0}
            else:
                elastic = group.object_type == "SHELL" or (
                    group.object_type == "SOLID"
                    and getattr(assigned, "tet_backend", "FTETWILD") == "TETGEN"
                )
                degenerate = yield from degenerate_tessellation_steps(
                    obj,
                    local_verts=_start_frame_eval_local_verts(
                        obj, context, state, group.object_type
                    ),
                    conditioning=elastic,
                )
            if degenerate["count"] > 0:
                polygons = degenerate["polygons"]
                preview = ", ".join(str(p) for p in polygons[:8])
                if len(polygons) > 8:
                    preview += ", ..."
                # One remedy sentence per SUBSET, each naming its own faces.
                # A mutually exclusive chain misdescribes a mixed set: an
                # offender list holding both a repairable quad and a flagged
                # triangle would name only one of them and leave the artist
                # repairing half the scene.
                def _preview(indices):
                    text = ", ".join(str(p) for p in indices[:8])
                    return text + (", ..." if len(indices) > 8 else "")

                repairable = degenerate["repairable_polygons"]
                triangles = degenerate["triangle_polygons"]
                others = [
                    p for p in polygons
                    if p not in set(repairable) and p not in set(triangles)
                ]
                parts = []
                if repairable:
                    parts.append(
                        iface_(
                            "Face index {faces} is sound itself; only the way "
                            "Blender splits it into triangles is degenerate, which "
                            "happens when a face carries a vertex sitting on, or "
                            "very near, the straight edge between two of its "
                            "neighbors. Select the mesh in Edit Mode and run Face "
                            "> Triangulate Faces (Ctrl+T), which picks the "
                            "diagonals itself."
                        ).format(faces=_preview(repairable))
                    )
                if triangles:
                    parts.append(
                        iface_(
                            "Face index {faces} is already a triangle, so it is "
                            "its own only triangulation and no re-split can help: "
                            "one of its corners sits on, or very near, the line "
                            "between the other two. Move that vertex off the line, "
                            "or dissolve the triangle into its neighbor."
                        ).format(faces=_preview(triangles))
                    )
                if others:
                    parts.append(
                        iface_(
                            "Face index {faces} has no sound triangulation at all: "
                            "a polygon of no area has none, and neither does one "
                            "with a zero-length boundary edge, since every "
                            "boundary edge belongs to a triangle of every "
                            "triangulation. Run Mesh > Merge > By Distance to weld "
                            "coincident vertices, or dissolve those faces."
                        ).format(faces=_preview(others))
                    )
                remedy = join("", [join(" ", parts), iface_(" Then transfer again.")])
                raise DegenerateTessellationError(
                    iface_(
                        "Object '{object}' in group '{group}' tessellates into "
                        "{count} triangle(s) with no usable rest shape, from face "
                        "index {preview}. A triangle whose three vertices are "
                        "collinear, coincident, or close enough to collinear that "
                        "its inverse rest shape is rounding noise carries an "
                        "elastic Hessian the solver cannot represent, and the run "
                        "fails on it. {remedy}"
                    ).format(
                        object=obj.name,
                        group=group.name,
                        count=degenerate['count'],
                        preview=preview,
                        remedy=remedy,
                    ),
                    object_name=obj.name,
                    group_name=group.name,
                    polygons=polygons,
                    repairable=degenerate["all_repairable_by_triangulation"],
                )


def _encode_obj_inner(context, scene, state, data):
    # The starting-frame block is already open here, which is the whole reason
    # this gate runs at this point rather than with the other validators.
    yield from _refuse_degenerate_tessellation(context, scene, state)

    # The DATA payload is deliberately timing-free: every animation channel
    # below ships FRAME OFFSETS relative to the resolved start frame, and
    # the decoder derives seconds from the PARAM payload's fps. That keeps
    # the data hash invariant under Time Scale / FPS changes, so a timing
    # edit needs only Update Params, never a geometry re-transfer.
    start_frame = resolve_start_frame(state)

    # Every STATIC collider something could move, sampled at every frame of
    # the solve in ONE sweep over the frames (sample_transform_animation), not
    # one sweep per object. A collider carrying a static-deform cache ships
    # that cache instead, which already holds its world motion.
    from ..pc2 import has_static_deform_animation as _has_static_deform
    from ..uuid_registry import resolve_assigned
    _moving_statics = []
    for _group in iterate_object_groups(scene):
        if not _group.active or _group.object_type != "STATIC":
            continue
        for _assigned in _group.assigned_objects:
            if not _assigned.included:
                continue
            _obj = resolve_assigned(_assigned)
            if _obj is None:
                continue
            if _obj.type == "MESH" and _has_static_deform(_obj):
                continue
            if _may_move(_obj):
                _moving_statics.append(_obj)
    # The shape-key mixes that rest shapes and bending references follow are
    # read in that same sweep, so the timeline is walked once however many
    # objects follow one.
    from ..utils import shape_key_mix_local_positions
    _mix_objs = _shape_key_mix_objects(scene)
    mix_frames = {_o.name: [] for _o in _mix_objs}

    def _sample_mixes(_k):
        for _o in _mix_objs:
            mix_frames[_o.name].append(shape_key_mix_local_positions(_o))

    static_motion = yield from transform_animation_steps(
        _moving_statics, context, start_frame, state.frame_count,
        per_frame=_sample_mixes if _mix_objs else None,
    )

    # Track canonical meshes for deduplication: (group type, hash) -> the
    # first object's UUID. The decoder registers a canonical mesh as the
    # asset its own group type builds (a tetrahedralized one for SOLID, a
    # surface for SHELL and PDRD, a collider for STATIC) and a duplicate
    # reuses that asset, so a mesh is shared only within one group type: a
    # PDRD body sharing a SOLID cube's mesh was handed its tet asset, which
    # the build refuses, and a SHELL one would be simulated as a volume.
    canonical_meshes = {}

    for group in [group for group in iterate_object_groups(scene) if group.active]:
        objects_info = []
        assigned_by_uuid = {}
        if group.object_type == "STATIC":
            for a in group.assigned_objects:
                assigned_by_uuid.setdefault(a.uuid, a)
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            yield
            from ..uuid_registry import resolve_assigned
            obj = resolve_assigned(assigned)
            assert obj is not None, f"Object {assigned.name} not found."
            mat = world_matrix(obj)
            pattern_verts = None
            _has_folds = False
            _has_lines = False
            _has_maps = False
            if pattern_configured(assigned) and group.object_type != "SHELL":
                raise ValueError(
                    iface_(
                        "Rest Shape of '{object}' in group '{group}': a flat "
                        "pattern applies to Shell groups only. Set its Rest "
                        "Shape to Starting Pose, or use a Shell group."
                    ).format(object=obj.name, group=group.name)
                )

            # For CURVE objects in ROD groups, sample in local space.
            # The "transform" field (full world_matrix) is sent separately
            # and applied by the decoder, matching mesh encoding behavior.
            if obj.type == "CURVE" and group.object_type == "ROD":
                from mathutils import Matrix  # pyright: ignore
                from ..curve_rod import nurbs_points_off_the_rod, sample_curve
                off = nurbs_points_off_the_rod(obj)
                if off:
                    si, n_cp, order, lost = off[0]
                    raise ValueError(
                        iface_(
                            "Curve '{object}' in group '{group}': NURBS spline "
                            "{spline} has {n_cp} points at order {order}, and the "
                            "rod follows it {per_arc} points per arc, so its last "
                            "{lost} point(s) would not be simulated. Add or remove "
                            "points to fill whole arcs, or convert the spline to "
                            "Bezier or Poly."
                        ).format(
                            object=obj.name,
                            group=group.name,
                            spline=si,
                            n_cp=n_cp,
                            order=order,
                            per_arc=order - 1,
                            lost=lost,
                        )
                    )
                vert, edges_array, _ = sample_curve(obj, Matrix.Identity(4))
                stitch_data = None
                uv = []
                tri = None
                mesh_ref = None
            elif obj.type == "CURVES":
                # Hair Curves: each point is a rod vertex and each pair of
                # consecutive points of a curve a segment, so the index
                # space of the pins and of the solver output is the point
                # index. Shipped in local space at the starting-frame
                # evaluation, as a mesh ROD is, so a modifier that follows
                # the scalp in front of the cache reaches the solve.
                from ..hair_curves import (
                    local_positions,
                    refuse_unseen_surface_follow,
                    refuse_unsimulatable,
                    rod_edges,
                )
                if group.object_type != "ROD":
                    raise ValueError(
                        iface_(
                            "Hair Curves '{object}' is in group '{group}', a "
                            "{object_type} group, and is simulated as rods only. "
                            "Move it to a Rod group."
                        ).format(
                            object=obj.name,
                            group=group.name,
                            object_type=group.object_type,
                        )
                    )
                refuse_unsimulatable(obj, group.name)
                refuse_unseen_surface_follow(obj, group.name, context)
                vert = _shipped_local_verts(
                    obj, context, state, group, local_positions(obj),
                )
                edges_array = rod_edges(obj)
                stitch_data = None
                uv = []
                tri = None
                mesh_ref = None
            else:
                mesh = obj.data
                edges_array = None
                tri = None
                mesh_ref = None

                if group.object_type == "ROD":
                    # ROD objects use edges only - no triangulation needed.
                    # Encode in local space; the decoder applies "transform"
                    # on top, matching the CURVE+ROD and SHELL/SOLID paths.
                    # The positions are the starting-frame evaluation, as
                    # for SHELL/SOLID.
                    from ..numpy_mesh_utils import mesh_vertex_positions
                    vert = _shipped_local_verts(
                        obj, context, state, group, mesh_vertex_positions(mesh),
                    )
                    # A mesh with no edge ships an empty 1-D array.
                    edges_array = (
                        edge_vertex_indices(mesh).astype(np.uint32)
                        if len(mesh.edges) else np.array([], dtype=np.uint32)
                    )
                    stitch_data = None
                    uv = []
                elif group.object_type == "SAND":
                    # SAND objects are a faceless mesh of loose vertices:
                    # each vertex is one grain center. Ship local-space
                    # positions via the fast foreach_get path (no per-vertex
                    # list comp) and emit no edges/faces; the decoder applies
                    # "transform" on top, like ROD and SHELL/SOLID.
                    n_v = len(mesh.vertices)
                    flat = np.empty(n_v * 3, dtype=np.float32)
                    mesh.vertices.foreach_get("co", flat)
                    vert = _shipped_local_verts(
                        obj, context, state, group, flat.reshape(n_v, 3),
                    )
                    uv = []
                    stitch_data = None
                else:
                    # STATIC objects with a static-deform cache always
                    # send canonical (no mesh-ref dedup): each one
                    # carries its own per-frame vertex buffer, and a
                    # shared canonical entry would conflate them.
                    from ..pc2 import has_static_deform_animation
                    _has_sd = (
                        group.object_type == "STATIC"
                        and obj.type == "MESH"
                        and has_static_deform_animation(obj)
                    )

                    # A deform-only modifier stack (Geometry Nodes,
                    # Armature, ...) makes the frame-1 shape diverge from
                    # the rest cage, so two objects that share a rest mesh
                    # can no longer share one canonical buffer. Exclude
                    # them from dedup, same as the static-deform case.
                    _has_deform = has_deforming_modifier_stack(obj)

                    # A shell object with an enabled bending reference ships
                    # a per-object reference vertex buffer that must line up
                    # 1:1 with its own `vert` order, so it can't share a
                    # canonical mesh with a sibling. Force it canonical, same
                    # as the static-deform and deform-stack cases.
                    from ..utils import bend_reference_configured
                    _has_bend_ref = (
                        group.object_type == "SHELL"
                        and bend_reference_configured(group, assigned)
                    )
                    # Likewise an object whose rest shape follows its
                    # shape-key mix ships keyframes in its own vertex order.
                    _has_rest_anim = rest_shape_configured(group, assigned)
                    # And one cut from a flat pattern ships the pattern.
                    _has_pattern = pattern_configured(assigned)
                    # And one with fold lines ships its own edges.
                    from ...mesh_ops import fold_ops
                    _has_folds = fold_ops.folded(group, obj)
                    # And one with stitch lines too.
                    from ...mesh_ops import stitch_line_ops
                    _has_lines = stitch_line_ops.lined(group, obj)
                    # And one with a rest angle map.
                    from ...mesh_ops import angle_map_ops
                    _has_maps = angle_map_ops.mapped(group, obj)
                    _dedup_ok = (
                        not _has_sd and not _has_deform and not _has_bend_ref
                        and not _has_rest_anim and not _has_pattern
                        and not _has_folds and not _has_lines and not _has_maps
                    )

                    # Deduplication: check if this mesh is a duplicate
                    content_hash, local_verts, mesh_tri, mesh_uv = (
                        _local_mesh_hash(obj)
                    )
                    yield
                    # Two pieces alike but for their grain are two materials.
                    grain = grain_of(group, assigned)
                    # A shared mesh ships one set of vertices and one set of
                    # sewing edges, so both are part of what makes two objects
                    # the same. The base mesh says neither: a shape key moves
                    # the pose an object ships, and a loose edge is in no face.
                    pose = (
                        _shipped_local_verts(
                            obj, context, state, group, local_verts,
                        )
                        if obj.data.shape_keys is not None else local_verts
                    )
                    stitch = detect_stitch_edges(mesh)
                    # A mirrored object (negative scale) turns every triangle
                    # over in world space, while Blender draws its faces the
                    # right way out. A shell's winding says which side is out:
                    # pressure, fold angles and angle maps all read it.
                    mirrored = (
                        group.object_type == "SHELL" and mat.determinant() < 0.0
                    )
                    dedup_key = (
                        group.object_type, content_hash, grain, mirrored,
                        hashlib.sha256(
                            np.ascontiguousarray(pose, np.float32).tobytes()
                        ).digest(),
                        b"" if stitch is None else stitch[0].tobytes(),
                    )
                    if dedup_key in canonical_meshes and _dedup_ok:
                        # Duplicate: reference the canonical mesh, send only transform
                        mesh_ref = canonical_meshes[dedup_key]
                        vert = None
                        tri = None
                        uv = []
                        stitch_data = None
                    else:
                        # Canonical: extract local-space mesh + transform
                        from ..uuid_registry import get_or_create_object_uuid
                        if _dedup_ok:
                            canonical_meshes[dedup_key] = get_or_create_object_uuid(obj)
                        # Triangulation and UVs come off the rest topology
                        # via Blender's loop_triangles, so quads and N-gons
                        # split exactly the way the viewport shows them
                        # (stable vertex indices). The positions sent to the
                        # solver are the starting-frame evaluation, pinned
                        # vertices included, which is the pose every pin
                        # track starts from (``_shipped_local_verts``).
                        tri, uv = mesh_tri, mesh_uv
                        vert = (
                            pose if obj.data.shape_keys is not None
                            else _shipped_local_verts(
                                obj, context, state, group, local_verts,
                            )
                        )
                        yield
                        stitch_data = stitch
                        if _has_pattern:
                            pattern_verts, uv = _encode_pattern(
                                group, assigned, obj, vert, tri,
                            )
                        if mirrored:
                            tri = tri[:, [0, 2, 1]]
                            if len(uv) > 0:
                                uv = uv[:, [0, 2, 1]]
                        if group.object_type == "SHELL":
                            if len(uv) > 0:
                                uv = thread_uv(uv, grain)
                            elif grain:
                                raise ValueError(no_grain_reason(obj))

            info = {}
            if group.object_type == "STATIC":
                # Static-deform cache wins over fcurves and static_ops:
                # the depsgraph already composes parent/object fcurves
                # and modifier deformation into the cache, so the rigid
                # T/R/S path would double-count if both were emitted.
                from ..pc2 import (
                    get_static_deform_cache,
                    has_static_deform_animation,
                )
                _has_sd_cache = (
                    obj.type == "MESH" and has_static_deform_animation(obj)
                )
                if _has_sd_cache:
                    cache = get_static_deform_cache(obj)
                    if cache is None or cache.shape[1] == 0 or cache.shape[0] == 0:
                        raise ValueError(
                            iface_(
                                "STATIC object '{object}' in group '{group}' has "
                                "an empty deformation cache; re-run 'Capture "
                                "Deformation' on this row."
                            ).format(
                                object=obj.name,
                                group=group.name,
                            )
                        )
                    if cache.shape[1] != len(mesh.vertices):
                        raise ValueError(
                            iface_(
                                "STATIC object '{object}' in group '{group}': "
                                "deformation cache has {cache_count} vertices but "
                                "the mesh now has {mesh_count}. Edit since the "
                                "last capture changed the topology; click 'Clear "
                                "Deformation Cache' and re-run 'Capture Deformation'."
                            ).format(
                                object=obj.name,
                                group=group.name,
                                cache_count=cache.shape[1],
                                mesh_count=len(mesh.vertices),
                            )
                        )
                    from .capture_refusal import static_capture_refusal_steps
                    why = yield from static_capture_refusal_steps(
                        obj, scene, context.evaluated_depsgraph_get(), start_frame)
                    if why:
                        raise ValueError(why)
                    info["static_deform_animation"] = {
                        # Row i IS frame offset i (row 0 = pose at the resolved
                        # starting frame; ``_effective_frame_range`` anchors the
                        # capture there). No time array ships: the decoder
                        # derives row times as i / fps from the PARAM payload,
                        # so this channel cannot desync from the time base.
                        "vert_frames": np.ascontiguousarray(
                            cache, dtype=np.float32,
                        ),
                    }
                else:
                    # No cache: refuse to silently lose the deformation.
                    # Matches the linked-duplicate / duplicate-face
                    # validators in _build_obj_data: hard fail with a
                    # next-action message.
                    if (
                        obj.type == "MESH"
                        and static_mesh_deforms(obj, context)
                    ):
                        raise ValueError(
                            iface_(
                                "STATIC object '{object}' in group '{group}' has a "
                                "deforming modifier stack (or shape-key animation) "
                                "but no deformation cache. Click 'Capture "
                                "Deformation' on the assigned-object row to record "
                                "the per-frame mesh, or remove the deformer if the "
                                "motion shouldn't reach the solver."
                            ).format(
                                object=obj.name,
                                group=group.name,
                            )
                        )

                transform_kf = (
                    None if _has_sd_cache else static_motion.get(obj.name)
                )
                if transform_kf is not None:
                    info["transform_animation"] = transform_kf
                # UI-assigned static ops: find the AssignedObject entry
                # for this obj and serialize its ops list. Mutually
                # exclusive with the object's sampled motion AND the
                # static-deform cache (3-way XOR enforced by the Rust
                # validator at decode time).
                from ..uuid_registry import get_or_create_object_uuid as _get_uuid_static
                _obj_uuid_static = _get_uuid_static(obj)
                _assigned_static = assigned_by_uuid.get(_obj_uuid_static)
                if (
                    _assigned_static is not None
                    and len(_assigned_static.static_ops) > 0
                    and transform_kf is not None
                    and not has_transform_fcurves(obj)
                ):
                    # The panel says ops are ignored when the object has its
                    # own keyframes. Motion from a parent, a constraint, a
                    # driver or an NLA strip displaces them the same way and
                    # nothing on the panel says so, so it is refused here.
                    raise ValueError(
                        iface_(
                            "STATIC object '{object}' in group '{group}' has "
                            "Static ops and is also moved by its parent, a "
                            "constraint, a driver or an NLA strip, and a collider "
                            "takes one source of motion. Remove its ops, or stop "
                            "the other motion."
                        ).format(object=obj.name, group=group.name)
                    )
                if (
                    _assigned_static is not None
                    and len(_assigned_static.static_ops) > 0
                    and transform_kf is None
                    and not _has_sd_cache
                ):
                    # Skip if transform_kf is already set OR a deform
                    # cache exists, both take precedence; the UI warns
                    # the user that ops will be ignored.
                    ops_out = []
                    for op in _assigned_static.static_ops:
                        # A window that ends before it starts, or starts
                        # before the starting frame, is refused by name, so
                        # both offsets below are at or after zero and the end
                        # is after the start. Offsets are relative to the
                        # starting frame; seconds are derived at decode from
                        # the PARAM payload's fps.
                        check_frame_window(
                            iface_(
                                "STATIC object '{object}' in group '{group}': its "
                                "{operation} operation"
                            ).format(
                                object=obj.name,
                                group=group.name,
                                operation=op_type_label(op),
                            ),
                            op.frame_start, op.frame_end, start_frame,
                        )
                        entry = {
                            "op_type": op.op_type,
                            "frame_offset_start": (
                                float(op.frame_start) - start_frame),
                            "frame_offset_end": (
                                float(op.frame_end) - start_frame),
                            "transition": str(op.transition).lower(),
                        }
                        # Spin/scale always pivot around the object origin,
                        # which in the pin-shell's local op frame is (0,0,0),
                        # so the decoder sends that as an absolute center.
                        if op.op_type == "MOVE_BY":
                            entry["delta"] = _to_solver(op.delta)
                        elif op.op_type == "SPIN":
                            # A zero-length axis names no rotation, and the
                            # solver's rotation formula turns it into a
                            # collapse toward the object origin, so a spin
                            # that moves at all needs one.
                            axis_norm = float(np.linalg.norm(
                                np.asarray(op.spin_axis, dtype=np.float64)
                            ))
                            if (
                                not axis_norm > 0.0
                                and float(op.spin_angular_velocity) != 0.0
                            ):
                                raise ValueError(
                                    iface_(
                                        "STATIC object '{object}' in group "
                                        "'{group}': its Spin operation has a "
                                        "zero-length axis but an angular velocity "
                                        "of {angular_velocity} deg/s; give it an "
                                        "axis"
                                    ).format(
                                        object=obj.name,
                                        group=group.name,
                                        angular_velocity=float(op.spin_angular_velocity),
                                    )
                                )
                            entry["axis"] = _swap_axes(op.spin_axis)
                            # RAW authored degrees per ANIMATION second. The
                            # decoder multiplies by the PARAM payload's
                            # time_scale, keeping the data payload invariant
                            # under Time Scale / FPS changes.
                            entry["angular_velocity_anim"] = float(
                                op.spin_angular_velocity)
                        elif op.op_type == "SCALE":
                            entry["factor"] = float(op.scale_factor)
                        ops_out.append(entry)
                    info["static_ops"] = ops_out
            else:
                pin_indices = []
                from ..uuid_registry import resolve_pin, get_or_create_object_uuid as _get_uuid
                obj_uuid = _get_uuid(obj)
                pins = group_pins(group)
                if "" in pins:
                    resolve_pin(pins[""][0])  # refuses a pin naming no object
                for pin_item in pins.get(obj_uuid, ()):
                    _, vg_name = decode_vertex_group_identifier(pin_item.name)
                    # A pin whose group is gone or empty is refused by name:
                    # skipping it would transfer the object unpinned.
                    pin_indices.extend(pin_vertex_indices(
                        obj, vg_name, pin_item.name, group.name,
                    ))

                if obj.type == "CURVE" and pin_indices:
                    from ..curve_rod import map_cp_pins_to_sampled
                    pin_indices = map_cp_pins_to_sampled(obj, pin_indices)

                if len(pin_indices) > 0:
                    info["pin"] = pin_indices

            from ..uuid_registry import get_or_create_object_uuid
            obj_uuid = get_or_create_object_uuid(obj)
            if not obj_uuid:
                raise RuntimeError(
                    iface_(
                        "Object '{object}' has no UUID after migration. All "
                        "objects must have UUIDs before encoding."
                    ).format(object=obj.name)
                )
            info["name"] = str(obj.name)
            info["uuid"] = obj_uuid

            if mesh_ref is not None:
                # Duplicate: send reference + per-instance transform
                info["mesh_ref"] = mesh_ref
                info["transform"] = np.array(mat, dtype=np.float64).reshape(4, 4)
            elif vert is not None:
                # Canonical: send local-space vertices + transform
                info["vert"] = vert
                info["transform"] = np.array(mat, dtype=np.float64).reshape(4, 4)
                if group.object_type == "ROD":
                    info["edge"] = edges_array
                elif group.object_type == "SAND":
                    # Faceless granular body: the grain centers alone. The
                    # grain radius is the group's contact offset
                    # (``sand_seeded_radius``), one per group.
                    pass
                else:
                    info["face"] = tri
                    if len(uv) > 0:
                        info["uv"] = uv
                    if stitch_data is not None:
                        info["stitch"] = stitch_data

            # Per-object bending reference rest angle (SHELL): ship the
            # reference object's evaluated local-space vertices so the
            # solver computes this object's hinge rest angles from the
            # reference shape instead of its own initial pose. The object
            # is forced canonical above, so `vert` is present and shares
            # the reference's vertex order.
            bend_ref_verts = _encode_bend_reference_verts(group, assigned, obj, context)
            if bend_ref_verts is not None:
                assert vert is not None, (
                    "bend-reference object must ship canonical vertices"
                )
                if len(bend_ref_verts) != len(vert):
                    raise ValueError(
                        iface_(
                            "Reference Rest Angle for '{object}' in group "
                            "'{group}': reference has {ref_count} vertices but the "
                            "object ships {ship_count}."
                        ).format(
                            object=obj.name,
                            group=group.name,
                            ref_count=len(bend_ref_verts),
                            ship_count=len(vert),
                        )
                    )
                info["bend_rest_vert"] = bend_ref_verts
                bend_ref_anim = yield from _encode_bend_reference_anim(
                    group, assigned, obj, context, state, mix_frames,
                )
                if bend_ref_anim is not None:
                    info["bend_rest_vert_anim"] = bend_ref_anim

            # Per-object fold lines (SHELL): edges that rest at an angle of
            # their own, in degrees, whatever the group's Rest Angle is.
            if _has_folds:
                info["fold_edge"], info["fold_angle"] = fold_ops.payload(obj)

            # Per-object stitch lines (SHELL): edges with a stiffness and a
            # pull of their own, five arrays over the same edges.
            if _has_lines:
                info.update(stitch_line_ops.payload(obj))

            # Per-object rest angle maps (SHELL): degrees added to the rest
            # angle of edges, at one time or at the keys of their strengths.
            if _has_maps:
                info.update(angle_map_ops.payload(group, obj, vert, tri, mat, state))

            # Per-object flat pattern (SHELL): the static rest shape, in meters
            # and with no object transform applied to it.
            if pattern_verts is not None:
                info["rest_vert"] = pattern_verts

            # Per-object animated rest shape (SHELL): the shape-key mix over
            # the solve, which the elastic rest shape follows with no pin.
            rest_anim = yield from _encode_rest_shape_anim(
                group, assigned, obj, context, state, mix_frames,
            )
            if rest_anim is not None:
                if _has_lines:
                    raise ValueError(
                        iface_(
                            "'{object}' has stitch lines and an animated Rest Shape, "
                            "which cannot be set together. Remove one of them"
                        ).format(object=obj.name)
                    )
                if vert is None:
                    raise ValueError(
                        iface_(
                            "Rest Shape of '{object}' in group '{group}': the "
                            "object does not ship its own vertices, so a shape-key "
                            "rest shape cannot be lined up with them"
                        ).format(object=obj.name, group=group.name)
                    )
                if len(rest_anim["vert"][0]) != len(vert):
                    raise ValueError(
                        iface_(
                            "Rest Shape of '{object}' in group '{group}': its "
                            "shape keys hold {key_count} vertices but the object "
                            "ships {ship_count}; a modifier that changes the "
                            "vertex count cannot sit under a shape-key rest shape."
                        ).format(
                            object=obj.name,
                            group=group.name,
                            key_count=len(rest_anim['vert'][0]),
                            ship_count=len(vert),
                        )
                    )
                info["rest_vert_anim"] = rest_anim

            # Case-3 (static-deform pin shell): the cache is in solver
            # world space, so we override the rest mesh + world matrix
            # so the pin shell starts AT frame_start's depsgraph pose,
            # not the bind-pose mesh. Then per-frame MoveBy deltas
            # (decoder-side) compose into world-space target positions
            # without needing to re-apply the object's world matrix.
            if (
                "static_deform_animation" in info
                and "vert" in info
            ):
                vf = info["static_deform_animation"]["vert_frames"]
                # vf[0] is the rest pose in solver world space. Use it
                # as the pin shell's local_vert and reset the world
                # transform to identity so transform @ local = vf[0].
                info["vert"] = np.ascontiguousarray(vf[0], dtype=np.float32)
                info["transform"] = np.eye(4, dtype=np.float64)

            objects_info.append(info)

        data.append(
            {
                "object": objects_info,
                "type": str(group.object_type),
            }
        )

    return data


def encode_obj(context) -> bytes:
    # Producer emits CBOR with the schema-version envelope from
    # crates/ppf-cts-formats/src/envelope.rs. The on-disk filename
    # stays `data.pickle` for back-compat with existing project layouts.
    from .cbor_encode import dumps_envelope
    return dumps_envelope("Scene", _build_obj_data(context, persist_topology_hash=True))


def encode_obj_with_hash(context) -> tuple[bytes, str]:
    """Encode the scene data tree and hash the encoded bytes in one pass.

    Builds ``_build_obj_data`` once, encodes to CBOR, and computes the
    SHA-256 of the resulting bytes. Cheaper than calling ``encode_obj``
    plus ``compute_data_hash`` because the data tree is built only once
    and the hash runs on the already-produced wire bytes (vs encoding
    the tree to CBOR a second time). The on-wire bytes are deterministic
    because ``_build_obj_data`` produces a fixed dict-insertion order
    and ``cbor2.dumps`` preserves that order.
    """
    with vertex_group_reads():
        return drain(encode_obj_steps(context))


def encode_obj_steps(context, *, persist_topology_hash: bool = True):
    """``(encoded, hash)`` of the scene data, in steps (``steps.drain``). Run
    inside ``vertex_group_reads``, or a slice at a time by the staged
    operators, which hold the reads only while a slice runs."""
    from .cbor_encode import dumps_envelope_steps, payload_digest_steps
    tree = yield from _obj_data_steps(
        context, persist_topology_hash=persist_topology_hash)
    encoded = yield from dumps_envelope_steps("Scene", tree)
    digest = yield from payload_digest_steps(encoded)
    return encoded, digest


def compute_data_hash(context) -> str:
    """Fingerprint (``payload_digest``) of the encoded scene data.

    Hashes the same CBOR bytes that ``encode_obj`` produces, so the
    upload-time hash and the click-time drift hash always agree.
    Side-effect-free: does NOT stamp ``state.mesh_hash_json`` (only the
    upload path should do that). Raises ``ValueError`` for the same
    duplicate-assignment / encoding errors ``encode_obj`` raises.
    """
    with vertex_group_reads():
        return drain(encode_obj_steps(context, persist_topology_hash=False))[1]
