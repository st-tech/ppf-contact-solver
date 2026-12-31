# File: client.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Re-exports the event-driven ``CommunicatorFacade`` as the ``communicator``
# singleton, plus the helpers operators and UI code call directly. State
# transitions go through the pure ``transition()`` function in
# ``core/transitions.py``.
#
# The ``communicator`` re-export here is a backward-compatible surface for
# legacy UI and MCP call sites; new core code should import the singleton
# directly from ``core/facade.py`` (its definition site, which is import-cycle
# free) rather than going through this module.

import collections
import os
import struct

import bpy  # pyright: ignore
import numpy

from ..i18n.text import iface_
from ..models.console import console
from ..models.groups import get_addon_data, iterate_active_object_groups
from . import cache_files, finished_hold, start_marks, stitch_cache
from .frame_mark import at_mark, frame_mark, restore_mark
from .facade import communicator, engine
from .linked_data import linked_object_action_refusal
from .pc2 import (
    append_pc2_frame,
    cache_placement_is_stale,
    clear_gap_tracking,
    create_pc2_file,
    ensure_curve_handler,
    fill_gap_frames,
    get_pc2_path,
    has_static_deform_animation,
    get_static_deform_cache,
    curve_cache_untouched,
    load_curve_cache,
    load_hair_cache,
    mark_real_frame,
    cache_keys_would_be_skipped,
    lead_in_keys_refusal,
    needs_cache_visibility_keys,
    object_pc2_key,
    object_pc2_key_readonly,
    overwrite_pc2_frame,
    read_pc2_frame_count,
    read_pc2_n_verts,
    setup_mesh_cache_modifier,
)
from .status import RemoteStatus
from .transform import inv_world_matrix, world_matrix


# Per-target apply state. ``needs_per_frame`` is True for meshes of any
# object type whose matrix_world can vary across frames (fcurves, NLA,
# drivers, parent chain, constraints). For those, ``constant_inv`` is
# None and the apply loop refreshes the inverse from a per-tick
# ``scene.frame_set`` before each write. For everyone else
# ``constant_inv`` carries a pre-snapshotted ``inv_world_matrix(obj)``
# numpy (4,4) and the loop skips the per-frame depsgraph eval.
# ``carry`` is ``_transfer_carry``'s matrix, or None when the object stands
# where the last upload sent it.
_ApplyTarget = collections.namedtuple(
    "_ApplyTarget",
    ["uuid", "obj", "map", "object_type", "needs_per_frame", "constant_inv",
     "carry"],
)


def _transfer_carry(obj, sent):
    """How far *obj* has moved since the upload the solver ran, as the solver-
    space matrix that carries its output along, or None if it has not moved.

    The solver returns world positions placed by the world matrix the object
    was SENT with (``sent``, 16 row-major floats from the state's transfer
    record, at the starting frame). The fetch writes object-local positions,
    and MESH_CACHE puts back the transform the object has now, so dividing
    the output by today's matrix alone pins the result to where it was
    simulated: a cloth whose parent Empty was moved after the run went back to
    its old place on the next fetch (issue #167), while the same cache fetched
    BEFORE the move followed the parent. Carrying the output by
    ``now @ sent^-1`` first makes the two orders agree: the result moves with
    whatever moved the object.

    ``now`` is read at the starting frame, the frame ``sent`` was recorded at;
    the caller has the scene there for an object whose matrix varies by frame.
    An object whose transform is animated and unchanged since the upload has
    ``now == sent``, so its per-frame division is exactly what it was.
    """
    if sent is None:
        return None
    sent = numpy.array(sent, dtype=numpy.float64).reshape(4, 4)
    now = numpy.array(world_matrix(obj), dtype=numpy.float64)
    carry = now @ numpy.linalg.inv(sent)
    if numpy.allclose(carry, numpy.eye(4), rtol=0.0, atol=1e-9):
        return None
    return carry


def _needs_per_frame_matrix(obj):
    """True if an object's matrix_world can vary across frames.

    Conservative: any frame-dependent source of motion makes us pay the
    extra per-frame ``scene.frame_set`` cost. We use Blender's own
    depsgraph eval (rather than re-implementing fcurve/NLA/driver math)
    so this also covers parent chains, constraints, and drivers.
    """
    from .utils import get_id_fcurves
    ad = obj.animation_data
    if ad:
        if get_id_fcurves(obj):
            return True
        if list(ad.nla_tracks):
            return True
        if list(ad.drivers):
            return True
    if obj.parent is not None:
        return True
    if obj.constraints:
        return True
    return False


def _apply_matrix_np(mat, positions):
    """Apply a 4x4 mathutils.Matrix to an (N,3) numpy array. Returns (N,3) float64."""
    m = numpy.array(mat, dtype=numpy.float64)
    return positions @ m[:3, :3].T + m[:3, 3]


def _needs_after_deformers(object_type, obj):
    """True when the object's MESH_CACHE must sit after upstream deformers.

    STATIC colliders always need it (captured-deformation or fcurve
    animation flows into the simulator). SHELL/SOLID/ROD cloths inherit
    the same need whenever they carry a deforming modifier stack
    (Armature, Lattice, ...) that would otherwise re-deform the solver's
    PC2 output on top of itself.
    """
    from .utils import has_deforming_modifier_stack
    return object_type == "STATIC" or has_deforming_modifier_stack(obj)


# ---------------------------------------------------------------------------
# Animation helpers (main-thread only)
# ---------------------------------------------------------------------------

def _group_types():
    """``{uuid: object type}`` over the active groups of the scene, the first
    group holding an object deciding it."""
    types = {}
    for group in iterate_active_object_groups(bpy.context.scene):
        for assigned in group.assigned_objects:
            types.setdefault(assigned.uuid, group.object_type)
    return types


def _group_type_of(obj, types=None):
    """The object type of the active group *obj* is assigned to, or None.

    *types* is :func:`_group_types`, for a caller that asks for many objects:
    each ask would otherwise walk every group, so a frame that starts the
    caches of N objects cost N squared.
    """
    from .uuid_registry import get_object_uuid
    uid = get_object_uuid(obj)
    if not uid:
        return None
    if types is None:
        types = _group_types()
    return types.get(uid)


def _stitches_to_close(context, world_by_uuid):
    """``(sewn, stitch)`` of every merge pair of the scene whose two objects
    are in *world_by_uuid* and whose stitch is not solved as a weld."""
    from ..mesh_ops.merge_ops import _member_types, pair_is_sewn, pair_welds
    found = []
    pairs = get_addon_data(context.scene).state.merge_pairs
    # Read once a frame: it walks every object of every group.
    member_types = _member_types(context.scene) if len(pairs) else {}
    for pair in pairs:
        text = pair.cross_stitch_json
        # A welded seam arrives closed: both sides are the same solved vertex.
        if not text or pair_welds(context.scene, pair, member_types):
            continue
        stitch = stitch_cache.stitch_of(
            stitch_cache.slot_of(context.scene, pair), text,
        )
        if stitch.error is not None:
            raise ValueError(
                f"client: the stored stitch of merge pair {pair.object_a} <-> "
                f"{pair.object_b} cannot be read ({stitch.error}); click Re-snap"
            )
        if not stitch.is_object:
            raise ValueError(
                f"client: the stored stitch of merge pair {pair.object_a} <-> "
                f"{pair.object_b} is not an object; click Re-snap"
            )
        if (stitch.source_uuid not in world_by_uuid
                or stitch.target_uuid not in world_by_uuid):
            continue
        if not stitch.has_ind or not stitch.has_w:
            raise ValueError(
                f"client: the stored stitch of merge pair {pair.object_a} <-> "
                f"{pair.object_b} has no index or weight rows; click Re-snap"
            )
        found.append((pair_is_sewn(pair), stitch))
    return found


def _stitch_rows(stitch, world_by_uuid):
    """``Stitch.rows`` of *stitch*, the rows its objects have vertices for."""
    n_src = len(world_by_uuid[stitch.source_uuid])
    n_tgt = len(world_by_uuid[stitch.target_uuid])
    sources, corners, weights = stitch.rows()
    inside = (sources < n_src) & (corners < n_tgt).all(axis=1)
    over = (stitch.layers if stitch.layers is not None
            else numpy.ones(len(sources), dtype=numpy.int64))
    return sources[inside], corners[inside], weights[inside], over[inside]


def _close_sewn_seams(context, world_by_uuid, stitches):
    """Bring the two edges of every sewn seam together (``seam_close``).

    Only a tie between two EDGES of the cloth is a slit to close. A piece sewn
    onto the middle of another, a patch pocket or a button's threads, lies on
    top of it a contact distance away, and closing that would push one cloth
    into the other: such a tie is shown as solved.

    The other cloth of the scene stays where it is, and no layer is taken
    through it or through another (``seam_clear``).
    """
    from . import seam_close
    from .numpy_mesh_utils import loop_triangle_indices
    from .encoder.params import object_contact_lengths
    from .numpy_mesh_utils import edge_vertex_indices, loop_edge_indices
    from .uuid_registry import get_object_by_uuid, object_index

    sewn = [stitch for is_sewn, stitch in stitches if is_sewn]
    if not sewn:
        return
    uids = list(dict.fromkeys(
        uid for stitch in sewn
        for uid in (stitch.source_uuid, stitch.target_uuid)))
    n_sewn = len(uids)
    reach_of, start_of, edges, borders, faces = {}, {}, [], [], []
    count = 0
    with object_index():
        for group in iterate_active_object_groups(context.scene):
            for assigned in group.assigned_objects:
                if assigned.uuid in uids and assigned.uuid not in reach_of:
                    reach_of[assigned.uuid] = sum(
                        object_contact_lengths(group, assigned))
                elif (group.object_type == "SHELL"
                        and assigned.uuid in world_by_uuid
                        and assigned.uuid not in uids):
                    uids.append(assigned.uuid)
        for uid in uids:
            mesh = get_object_by_uuid(uid).data
            # Read as attribute layers: this runs on every fetched frame.
            cloth, border = seam_close.cloth_edges(
                loop_edge_indices(mesh), edge_vertex_indices(mesh), len(world_by_uuid[uid]))
            start_of[uid] = count
            edges.append(cloth + count)
            borders.append(border)
            faces.append(loop_triangle_indices(mesh).astype(numpy.int32) + count)
            count += len(border)
    border = numpy.concatenate(borders)

    rows = []
    for stitch in sewn:
        sources, corners, weights, over = _stitch_rows(stitch, world_by_uuid)
        sources = sources + start_of[stitch.source_uuid]
        corners = corners + start_of[stitch.target_uuid]
        edge = border[sources] & seam_close.on_border(corners, weights, border)
        reach = reach_of[stitch.source_uuid] + reach_of[stitch.target_uuid]
        # The outermost of n folded layers is held up to n contact distances away.
        rows.append((sources[edge], corners[edge], weights[edge],
                     reach * over[edge]))
    sources, corners, weights, reach = map(numpy.concatenate, zip(*rows))

    # The rows beside a seam share its motion, but not a vertex that another
    # pair is snapped by: that pair is shown exactly as without the seam.
    held = numpy.zeros(count, dtype=bool)
    if n_sewn < len(uids):
        held[start_of[uids[n_sewn]]:] = True
    for is_sewn, stitch in stitches:
        if is_sewn:
            continue
        snapped, onto, _weights, _over = _stitch_rows(stitch, world_by_uuid)
        if stitch.source_uuid in start_of:
            held[snapped + start_of[stitch.source_uuid]] = True
        if stitch.target_uuid in start_of:
            held[onto.ravel() + start_of[stitch.target_uuid]] = True

    closed = seam_close.close_seams(
        numpy.concatenate([world_by_uuid[uid] for uid in uids]),
        sources, corners, weights, reach, numpy.concatenate(edges), held,
        numpy.concatenate(faces))
    for uid in uids[:n_sewn]:
        start = start_of[uid]
        world_by_uuid[uid][:] = closed[start:start + len(world_by_uuid[uid])]


def _apply_post_snap_closure(context, world_by_uuid):
    """Show the stitches of one frame closed, in world space, across the
    per-object reconstructed position arrays.

    ``world_by_uuid`` maps object uuid -> ndarray (N, 3) of that object's
    deformed positions for the frame, indexed by the object's local vertex
    (mesh) or sample (rod) index, which is the same index space the stitch
    data uses. Arrays are mutated in place.

    Sewn seams first: both edges meet halfway (``_close_sewn_seams``). Then
    every stitched source vertex of the snap/merge pairs moves exactly onto its
    target (every supported type pair, solids reconstructed via surface
    embedding upstream), and the intra-object loose-edge stitches close.
    The caller gates this on the global ``post_snap_exactly`` toggle.
    """
    stitches = _stitches_to_close(context, world_by_uuid)
    _close_sewn_seams(context, world_by_uuid, stitches)
    # Snapshot so chained stitches read original (pre-move) targets.
    snap = {uid: arr.copy() for uid, arr in world_by_uuid.items()}
    for is_sewn, stitch in stitches:
        if is_sewn:
            continue
        # The snap-time JSON keeps the source as a single Blender vertex (the
        # SOLID-source tet re-projection is solver-only), so this Blender-space
        # closure snaps that source vertex onto the target barycentric point.
        # Where two rows name one vertex the last one holds.
        sources, corners, weights, _over = _stitch_rows(stitch, world_by_uuid)
        tgt = snap[stitch.target_uuid]
        world_by_uuid[stitch.source_uuid][sources] = (
            weights[:, 0:1] * tgt[corners[:, 0]]
            + weights[:, 1:2] * tgt[corners[:, 1]]
            + weights[:, 2:3] * tgt[corners[:, 2]]
        )

    from .uuid_registry import object_index
    # Each object of every group is found by UUID: one walk of the file serves
    # them all, where Blender's lookup by name walks the object list once per
    # object, per frame. Nothing here adds, removes or renames an object.
    with object_index():
        _close_loose_stitches(context, world_by_uuid, snap)


def _close_loose_stitches(context, world_by_uuid, snap):
    # Intra-object loose-edge stitches. Skip ROD: every rod edge is
    # "loose", so averaging endpoints would corrupt the rod.
    from .encoder import detect_stitch_edges
    from .encoder.params import object_contact_lengths
    from .uuid_registry import get_object_uuid, resolve_assigned
    for group in iterate_active_object_groups(context.scene):
        if group.object_type == "ROD":
            continue
        for obj_ref in group.assigned_objects:
            if not obj_ref.included:
                continue
            obj = resolve_assigned(obj_ref)
            if not obj or obj.type != "MESH":
                continue
            uid = get_object_uuid(obj)
            if uid is None or uid not in world_by_uuid:
                continue
            sd = detect_stitch_edges(obj.data)
            if not sd:
                continue
            # The object's own distances, since a stitch is closed
            # against the gap the solver held THIS object to.
            gap, offset = object_contact_lengths(group, obj_ref)
            thr = 2 * gap + offset
            arr = world_by_uuid[uid]
            base = snap[uid]
            Ind, _ = sd
            v1 = numpy.asarray(Ind[:, 0], dtype=numpy.intp)
            v2 = numpy.asarray(Ind[:, 1], dtype=numpy.intp)
            ok = (v1 < len(arr)) & (v2 < len(arr))
            v1, v2 = v1[ok], v2[ok]
            close = numpy.linalg.norm(base[v1] - base[v2], axis=1) < thr
            v1, v2 = v1[close], v2[close]
            mid = 0.5 * (base[v1] + base[v2])
            arr[v1] = mid
            arr[v2] = mid


def _validate_curve_mapping(display_name, map_indices, vert, spline_meta):
    # display_name is used ONLY for human-readable error text. Internal
    # routing is UUID-based via the tuples constructed in apply_animation.
    if len(map_indices) == 0:
        raise ValueError(f"Missing animation mapping for curve '{display_name}'.")
    mi = numpy.asarray(map_indices)
    if numpy.any((mi < 0) | (mi >= len(vert))):
        raise ValueError(f"Curve mapping out of range for '{display_name}'.")
    required = 0
    for meta in spline_meta:
        required += len(meta.get("params", []))
    if len(map_indices) < required:
        raise ValueError(
            f"Curve mapping too short for '{display_name}': need {required}, got {len(map_indices)}."
        )


def _simulated_point_count(obj):
    """Number of positions a solve writes back to *obj*: a mesh's vertices,
    or a Hair Curves object's points, each of which is a rod vertex."""
    if obj.type == "CURVES":
        return len(obj.data.points)
    return len(obj.data.vertices)


def _validate_mesh_mapping(display_name, obj, map_indices, surface_map, vert):
    # display_name is used ONLY for human-readable error text.
    n_verts = _simulated_point_count(obj)
    mi = numpy.asarray(map_indices)
    if surface_map is None:
        if len(mi) < n_verts:
            raise ValueError(
                f"Mesh mapping too short for '{display_name}': need {n_verts}, got {len(mi)}."
            )
        used = mi[:n_verts]
        if numpy.any((used < 0) | (used >= len(vert))):
            raise ValueError(f"Mesh mapping out of range for '{display_name}'.")
        return

    tri_indices, coefs, surf_tri = surface_map
    if len(tri_indices) < n_verts or len(coefs) < n_verts:
        raise ValueError(
            f"Surface mapping too short for '{display_name}': need {n_verts} entries."
        )
    ti_arr = numpy.asarray(tri_indices[:n_verts])
    if numpy.any((ti_arr < 0) | (ti_arr >= len(surf_tri))):
        raise ValueError(f"Surface triangle index out of range for '{display_name}'.")
    st_arr = numpy.asarray(surf_tri)
    tris_used = st_arr[ti_arr]
    if tris_used.shape[1] != 3:
        raise ValueError(f"Surface triangle shape is invalid for '{display_name}'.")
    if numpy.any((tris_used < 0) | (tris_used >= len(mi))):
        raise ValueError(f"Surface map index out of range for '{display_name}'.")
    mapped = mi[tris_used]
    if numpy.any((mapped < 0) | (mapped >= len(vert))):
        raise ValueError(f"Surface vertex mapping out of range for '{display_name}'.")


def _gap_fill_poses(obj, n_verts, group_types=None):
    """Compute the per-frame poses used to fill frames before the first
    real simulation frame arrives.

    Returns ``(rest_co, sd_cache_world)``:

    - ``rest_co``: ``(n_verts, 3)`` fallback pose, in object-LOCAL space. The
      object's rest cage, replaced by the deform-evaluated pose (Geometry
      Nodes, Armature, ...) at the CURRENT frame when the stack deforms
      vertices, and by the curve rest CVs for a CURVE. The MESH_CACHE
      modifier is excluded from the eval so we don't read prior solver
      output back in. The caller re-evaluates the deformed pose at each gap
      frame's own frame; this snapshot is only its last-resort fallback.
    - ``sd_cache_world``: ``(n_frames, n_verts, 3)``, as stored (single
      precision), for a Case-3 STATIC
      collider that carries a captured-deformation cache, else ``None``. When
      present, gap frame ``i`` should use ``sd_cache_world[i]`` (the
      depsgraph-baked pose) in preference to ``rest_co``.

    The cache is returned in WORLD space, deliberately un-projected. MESH_CACHE
    reads object-LOCAL positions and Blender re-applies the object's own
    animated transform on top, so each gap frame has to be divided by the
    matrix_world of ITS OWN frame. Projecting the whole cache here with a single
    matrix would silently bake in whichever frame the scene happened to be
    parked on; the caller does the per-frame projection.
    """
    if obj.type == "CURVE":
        from .curve_rod import get_curve_rest_cvs
        return get_curve_rest_cvs(obj), None

    if obj.type == "CURVES":
        # The groom, or the pose its stack gives it in front of the cache.
        # The caller re-reads that pose at each gap frame's own frame.
        from .hair_curves import eval_local_positions, local_positions
        pose = eval_local_positions(obj)
        if pose is None or len(pose) != n_verts:
            pose = local_positions(obj)
        return pose.astype(numpy.float64), None

    rest_co = numpy.empty(n_verts * 3, dtype=numpy.float64)
    obj.data.vertices.foreach_get("co", rest_co)
    rest_co = rest_co.reshape(n_verts, 3)
    # A deform-only modifier stack (Geometry Nodes, Armature, ...) makes
    # the visible pose diverge from the rest cage. Gap-fill from the
    # deform-evaluated pose so frames before the first sim arrival (notably
    # PC2 frame 0 / scene frame 1) match the shape the solver started from,
    # instead of showing the flat rest mesh for one frame.
    from .utils import (
        eval_deform_local_positions,
        has_deforming_modifier_stack,
    )
    if has_deforming_modifier_stack(obj):
        from .pc2 import display_only_modifier_names
        deform_co = eval_deform_local_positions(
            obj, exclude_modifier_names=display_only_modifier_names(
                obj, _group_type_of(obj, group_types),
            ),
        )
        if deform_co is not None and len(deform_co) == n_verts:
            rest_co = deform_co.astype(numpy.float64)
    # Case 3 STATIC: gap-fill from the captured-deformation cache instead
    # of the undeformed rest mesh, so frames before the first sim arrival
    # still show the depsgraph-baked pose at each gap frame.
    sd_cache_world = None
    if has_static_deform_animation(obj):
        sd_cache = get_static_deform_cache(obj)
        if sd_cache is not None and sd_cache.shape[1] == n_verts:
            # As stored (single precision): a frame is widened when it is
            # used. Widening the whole capture held it twice over, 2.4 GB
            # for 500,000 vertices x 200 frames, to read the few leading
            # rows a fetch's gap frames take.
            sd_cache_world = sd_cache
    return rest_co, sd_cache_world


def _evaluates_to_its_mesh(obj, hidden) -> bool:
    """True when the depsgraph can only give *obj*'s own mesh positions back
    with the *hidden* modifiers off: a mesh out of Edit Mode, with no shape
    keys, no animation of its own data and no other modifier shown."""
    if obj.type != "MESH":
        return False
    data = obj.data
    return (
        not data.is_editmode
        and data.shape_keys is None
        and data.animation_data is None
        and not any(
            m.show_viewport and m.name not in hidden for m in obj.modifiers
        )
    )


def _append_leading_gap_frames(pc2_path, frame_idx, n_verts, obj, start_frame,
                               carry=None, rows=None):
    """Append gap frames covering PC2 indices ``[0, frame_idx)`` so the
    next appended real frame lands at PC2 index ``frame_idx``. *rows* is what
    :func:`_leading_gap_rows` gave for them, when the caller read it earlier.
    """
    if rows is None:
        with _with_grouped_evaluated():
            rows = _leading_gap_rows(
                frame_idx, n_verts, obj, start_frame, carry=carry)
    for row in rows:
        append_pc2_frame(pc2_path, row, n_verts)


def _with_grouped_evaluated():
    """Matrices are read with every grouped object evaluated: a hidden one's
    stays at the frame it was last seen (see ``_evaluated_objects``)."""
    from .encoder.mesh import _evaluated_objects
    return _evaluated_objects(bpy.context)


def _leading_gap_rows(frame_idx, n_verts, obj, start_frame, carry=None,
                      group_types=None) -> list:
    """The poses of the gap frames ``[0, frame_idx)`` of *obj*, one array per
    frame (a pose that repeats is the same array each time).

    Uses the Case-3 captured-deformation pose per frame when available,
    falling back to the deform-evaluated pose re-read at each gap frame.
    Shared by the file-create path and the recovery path that finds an
    existing but 0-frame (header-only) PC2 file on disk.

    Every gap frame must be built AT ITS OWN FRAME (PC2 index ``i`` is
    Blender frame ``i + start_frame``), the same way the real-frame path
    does, in both branches:

    - The captured cache is in world space, so each gap frame is divided
      by the matrix_world of its own frame. Using one matrix for every gap
      frame instead offsets the frame by exactly how far the object travels
      between the frame the scene is parked on and the gap frame, which
      surfaced as a moving STATIC being visibly out of place on the first
      frame while every later frame landed on its captured pose exactly.
    - The fallback pose is object-LOCAL, so no matrix is involved, but the
      evaluated pose itself (armature, shape keys, Geometry Nodes, ...) is
      frame-dependent and must be re-read with the scene set to each gap
      frame. A single snapshot bakes in the parked frame's pose: fetch
      never downloads solver frame 0 (the initial state), so PC2 index 0
      always comes from this gap-fill, and an armature-driven SOLID
      collider showed the parked frame's pose on Blender frame 1 while
      every later frame was correct.

    ``carry`` is the object's ``_transfer_carry``. The captured cache is
    carried by it before the division, as the real frames are. The local
    fallback pose needs no carry: MESH_CACHE already shows it at the object.
    """
    if frame_idx <= 0:
        return []
    rows = []
    rest_co, sd_cache_world = _gap_fill_poses(obj, n_verts, group_types)
    if sd_cache_world is None:
        if obj.type not in ("MESH", "CURVES"):
            # CURVE gap frames use the rest CVs; rod playback has no
            # depsgraph-evaluated per-frame local pose to draw from.
            return [rest_co] * frame_idx
        from .pc2 import display_only_modifier_names
        from .utils import eval_deform_local_positions
        hidden = display_only_modifier_names(
            obj, _group_type_of(obj, group_types))
        # Every gap frame of such a mesh is the mesh itself, so it is not
        # evaluated: each evaluation follows the cache modifier just added to
        # the object before it, and Blender rebuilds its whole dependency
        # graph for that, once per object.
        if _evaluates_to_its_mesh(obj, hidden):
            return [rest_co] * frame_idx
        scene = bpy.context.scene
        saved_frame = frame_mark(scene)
        # The scene is moved only when it is not already at the gap frame,
        # which is where a live run's first frame usually finds it: setting
        # the frame it is on evaluated the whole scene again, once per
        # object, on the first frame of every run.
        try:
            for gap_i in range(frame_idx):
                if scene.frame_current != gap_i + start_frame:
                    scene.frame_set(gap_i + start_frame)
                co = eval_deform_local_positions(
                    obj, exclude_modifier_names=hidden,
                )
                if co is None or len(co) != n_verts:
                    co = rest_co
                rows.append(numpy.asarray(co, dtype=numpy.float64))
        finally:
            if not at_mark(scene, saved_frame):
                restore_mark(scene, saved_frame)
        return rows

    # A collider whose matrix_world is the same on every frame (no animation,
    # parent, constraint or driver) needs the matrix read only once.
    per_frame = _needs_per_frame_matrix(obj)
    scene = bpy.context.scene
    saved_frame = frame_mark(scene)
    constant_inv = (
        None if per_frame
        else numpy.array(inv_world_matrix(obj), dtype=numpy.float64)
    )
    try:
        for gap_i in range(frame_idx):
            if gap_i >= sd_cache_world.shape[0]:
                rows.append(rest_co)
                continue
            if per_frame:
                scene.frame_set(gap_i + start_frame)
                inv = numpy.array(inv_world_matrix(obj), dtype=numpy.float64)
            else:
                inv = constant_inv
            # The cache is the world motion the solver was given, so it moves
            # with the object the way the solver's own frames do.
            if carry is not None:
                inv = inv @ carry
            local = (sd_cache_world[gap_i].astype(numpy.float64)
                     @ inv[:3, :3].T + inv[:3, 3])
            rows.append(local)
    finally:
        if per_frame and not at_mark(scene, saved_frame):
            restore_mark(scene, saved_frame)
    return rows


def _starts_a_cache(obj, n_verts) -> bool:
    """True when the next frame written for *obj* creates its cache file, so
    the gap frames in front of it are read first."""
    key = object_pc2_key_readonly(obj)
    if not key:
        return True
    pc2_path = get_pc2_path(key)
    return (not os.path.exists(pc2_path)
            or read_pc2_n_verts(pc2_path) != n_verts
            or read_pc2_frame_count(pc2_path) < 1)


# Credit: EntityinArray reported fetched results ignoring a moved parent
# (GitHub issue #167).
def _write_mesh_frame_to_pc2(obj, map_vert, blender_frame, start_frame,
                              n_verts_override=None,
                              place_after_deformers=False,
                              carry=None, gap_rows=None):
    """Write a single frame to the object's PC2 file.

    Works for both mesh objects (vertex positions) and curve objects
    (CV positions in Blender's modifier layout).

    The PC2 file is keyed on the object's UUID so it survives renames;
    ``object_pc2_key`` migrates a legacy ``{obj.name}.pc2`` to the new
    location the first time it's accessed.

    Creates the file + MESH_CACHE modifier on the first arriving frame
    (regardless of frame index).  Fills gap frames when frames are
    skipped during live simulation preview. For STATIC meshes with a
    captured-deformation cache, the gap-fill draws from the cache so
    pre-real-frame display matches the depsgraph-baked pose at each
    gap frame, not the undeformed rest mesh.
    """
    n_verts = (
        n_verts_override if n_verts_override is not None
        else _simulated_point_count(obj)
    )
    key = object_pc2_key(obj)
    pc2_path = get_pc2_path(key)
    # PC2 index 0 is the solve's first frame, which plays back at Blender frame
    # ``start_frame``; the MESH_CACHE modifier carries the same offset so the
    # index and the timeline stay in step.
    frame_idx = blender_frame - start_frame

    # If the cache on disk was recorded with a different vertex count
    # (e.g. the user edited the mesh and re-transferred), discard it and
    # start fresh — appending/overwriting against a stale header produces
    # a corrupt PC2 that MESH_CACHE silently ignores.
    file_present = os.path.exists(pc2_path)
    # Asked before anything is written: a Curve's cache then needs only the
    # frames this call writes read in, not the whole file again.
    cache_untouched = obj.type == "CURVE" and curve_cache_untouched(key)
    if file_present:
        try:
            cached_n_verts = read_pc2_n_verts(pc2_path)
        except (OSError, struct.error) as e:
            raise RuntimeError(
                f"cannot read the PC2 header of {pc2_path}: {e}"
            ) from e
        if cached_n_verts != n_verts:
            try:
                cache_files.release(pc2_path)
                os.remove(pc2_path)
            except OSError as e:
                raise RuntimeError(
                    f"cannot discard the PC2 cache {pc2_path}, recorded "
                    f"with {cached_n_verts} vertices for a mesh of "
                    f"{n_verts}: {e}"
                ) from e
            clear_gap_tracking(key)
            file_present = False

    # An existing file whose header reports 0 frames (header-only: an
    # interrupted write between create and the first append, a disk-full
    # error mid-sequence, or external truncation) has no frame 0 to
    # duplicate, so it cannot go through the fill_gap_frames path below.
    # Treat it like a missing file and re-run the create/gap-fill flow so
    # the appended real frame still lands at PC2 index ``frame_idx``.
    if file_present:
        try:
            current_frame_count = read_pc2_frame_count(pc2_path)
        except (OSError, struct.error) as e:
            raise RuntimeError(
                f"cannot read the PC2 header of {pc2_path}: {e}"
            ) from e
        file_present = current_frame_count >= 1

    if not file_present:
        # First frame to arrive (or a 0-frame file we discard): create
        # PC2, gap-fill up to this frame, and write the real data.
        os.makedirs(os.path.dirname(pc2_path), exist_ok=True)
        create_pc2_file(pc2_path, n_verts, start=0.0, sampling=1.0)
        # Fill gap frames [0, frame_idx).
        _append_leading_gap_frames(pc2_path, frame_idx, n_verts, obj, start_frame,
                                   carry=carry, rows=gap_rows)
        # Write the actual simulation frame
        append_pc2_frame(pc2_path, map_vert, n_verts)
        mark_real_frame(key, frame_idx)
        if obj.type == "CURVE":
            # Curves use persistent handlers (MESH_CACHE doesn't work with curves)
            load_curve_cache(key)
            ensure_curve_handler()
        elif obj.type == "CURVES":
            # Hair Curves play back through the same handler, which writes
            # the frame to a point attribute; the ContactSolverCache placed
            # here is the Geometry Nodes modifier that sets the positions
            # from it.
            load_hair_cache(key)
            ensure_curve_handler()
            from .hair_curves import setup_cache_modifier
            setup_cache_modifier(obj)
        else:
            setup_mesh_cache_modifier(
                obj, pc2_path, frame_start=float(start_frame),
                place_after_deformers=place_after_deformers,
            )
    else:
        written = (min(frame_idx, current_frame_count), frame_idx + 1)
        if frame_idx >= current_frame_count:
            if frame_idx > current_frame_count:
                fill_gap_frames(
                    pc2_path, current_frame_count - 1, frame_idx, n_verts,
                    obj_key=key,
                )
            append_pc2_frame(pc2_path, map_vert, n_verts)
        else:
            overwrite_pc2_frame(pc2_path, frame_idx, map_vert, n_verts)
        if obj.type == "CURVE":
            load_curve_cache(key, written if cache_untouched else None)
            ensure_curve_handler()
        elif obj.type == "CURVES":
            load_hair_cache(key)
            ensure_curve_handler()
        mark_real_frame(key, frame_idx)


# ---------------------------------------------------------------------------
# apply_animation — called from main-thread timer
# ---------------------------------------------------------------------------

# Per-tick cap on apply work during a "Fetch All" batch. The FramePump
# modal fires every 0.1s; processing one frame per tick lets the main
# thread yield between frames so tag_redraw can paint and the progress
# bar advances visibly. Without a cap the worker thread refills the
# queue as fast as the consumer drains it and the loop never exits,
# blocking redraws for the entire fetch. Live sim (total==0) bypasses
# this cap to drain everything inline and avoid viewport flicker.
_BATCH_FRAMES_PER_TICK = 1


def _stamp_record_run(record, run: str, upload: str) -> None:
    """Stamp the scene's record of fetched frames with *run* and *upload*, the
    run and the upload the add-on knows its frames to be of, on the entry just
    recorded and, when the record named another, on every entry.

    The engine drops the record whenever an answer names a run other than
    the one known, unless it is this add-on's own start (whose resume keeps
    the frames below its checkpoint, the same frames in both runs) or a run
    resumed from the one known (whose frames up to its start the record
    keeps, stamped with the new run), so the record is of the run known
    whenever it takes a frame. What a later
    connection reads off the record (``Connected.saved_run_id``) is then the
    run all of its frames are of.
    """
    if not record:
        return
    if (record[0].run, record[0].upload) != (run, upload):
        for item in record:
            item.run, item.upload = run, upload
    else:
        last = record[len(record) - 1]
        last.run, last.upload = run, upload


def _display_pins_by_uuid(display_pin_map, display_pin_frame, n):
    """Group solver frame ``n``'s display-pin positions by object.

    Returns ``{uuid: [(blender_index, world_positions), ...]}`` holding only
    the blocks still pinned at that frame, or ``{}`` when the session writes
    no display pins. ``display_pin_frame`` is ``(active, positions)`` as the
    effect runner parsed it from ``display_pin_<n>.bin``.
    """
    if not display_pin_map:
        return {}
    if display_pin_frame is None:
        raise ValueError(
            f"client: display pins are missing for solver frame {n}"
        )
    active, positions = display_pin_frame
    blocks = display_pin_map["blocks"]
    if len(active) != len(blocks) or len(positions) != display_pin_map["n_total"]:
        raise ValueError(
            f"client: display pins for solver frame {n} hold {len(active)} "
            f"blocks and {len(positions)} positions, but the session's map "
            f"has {len(blocks)} blocks and {display_pin_map['n_total']} positions"
        )
    grouped = {}
    for (uuid, blender_index, offset), is_active in zip(blocks, active, strict=True):
        if not is_active:
            continue
        rows = positions[offset:offset + blender_index.size]
        grouped.setdefault(uuid, []).append((blender_index, rows))
    return grouped


def _still_assigned(scene, uids) -> set:
    """The UUIDs of *uids* whose object exists and an active group of *scene*
    holds: a frame being applied writes only to those."""
    from .uuid_registry import get_object_by_uuid, object_index

    held = {
        assigned.uuid
        for group in iterate_active_object_groups(scene)
        for assigned in group.assigned_objects
    }
    # One walk of the file finds every object: Blender's lookup by name walks
    # the object list, so a lookup per object grew with the square of the count.
    with object_index():
        return {uid for uid in uids
                if uid in held and get_object_by_uuid(uid) is not None}


# How many times a suspended apply has been taken up again: the interface ran
# in between, and what it holds of the scene is read again.
_apply_resumes = 0


def latest_blender_frame(latest: int | None, frame: int) -> int:
    """The later of the frame applied so far (None before the first) and the
    one just applied."""
    return frame if latest is None else max(latest, frame)


def _apply_single_frame_steps(context, n, vert, map_by_uuid, surface_map_by_uuid,
                              target_objects, world_inv_by_uuid, start_frame,
                              curve_fit_cache=None, *, display_pins_by_uuid):
    """Process one simulation frame: write vertex/CV data to PC2 files.

    A generator. Everything read from Blender (matrices, the stitch
    closure) is read before the first yield; after that it yields once per
    object written, so the caller can hand the main thread back between
    cache files. Its return value is the frame's Blender frame.

    Both mesh and curve objects are written to PC2 without calling
    frame_set() here — the caller has already done so for frame N when
    any target needs a per-frame matrix. World-to-local conversion picks
    the per-frame inverse from ``world_inv_by_uuid`` for targets with an
    animated matrix_world, falling back to the target's pre-snapshotted
    ``constant_inv`` for everyone else.

    ``curve_fit_cache`` is an optional ``{uuid: (cache_list, params_data)}``
    dict pre-populated by :func:`apply_animation` so each curve's
    pseudo-inverse is computed once per fetch session instead of once per
    frame. The fit matrix only depends on the spline parameterisation
    (segment indices, ``t``, weights, cyclic flag), which is frame-
    invariant.
    """
    # Solver frame 0 is the pose at the starting frame, so solver frame n
    # displays on Blender frame n + start_frame.
    blender_frame = n + start_frame

    from .curve_rod import apply_fit_cached, build_fit_cache, get_curve_cv_count

    # Phase 1: reconstruct every object's deformed positions for this frame,
    # carried in WORLD space so the post-snap closure can move stitched
    # vertices across objects in one common frame. Solid surfaces are
    # reconstructed in LOCAL space first (their embedding normal coef is in
    # local units) then converted to world; the world->local matrix is
    # reapplied at write time.
    world_by_uuid = {}
    records = []
    for target in target_objects:
        uid = target.uuid
        obj = target.obj
        map = target.map
        if target.needs_per_frame:
            mat = world_inv_by_uuid[uid]
        else:
            mat = target.constant_inv
        # World to local is carry-then-divide (``_transfer_carry``), so every
        # use of ``mat`` below, the frame-embedding reconstruction included,
        # sees the output already moved with the object.
        if target.carry is not None:
            mat = numpy.asarray(mat, dtype=numpy.float64) @ target.carry

        if obj.type == "CURVE":
            cached = curve_fit_cache.get(uid) if curve_fit_cache is not None else None
            if cached is None:
                cached = build_fit_cache(obj)
                if curve_fit_cache is not None:
                    curve_fit_cache[uid] = cached
            cache_list, params_data = cached
            if not params_data.get("splines"):
                continue
            _validate_curve_mapping(uid, map, vert, params_data["splines"])
            # Rod samples are already world-space solver output.
            world_sim = numpy.array(vert[map], dtype=numpy.float64)
            world_by_uuid[uid] = world_sim
            records.append({
                "kind": "curve", "uuid": uid, "obj": obj, "mat": mat, "world": world_sim,
                "cache_list": cache_list, "params": params_data,
            })
            continue

        # STATIC colliders (and any cloth with a deforming modifier stack)
        # need their MESH_CACHE after the upstream deformers so PC2 wins.
        place_after_deformers = _needs_after_deformers(target.object_type, obj)

        # --- Mesh path ---
        surface_map = surface_map_by_uuid.get(uid)
        _validate_mesh_mapping(uid, obj, map, surface_map, vert)
        if surface_map is not None:
            # Frame-embedding reconstruction p' = x0' + c1*b1' + c2*b2' + c3*n.
            # Done in LOCAL space (corners converted via mat first) because c3
            # carries local-space length units; mixing it with world-space
            # corners would inject a scale-dependent rest-pose offset.
            tri_indices_arr, coefs_arr, surf_tri_arr = surface_map
            n_verts = _simulated_point_count(obj)
            ti = numpy.asarray(tri_indices_arr[:n_verts])
            c = numpy.asarray(coefs_arr[:n_verts], dtype=numpy.float64)
            tris = numpy.asarray(surf_tri_arr)[ti]
            v0 = _apply_matrix_np(mat, vert[map[tris[:, 0]]])
            v1 = _apply_matrix_np(mat, vert[map[tris[:, 1]]])
            v2 = _apply_matrix_np(mat, vert[map[tris[:, 2]]])
            b1 = v1 - v0
            b2 = v2 - v0
            nrm = numpy.cross(b1, b2)
            n_sq = numpy.einsum("ij,ij->i", nrm, nrm)
            # Guard against deformed degenerate triangles: drop the normal
            # term instead of dividing by ~0. Matches the kernel's fallback.
            safe = n_sq > 1e-20
            inv_nlen = numpy.zeros_like(n_sq)
            inv_nlen[safe] = 1.0 / numpy.sqrt(n_sq[safe])
            n_hat = nrm * inv_nlen[:, None]
            map_vert_local = (
                v0 + c[:, 0:1] * b1 + c[:, 1:2] * b2 + c[:, 2:3] * n_hat
            )
            mat_to_world = numpy.linalg.inv(numpy.array(mat, dtype=numpy.float64))
            world_vert = _apply_matrix_np(mat_to_world, map_vert_local)
        else:
            # A Hair Curves object takes this branch too: its points are the
            # rod vertices, one to one.
            n_verts = _simulated_point_count(obj)
            world_vert = numpy.array(vert[map[:n_verts]], dtype=numpy.float64)
        # A vertex an exact pin holds goes where its script puts it. The
        # solver evaluated that script at this frame's time
        # (display_pin_<N>.bin), so the vertex is not reconstructed from a
        # tetrahedral surface that cannot represent it exactly.
        for blender_index, rows in display_pins_by_uuid.get(uid, ()):
            if blender_index.size and int(blender_index.max()) >= len(world_vert):
                raise ValueError(
                    f"client: display pins for '{obj.name}' reach vertex "
                    f"{int(blender_index.max())}, but it has {len(world_vert)}"
                )
            world_vert[blender_index] = rows
        world_by_uuid[uid] = world_vert
        records.append({
            "kind": "mesh", "uuid": uid, "obj": obj, "mat": mat, "world": world_vert,
            "after": place_after_deformers, "carry": target.carry,
        })

    # Phase 2: snap every stitched source vertex exactly onto its target
    # (world space), across all object types, when the global toggle is on.
    if get_addon_data(context.scene).state.post_snap_exactly:
        _apply_post_snap_closure(context, world_by_uuid)

    # The gap frames of every mesh whose cache this frame creates are read
    # before any of those caches is written. Writing one adds a modifier, and
    # the next pose evaluated after that has Blender rebuild its dependency
    # graph, once per object: read in between, a first frame took a time that
    # grew with the square of the object count.
    alive, read_at = None, None
    frame_idx = blender_frame - start_frame
    for rec in records:
        if rec["kind"] != "mesh" or frame_idx <= 0:
            continue
        if read_at != _apply_resumes:
            alive = _still_assigned(context.scene, [r["uuid"] for r in records])
            group_types = _group_types()
            read_at = _apply_resumes
        if rec["uuid"] not in alive:
            continue
        obj = rec["obj"]
        n_verts = _simulated_point_count(obj)
        if _starts_a_cache(obj, n_verts):
            with _with_grouped_evaluated():
                rec["gap_rows"] = _leading_gap_rows(
                    frame_idx, n_verts, obj, start_frame, carry=rec["carry"],
                    group_types=group_types)
            yield

    # Everything read from Blender is in hand; the caller may stop here.
    yield

    # Phase 3: convert each object's world positions back to local, write PC2.
    # The interface runs between two cache files, so an object can leave its
    # group meanwhile, which deletes its cache: written here, it would get a
    # new cache file and modifier while no group holds it. Such an object is
    # skipped, as the next frame leaves it out, and so is one deleted.
    read_at = None
    for rec in records:
        if read_at != _apply_resumes:
            alive = _still_assigned(context.scene, [r["uuid"] for r in records])
            read_at = _apply_resumes
        if rec["uuid"] not in alive:
            continue
        obj = rec["obj"]
        mat = rec["mat"]
        if rec["kind"] == "curve":
            sim_pos = _apply_matrix_np(mat, rec["world"])
            params_data = rec["params"]
            cache_list = rec["cache_list"]
            all_cvs = []
            vi_offset = 0
            # Counted once: Blender counts the splines by walking them.
            n_splines = len(obj.data.splines)
            for si, spline_meta in enumerate(params_data["splines"]):
                if si >= n_splines:
                    continue
                n_sp_verts = len(spline_meta["params"])
                sp_sim = sim_pos[vi_offset : vi_offset + n_sp_verts]
                cvs = apply_fit_cached(sp_sim, cache_list[si])
                all_cvs.append(cvs)
                vi_offset += n_sp_verts
            if all_cvs:
                curve_cvs = numpy.concatenate(all_cvs, axis=0)
                n_cvs = get_curve_cv_count(obj)
                _write_mesh_frame_to_pc2(obj, curve_cvs[:n_cvs], blender_frame,
                                         start_frame, n_verts_override=n_cvs)
            yield
        else:
            map_vert = _apply_matrix_np(mat, rec["world"])
            _write_mesh_frame_to_pc2(obj, map_vert, blender_frame, start_frame,
                                     place_after_deformers=rec["after"],
                                     carry=rec["carry"],
                                     gap_rows=rec.pop("gap_rows", None))
            yield

    return blender_frame


_heal_logged: set = set()


_hair_released = False


def note_released_hair() -> None:
    """Record that an undo or redo took the playback modifier off Hair Curves
    objects: the next heal pass that runs to its end binds again every one
    with a solve on disk, wherever it is (not by name, which the step may
    have changed back)."""
    global _hair_released
    _hair_released = True


def _heal_released_hair() -> None:
    """Bind again the Hair Curves objects an undo or a redo released.

    The undo takes the playback modifier off EVERY Hair Curves object (see
    ``release_hair_playback_before_step``: the modifier names a node group the
    step frees), so every one with a solve on disk is bound again here, not
    only those of the shown scene's active groups: one in another scene or an
    inactive group stayed without it, with its cache on disk, until something
    touched it. It runs before the groups' own pass, so that a pass that
    raises cannot leave it undone, and clears the flag only when it ran to its
    end. An object already bound is left alone.
    """
    global _hair_released
    if not _hair_released:
        return
    for obj in bpy.data.objects:
        if obj.type == "CURVES" and obj.library is None:
            _heal_hair_cache(obj)
    _hair_released = False


def _heal_hair_cache(obj):
    """Guarantee a Hair Curves object with a solve on disk carries a bound
    ContactSolverCache at the cut of its stack.

    The Hair Curves half of :func:`heal_mesh_caches_if_stale`: a modifier the
    artist deleted comes back, and a stack that gained or lost a modifier in
    front of the cache gets the cache re-placed, so no modifier in front of it
    deforms the solver output a second time. A solve recorded with another
    point count is left alone; the next fetch replaces its file.
    """
    key = object_pc2_key_readonly(obj)
    if not key:
        return
    pc2 = get_pc2_path(key)
    if not os.path.exists(pc2):
        return
    from .hair_curves import cache_modifier_is_bound, setup_cache_modifier
    if cache_modifier_is_bound(obj):
        return
    try:
        if read_pc2_n_verts(pc2) != len(obj.data.points):
            return
        setup_cache_modifier(obj)
    except Exception as e:
        log_key = (pc2, type(e).__name__)
        if log_key not in _heal_logged:
            _heal_logged.add(log_key)
            from ..models.console import console
            console.write(
                f"[heal_mesh_caches] skipping {obj.name}: could not bind "
                f"its cache: {e}"
            )


def _binds_file(mod, path: str) -> bool:
    """True when the Mesh Cache modifier *mod* reads the file at *path*."""
    from .file_identity import same_file

    # Asked of the file system where both exist: macOS ignores case as
    # Windows does but ``normcase`` folds it on Windows only, so a modifier
    # naming data/Case/ after a rename to case.blend was rebound to data/case/
    # there and the folder kept its old case, while Windows left the modifier
    # for Migrate PC2 Cache to move the folder.
    return same_file(bpy.path.abspath(mod.filepath), path)


def heal_mesh_caches_if_stale():
    """For every assigned object in an active group, guarantee that a
    correctly-configured `ContactSolverCache` MESH_CACHE modifier exists
    whenever a matching PC2 file is on disk:

      * no modifier    → create it and point it at the PC2
      * broken modifier (cache_format != PC2 or empty filepath) → rebind
      * modifier placed above a deformer it has to follow → re-place
        (see :func:`cache_placement_is_stale`)
      * vertex count mismatch between live mesh and PC2 → skip (the next
        fresh frame arrival will delete the stale PC2 and start over)

    Runs from the main-thread timer where ID writes are permitted. A rebind
    that fails is reported once and retried on the next tick. Fast early-out
    when everything is already fine.
    """
    scene = bpy.context.scene
    if scene is None:
        return
    from .uuid_registry import object_index
    # One walk of the file answers every assigned object's lookup: a lookup
    # by name walks the object list, so a pass over N objects grew with N
    # squared. The pass adds, removes and renames no object.
    with object_index():
        _heal_mesh_caches(scene)


def _heal_mesh_caches(scene):
    from .uuid_registry import resolve_assigned
    from ..models.groups import iterate_active_object_groups
    from .encoder import resolve_start_frame_or_default
    # Hoisted: this timer fires every 0.1s, so resolve the offset once
    # per tick rather than once per object. Defaulted rather than raised:
    # the timer can tick during addon register, before a start frame exists.
    heal_frame_start = float(resolve_start_frame_or_default(scene))
    _heal_released_hair()
    for g in iterate_active_object_groups(scene):
        for assigned in g.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is not None and obj.type == "CURVES":
                _heal_hair_cache(obj)
                continue
            if obj is None or obj.type != "MESH":
                continue
            # Read-only key: this timer fires every 0.1s, and the
            # side-effecting variant runs an O(N) duplicate scan per
            # object (O(N^2) across the scene). An object that owns a
            # cache already has a UUID, so an empty key means "no
            # cache" and there is nothing to heal.
            key = object_pc2_key_readonly(obj)
            if not key:
                continue
            pc2 = get_pc2_path(key)
            if not os.path.exists(pc2):
                continue
            # Decide whether the modifier needs (re)binding BEFORE
            # touching the PC2 file. In steady state every modifier is
            # already healthy, so this skips the per-object PC2 header
            # read (1.6k file reads/tick on a large scene) that only
            # exists to validate vertex count before a rebind.
            mod = obj.modifiers.get("ContactSolverCache")
            needs_setup = (
                mod is None
                or mod.cache_format != "PC2"
                or not mod.filepath
                # Starting Frame changed since this cache was bound. The
                # PC2 contents are offset-independent (index i is always
                # solver frame i), so the modifier's frame_start is the
                # only thing that has to move, and rebinding is what makes
                # an already-fetched animation follow the setting instead
                # of waiting for a re-fetch. Cheap float compare; the
                # header read below still only runs on a real rebind, and
                # setup stamps frame_start so this settles in one tick.
                or mod.frame_start != heal_frame_start
                # It names another file than the one this object's cache is
                # in: a file saved under another name or recovered from an
                # auto save, whose relative path now leads elsewhere.
                or not _binds_file(mod, pc2)
                # A cache bound before the visibility keying existed, or
                # whose keys the user deleted. Gated on a late start inside
                # the helper, so the common frame-1 scene never pays the
                # fcurve walk.
                or needs_cache_visibility_keys(obj, heal_frame_start)
                # The cache sits at whatever index it was BOUND at, and
                # a bind only happens when no PC2 exists yet, so a stack
                # that gains a deformer after a solve keeps the cache
                # above it and re-deforms the solver output on top of
                # itself. Nothing else re-places it: a re-run appends to
                # the PC2 already on disk instead of rebinding. Gated
                # on the stack holding more than the cache itself: a
                # lone cache has only one possible index, so the common
                # case pays no deformer scan.
                or (
                    len(obj.modifiers) > 1
                    and cache_placement_is_stale(
                        obj, _needs_after_deformers(g.object_type, obj)
                    )
                )
            )
            if not needs_setup:
                continue
            if cache_keys_would_be_skipped(obj, heal_frame_start):
                # Bound, it would hide the object's own lead-in, and be bound
                # again on every tick.
                log_key = (pc2, "linked action")
                if log_key not in _heal_logged:
                    _heal_logged.add(log_key)
                    console.write(
                        "[heal_mesh_caches] "
                        + linked_object_action_refusal([obj]))
                continue
            try:
                if read_pc2_n_verts(pc2) != len(obj.data.vertices):
                    continue
            except Exception as e:
                # Log once per (pc2, error-kind) so a broken file doesn't
                # spam the console on every heal tick.
                log_key = (pc2, type(e).__name__)
                if log_key not in _heal_logged:
                    _heal_logged.add(log_key)
                    console.write(
                        f"[heal_mesh_caches] skipping {obj.name}: could "
                        f"not read {pc2}: {e}"
                    )
                continue
            try:
                setup_mesh_cache_modifier(
                    obj, pc2, frame_start=heal_frame_start,
                    place_after_deformers=_needs_after_deformers(
                        g.object_type, obj
                    ),
                )
            except Exception as e:
                # The next tick retries; the cause is reported once per
                # (pc2, error-kind) like an unreadable file above.
                log_key = (pc2, "bind", type(e).__name__)
                if log_key not in _heal_logged:
                    _heal_logged.add(log_key)
                    console.write(
                        f"[heal_mesh_caches] could not bind {obj.name} to "
                        f"{pc2}: {e}"
                    )


# How long one frame-pump tick may spend applying frames before it hands
# the main thread back. Applying a frame writes one cache file per object
# (two with statistics), and a scene of a hundred objects on a slow disk
# takes over a second per frame; the pump ticks every 0.1 s, so this
# leaves the interface about half of every tick.
PUMP_BUDGET_S = 0.05

# The apply a budgeted call left unfinished: its generator, and the
# animation epoch it belongs to (a Clear or a new fetch ends that epoch,
# and what is left of the apply with it).
_suspended = None

# The queued frame the apply has taken and not yet recorded, or None.
_frame_in_hand = None

# Yielded by the apply while it waits on worker threads: there is nothing
# for the main thread to do until they are done.
_WAITING = object()


# The scene the queued frames belong to, as (animation epoch, session uid,
# name). Applying writes the active scene's objects and records, so while
# another scene is active the frames wait.
_apply_scene = None


def bind_apply_scene(scene) -> None:
    global _apply_scene
    _apply_scene = (communicator.animation_epoch, scene.session_uid, scene.name)


# The scene whose upload or run the server's violation and exemption records
# describe, as (project name, scene session uid). The records are positions in
# that scene, so another scene shown in the window draws none of them.
_report_scene = None


def bind_report_scene(scene) -> None:
    global _report_scene
    _report_scene = (communicator.project_name, scene.session_uid)


def forget_report_scene() -> None:
    """For a file load, which gives every scene another session uid."""
    global _report_scene
    _report_scene = None


def reports_describe(scene) -> bool:
    """Whether the records are of *scene*. Records of a project no request of
    this session bound (a run or an upload from outside) take the scene they
    are first shown in, as frames do."""
    if _report_scene is None or _report_scene[0] != communicator.project_name:
        bind_report_scene(scene)
    return _report_scene[1] == scene.session_uid


# Whether the last apply left the queued frames waiting for their scene (it is
# not the active one). The fetch watchdog reads it: a pump that waits is not a
# pump that hangs, and the frames are not to be dropped for it.
waiting_for_scene = False


def _other_scene_is_active() -> bool:
    """Whether the frames queued are of a scene that is not the active one.
    Frames no request bound (a run started outside) take the scene they are
    first applied in."""
    global _apply_scene
    scene = bpy.context.scene
    epoch = communicator.animation_epoch
    if _apply_scene is not None and _apply_scene[0] != epoch \
            and communicator.carried_epoch(_apply_scene[0]) == epoch:
        # The request's own fetch job moved the epoch on when it dropped the
        # artifacts of an earlier upload: still the request's frames, bound
        # to its scene. Rebound here, the first fetch after a Transfer put
        # its frames into whichever scene was active at its first apply.
        _apply_scene = (epoch, _apply_scene[1], _apply_scene[2])
    if _apply_scene is None or _apply_scene[0] != epoch:
        bind_apply_scene(scene)
        return False
    if _apply_scene[1] == scene.session_uid:
        return False
    if not any(s.session_uid == _apply_scene[1] for s in bpy.data.scenes):
        # Its scene was deleted: the frames would wait for it for good, with
        # the fetch never ending and Clear Local Animation refused. They are
        # dropped, and the fetch that was applying them reports it did not
        # complete.
        dropped = communicator.drop_pending_animation()
        console.write(
            f"[apply] scene {_apply_scene[2]!r} was deleted: dropped "
            f"{dropped} queued frame(s)"
        )
        # The fetch is told so: with the queue emptied nothing else ends an
        # APPLYING fetch, and it waited for the watchdog (30 s) to fail it.
        # A fetch that is not on (a live frame) ignores the report.
        from .events import FetchFailed
        engine.dispatch(FetchFailed(
            reason=f"scene {_apply_scene[2]!r} was deleted",
            fetch_id=engine.state.fetch_id))
        return False
    return True


def apply_animation(budget_s=None):
    """Apply queued animation frames; see :func:`_apply_animation_steps`.

    With no budget the call returns when the queue is drained, as every
    caller but the frame pump wants. With ``budget_s`` it stops once that
    much time has gone and keeps its place; the next call, budgeted or
    not, goes on from there. The frame pump passes ``PUMP_BUDGET_S`` so
    that applying frames never holds the interface for longer than that
    plus one cache file.
    """
    import time
    global _suspended, _frame_in_hand, _apply_resumes, waiting_for_scene
    waiting_for_scene = _other_scene_is_active()
    if waiting_for_scene:
        return
    epoch = communicator.animation_epoch
    steps = None
    if _suspended is not None:
        steps, begun = _suspended
        _suspended = None
        _apply_resumes += 1
        if begun != epoch:
            # The animation it was writing was cleared or replaced.
            steps.close()
            steps = None
    if steps is None:
        _frame_in_hand = None
        steps = _apply_animation_steps()
    start = time.perf_counter()
    deadline = None if budget_s is None else start + budget_s
    try:
        for step in steps:
            if step is _WAITING:
                if deadline is None:
                    cache_files.wait_read()
                    continue
                # A few small files are read in a millisecond: left for the
                # next tick, every frame of a Fetch All took two. Only within
                # the first half of the budget, since the scene is moved to
                # the frame next.
                if cache_files.wait_read(
                        max(0.0, start + budget_s / 2 - time.perf_counter())):
                    continue
                _suspended = (steps, epoch)
                return
            if deadline is not None and time.perf_counter() >= deadline:
                _suspended = (steps, epoch)
                return
    finally:
        communicator.set_applying(_suspended is not None)
        if budget_s is None:
            # Asked to finish in one call: nothing more is coming on this
            # call's account, so the cache files are let go. The frame
            # pump keeps them from tick to tick and lets go when it stops.
            cache_files.release_all()


def abandon_apply():
    """Close an apply left half way, for the add-on's unregister.

    Nothing will resume it. Left to the garbage collector, the playhead restore
    it ends with would run at whatever moment that collects it.
    """
    global _suspended, _frame_in_hand
    finished_hold.release()
    if _suspended is None:
        return
    steps, _ = _suspended
    _suspended = None
    _frame_in_hand = None
    communicator.set_applying(False)
    steps.close()


def restart_apply_after_undo():
    """Put a half-written frame back at the head of the queue.

    A suspended apply holds the objects and the scene state it read before it
    yielded, and an undo or redo frees them: gone on with, it fails the fetch
    and loses the frame it had taken. The next tick writes that frame whole,
    from what the file holds then.
    """
    global _suspended, _frame_in_hand
    if _suspended is None or _frame_in_hand is None:
        return
    steps, begun = _suspended
    _suspended = None
    frame, _frame_in_hand = _frame_in_hand, None
    try:
        steps.close()
    finally:
        # A cleared or replaced animation has no use for it.
        if begun == communicator.animation_epoch:
            communicator.return_animation_frame(frame)


# The refusal or failure of a run's live frames waiting for the pump to report
# it, and the (run, message) last handed over, so a run is told once, not once a
# frame.
_live_refusal = ""
_live_refused: tuple = ()


def take_live_refusal() -> str:
    """Why a run's frames were not applied, where not reported yet, or ""."""
    global _live_refusal
    refusal, _live_refusal = _live_refusal, ""
    return refusal


def _refuse_apply(refusal: str) -> None:
    """Say why frames are not applied: a Fetch All ends in *refusal*, and for a
    run's live frames the frame pump reports it.

    A Fetch All is told apart from live frames by the activity: another one (an
    Update Status, a shell command) may be under way as live frames arrive, and
    it takes no ``FetchFailed``.
    """
    global _live_refusal, _live_refused
    finished_hold.release()
    from .events import FetchFailed
    from .state import Activity

    console.write(refusal)
    if engine.state.activity in (Activity.FETCHING, Activity.APPLYING):
        engine.dispatch(FetchFailed(
            reason=refusal, fetch_id=engine.state.fetch_id))
    else:
        communicator.set_error(refusal)
        run = (engine.state.known_run_id, refusal)
        if run != _live_refused:
            _live_refused = run
            _live_refusal = refusal


def holds_foreign_upload(state) -> bool:
    """Whether the server holds a build or results that this file has no record
    of sending: a new file, or another scene, connected under the same project
    name. A file saved before its Transfer and reopened reads the same, so this
    alone refuses nothing that could bring its frames back. The server's upload
    is known by the data hash it reports, which Run's own drift check reads."""
    return (state.mesh_hash_json in ("", "{}")
            and bool(engine.state.server_data_hash)
            and communicator.info.status in (
                RemoteStatus.READY,
                RemoteStatus.RESUMABLE,
                RemoteStatus.SIMULATION_FAILED,
            ))


def upload_mismatch(state) -> bool:
    """Whether the server holds, under the connected project's name, another
    upload than the one *state*'s file recorded: a copy of the file sent its
    own since, or this file was not saved after its latest Transfer. The two
    read alike here, so what acts on the server's frames asks the scene's own
    encoding before it takes this for another file's (``ui.solver``).

    False for a file with no record (saved by an earlier release, or never
    transferred): :func:`holds_foreign_upload` judges that one."""
    record = state.sent_upload()
    if not record or record.get("project") != communicator.project_name:
        return False
    server_data = engine.state.server_data_hash
    server_param = engine.state.server_param_hash
    return (bool(server_data) and record.get("data") != server_data) or (
        bool(server_param) and record.get("param") != server_param)


def foreign_upload_and_no_objects(scene) -> bool:
    """:func:`holds_foreign_upload`, in a scene with no object in any group:
    nothing of what the server holds can be this scene's."""
    return (holds_foreign_upload(get_addon_data(scene).state)
            and no_object_in_a_group(scene))


def no_object_in_a_group(scene) -> bool:
    """Whether no group of *scene* holds an object, so no fetched frame has
    anywhere to go."""
    return not any(len(group.assigned_objects)
                   for group in iterate_active_object_groups(scene))


def _any_frame_target(scene, map_by_uuid) -> bool:
    """Whether any object of *scene*'s groups is one the frames are for."""
    from .uuid_registry import get_object_by_uuid, object_index

    with object_index():
        return any(
            assigned.uuid in map_by_uuid
            and get_object_by_uuid(assigned.uuid) is not None
            for group in iterate_active_object_groups(scene)
            for assigned in group.assigned_objects
        )


def _apply_animation_steps():
    """Drain queued animation frames, writing vertex/CV data to PC2.

    A generator: it yields after each cache file it writes, and
    :func:`apply_animation` decides whether to go on.

    One call handles both live simulation (``total==0``) and batch fetch
    (``total>0``):

    - During batch fetch: apply at most ``_BATCH_FRAMES_PER_TICK`` frames
      then yield, so the FramePump modal can return PASS_THROUGH and the
      progress bar repaint between ticks. Without this cap the worker
      thread refills the queue as fast as the consumer drains it and
      the main thread stays inside this function for the entire fetch,
      blocking redraws. Dispatches
      ``ProgressUpdated(0.5 + 0.5*applied/total)`` so the bar fills
      0.5 → 1.0 across ticks, and ``AllFramesApplied`` on full drain.
    - During live sim: drain everything in one call to avoid viewport
      flicker; no progress events dispatched (frames flow as they arrive).

    Must be driven from PPF_OT_FramePump.modal (a modal-operator timer
    context) — Blender 5.x denies the State / modifier / scene.frame_*
    ID writes this performs when called from bpy.app.timers callbacks.
    """
    context = bpy.context
    com = communicator
    state = get_addon_data(context.scene).state
    # Resolved once for the whole batch so every frame in it lands on a
    # consistent offset. PC2 index is ``blender_frame - start_frame`` and
    # ``blender_frame`` is ``n + start_frame``, so the offset cancels in the
    # file itself: a mid-fetch change to the field moves only where the
    # MESH_CACHE modifier displays the cache, never what is stored in it.
    from .encoder import resolve_start_frame
    start_frame = resolve_start_frame(state)
    # Snapshotted so a mid-fetch error can return the user to their
    # original frame instead of stranding the playhead wherever the
    # exception landed. Success leaves frame_current at the latest
    # written frame (existing intentional behavior for live preview).
    original_frame = frame_mark(context.scene)
    # The scene that mark belongs to: an abandoned apply is closed later, when
    # another scene, or another file, may be the active one.
    original_scene = context.scene.session_uid

    def restore_playhead():
        import bpy  # pyright: ignore
        scene = next((s for s in bpy.data.scenes if s.session_uid == original_scene), None)
        if scene is not None:
            restore_mark(scene, original_frame)

    try:
        target_objects = None
        # Per-fetch-session cache of {uuid: (per_spline_cache_list, params)}.
        # build_fit_cache runs once per curve and is reused across every
        # frame in the loop below.
        curve_fit_cache = {}
        # None until a frame is applied: 0 is a frame a scene may start at or
        # pass (a negative scene start), so it cannot say "none yet".
        max_blender_frame = None
        last_applied = 0
        last_total = 0
        applied_this_tick = 0
        any_per_frame = False

        while True:
            (frame, map_by_uuid, surface_map_by_uuid, display_pin_map,
             statistics_manifest, applied, total) = com.take_one_animation_frame()
            last_applied, last_total = applied, total
            if frame is None:
                break

            n, vert, statistics_blobs, display_pin_frame = frame
            if n < 0:
                continue
            if target_objects is None:
                # Asked before anything of the frame is written, whether a
                # Fetch All or a running solve brought it.
                refusal = lead_in_keys_refusal(
                    context.scene, start_frame, uuids=map_by_uuid)
                # A running solve's frames; a Fetch All asked before it was
                # taken up. Run and Resume record the upload they start, so a
                # live run of another one is another file's.
                if (not refusal and not total and upload_mismatch(
                        get_addon_data(context.scene).state)):
                    refusal = iface_(
                        "The server is running another upload of this "
                        "project than this file sent, so its frames were not "
                        "applied."
                    )
                if (not refusal and map_by_uuid
                        and not _any_frame_target(context.scene, map_by_uuid)):
                    # A file or scene other than the one that was uploaded:
                    # applied, it wrote nothing, cut the timeline to the
                    # frames it did not show, and reported success.
                    refusal = iface_(
                        "This scene has none of the simulated objects, so no "
                        "frame was applied. Click \"Transfer\" to simulate it."
                    )
                if refusal:
                    _refuse_apply(refusal)
                    return
                if total > 0:
                    finished_hold.hold(context.scene)
            global _frame_in_hand
            _frame_in_hand = frame
            finished_hold.brought()

            if statistics_manifest:
                from .statistics_cache import install_manifest, write_frame_blob_steps

                manifest = install_manifest(statistics_manifest)
                if not statistics_blobs:
                    raise ValueError(
                        f"client: statistics are missing for solver frame {n}"
                    )
                # The vertex frame index bounds the statistics: each blob
                # belongs to a frame already fetched, and the last one is the
                # frame this iteration carries.
                statistics_frames = []
                for blob in statistics_blobs:
                    statistics_frames.append((yield from write_frame_blob_steps(
                        blob, manifest, max_solver_frame=n)))
                statistics_frame = statistics_frames[-1]
                if statistics_frame != n:
                    raise ValueError(
                        "client: statistics frame mismatch "
                        f"(vertices={n}, statistics={statistics_frame})"
                    )

            fluid = com.take_fluid_frame(n)
            if fluid is not None:
                from . import fluid_cache

                fluid_cache.commit(fluid)
                yield

            if target_objects is None:
                if getattr(context, "screen", None) and context.screen.is_animation_playing:
                    bpy.ops.screen.animation_cancel(restore_frame=False)
                # The start-pose marks are of the scene before these frames.
                start_marks.clear()
                target_objects = []
                # Every assigned object is found by UUID from one walk of the
                # file: Blender's lookup by name walks the object list, so one
                # lookup per object grew with the square of the count.
                from .uuid_registry import get_object_by_uuid, object_index
                with object_index():
                    found = {
                        assigned.uuid: get_object_by_uuid(assigned.uuid)
                        for group in iterate_active_object_groups(context.scene)
                        for assigned in group.assigned_objects
                        if assigned.uuid and assigned.uuid in map_by_uuid
                    }
                for group in iterate_active_object_groups(context.scene):
                    for assigned in group.assigned_objects:
                        if not assigned.uuid:
                            raise ValueError(
                                f"client: assigned object has empty UUID"
                                f" (name={getattr(assigned, 'name', '?')})"
                            )
                        if assigned.uuid in map_by_uuid:
                            obj = found[assigned.uuid]
                            if obj is None or obj.type not in (
                                "MESH", "CURVE", "CURVES",
                            ):
                                continue
                            # ROD sims fold faces freely, so the Wireframe
                            # modifier's even-offset compensation produces
                            # huge frame-to-frame extrusion jumps. Force it
                            # off on every fetch so existing scenes (and any
                            # user-added Wireframe modifier) stay stable.
                            if (
                                group.object_type == "ROD"
                                and obj.type == "MESH"
                            ):
                                for m in obj.modifiers:
                                    if m.type == "WIREFRAME" and m.use_even_offset:
                                        m.use_even_offset = False
                            # Any mesh whose matrix_world varies across
                            # frames needs the per-frame inverse, whatever
                            # its object type. MESH_CACHE re-applies the
                            # object's animated transform at display time,
                            # so localizing frame N with any other frame's
                            # matrix displaces the displayed mesh by the
                            # object's travel between the two frames. A
                            # fully pinned SOLID collider parented to an
                            # animated armature shipped this bug: the cloth
                            # appeared to penetrate it by exactly one frame
                            # of root motion during live fetch.
                            needs_per_frame = (
                                obj.type in ("MESH", "CURVES")
                                and _needs_per_frame_matrix(obj)
                            )
                            target_objects.append(_ApplyTarget(
                                uuid=assigned.uuid,
                                obj=obj,
                                map=map_by_uuid[assigned.uuid],
                                object_type=group.object_type,
                                needs_per_frame=needs_per_frame,
                                constant_inv=None,  # read below
                                carry=None,
                            ))
                any_per_frame = any(t.needs_per_frame for t in target_objects)
                # Each object's carry since the upload, read at the starting
                # frame the upload recorded it at. Only an object whose matrix
                # varies by frame needs the scene moved there; the per-frame
                # read below moves it on to frame N before anything is written.
                sent = state.get_transfer_world()
                with _with_grouped_evaluated():
                    if sent and any(t.needs_per_frame and t.uuid in sent
                                    for t in target_objects):
                        context.scene.frame_set(start_frame)
                    target_objects = [
                        t._replace(
                            constant_inv=None if t.needs_per_frame
                            else numpy.array(inv_world_matrix(t.obj),
                                             dtype=numpy.float64),
                            carry=_transfer_carry(t.obj, sent.get(t.uuid))
                            if sent else None,
                        )
                        for t in target_objects
                    ]

            # For targets whose matrix_world varies per frame, we must
            # evaluate Blender's depsgraph at frame N to read the true
            # playback matrix_world before computing PC2_local. This is
            # the cost of letting PC2 + MESH_CACHE display the solver's
            # world-space output against the user's preserved
            # fcurves/parents/constraints without drift.
            world_inv_by_uuid = {}
            if any_per_frame:
                with _with_grouped_evaluated():
                    context.scene.frame_set(n + start_frame)
                    for t in target_objects:
                        if t.needs_per_frame:
                            world_inv_by_uuid[t.uuid] = numpy.array(
                                inv_world_matrix(t.obj), dtype=numpy.float64,
                            )

            bf = yield from _apply_single_frame_steps(
                context, n, vert, map_by_uuid, surface_map_by_uuid,
                target_objects, world_inv_by_uuid, start_frame,
                curve_fit_cache=curve_fit_cache,
                display_pins_by_uuid=_display_pins_by_uuid(
                    display_pin_map, display_pin_frame, n,
                ),
            )
            max_blender_frame = latest_blender_frame(max_blender_frame, bf)
            state.add_fetched_frame(n)
            _stamp_record_run(
                state.fetched_frame, engine.state.known_run_id,
                engine.state.known_upload_id)
            _frame_in_hand = None
            applied_this_tick += 1
            # Yield the main thread between batches during a Fetch All
            # so the progress bar can repaint. Live sim (total==0) keeps
            # draining to avoid viewport flicker.
            if total > 0 and applied_this_tick >= _BATCH_FRAMES_PER_TICK:
                break

        if max_blender_frame is not None:
            # Moving the scene to the new frame has every Mesh Cache
            # modifier read its file. They are read once beforehand on
            # worker threads (cache_files says why), and the interface is
            # free until that is done.
            cache_files.read_ahead()
            while cache_files.reading():
                yield _WAITING
            # Start and End are the user's. Start is not written, and End is
            # only raised to hold the fetched frames.
            context.scene.frame_end = max(
                context.scene.frame_end, max_blender_frame
            )
            if last_total > 0 and last_applied >= last_total:
                finished_hold.release()      # to show this last frame
            context.scene.frame_set(max_blender_frame)
            # Rods play back via a frame_change_post handler, not MESH_CACHE.
            # A per-frame frame_set earlier in this tick (STATIC per-frame
            # matrices) can run that handler before this tick's curve cache
            # was loaded, leaving the rod a frame behind the meshes during
            # live fetch. Force a fresh curve apply at the final frame so
            # rods stay in lockstep.
            from .pc2 import refresh_curves_at_current_frame
            refresh_curves_at_current_frame()

        if last_total > 0:
            if last_applied >= last_total:
                # Only while the fetch is applying: the counters stay at N/N
                # after it ends, and an event queued on every 0.1 s tick for
                # the reducer to ignore kept the engine from ever going idle,
                # so the frame pump stayed resident and autosave was deferred.
                # The next tick says it again if the state moves to APPLYING
                # after this one looked.
                from .state import Activity
                if engine.state.activity == Activity.APPLYING:
                    from .events import AllFramesApplied
                    engine.dispatch(AllFramesApplied())
            else:
                # Each phase (FETCHING, APPLYING) owns its own 0→1 bar.
                # The apply side must only drive progress while activity
                # is APPLYING — dispatching during FETCHING would fight
                # the download-side value and flicker the bar.
                from .state import Activity
                if engine.state.activity == Activity.APPLYING:
                    from .events import ProgressUpdated
                    engine.dispatch(ProgressUpdated(
                        progress=last_applied / last_total
                    ))
    except GeneratorExit:
        # Abandoned between ticks (the animation was cleared or replaced, or
        # an undo restarted the apply): the playhead goes back to where the
        # fetch found it, not wherever its last per-frame frame_set left it.
        # A restore that fails raises out of close(), to be seen.
        restore_playhead()
        raise
    except Exception as e:
        # Restore the playhead so the user isn't stranded on whatever
        # frame the per-frame scene.frame_set last set before the error.
        restore_failure = ""
        try:
            restore_playhead()
        except Exception as restore_error:
            restore_failure = (
                f"; the playhead could not be restored to frame "
                f"{original_frame[0]}: {restore_error}"
            )
        # A live frame's failure too: left to a FetchFailed, which only a
        # Fetch All takes, it reached the console alone.
        _refuse_apply(f"apply: {e}{restore_failure}")
