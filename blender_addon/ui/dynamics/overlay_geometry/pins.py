# File: pins.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import json

import bpy  # pyright: ignore
import gpu  # pyright: ignore
import numpy as np

from gpu_extras.batch import batch_for_shader  # pyright: ignore
from mathutils import Vector  # pyright: ignore

from ...state import decode_vertex_group_identifier, iterate_active_object_groups
from ....core import stitch_cache
from ....core.utils import FINISHED_PIECE_MARK
from ....core.uuid_registry import get_object_by_uuid, get_object_uuid
from ....mesh_ops import tack_ops
from ....mesh_ops.seam_ops import _shell_pieces
from ....models.groups import get_addon_data

from ..utils import assigned_resolver
from .member_reader import MemberReader
from .primitives import (
    _lines_to_tris,
    _local_positions,
    _world_positions,
)

# On-screen point sizes baked into the snap_points data tuples at build time.
_SNAP_SRC_POINT_SIZE = 7.0
_SNAP_DST_POINT_SIZE = 5.0
# Pin dot colors: a pin that the simulation or an operation moves, and one it
# holds.
_MOVING_PIN = (0.5, 0.5, 1.0, 0.8)
_HELD_PIN = (1.0, 1.0, 1.0, 0.8)
# The arc that shows which way a welded seam folds.
_FOLD_COLOR = (0.35, 1.0, 0.75, 1.0)
# The grainline arrow of a piece whose warp and weft differ.
_GRAIN_COLOR = (1.0, 1.0, 1.0, 1.0)
_HOLD_COLOR = (0.72, 0.5, 1.0, 1.0)
# Its width, of the size of all that is held.
_HOLD_WIDTH = 0.02


class PointSet:
    """The dots of one point overlay, held as arrays.

    Each ``add`` keeps one run of dots sharing a size and a color, so a
    redraw groups and culls them without a Python step per dot. Iterating
    yields ``(world position, size, color)`` in the order added.
    """

    def __init__(self):
        self._chunks: list = []
        self._groups = None

    def add(self, positions, size, color):
        positions = np.asarray(positions, dtype=np.float32).reshape(-1, 3)
        if len(positions):
            self._chunks.append((float(size), tuple(color), positions))
            self._groups = None

    def groups(self) -> dict:
        """``{(size, color): (N, 3) array}`` in the order first added."""
        if self._groups is None:
            parts: dict = {}
            for size, color, positions in self._chunks:
                parts.setdefault((size, color), []).append(positions)
            self._groups = {
                key: arrays[0] if len(arrays) == 1 else np.concatenate(arrays)
                for key, arrays in parts.items()
            }
        return self._groups

    def __len__(self):
        return sum(len(chunk[2]) for chunk in self._chunks)

    def __iter__(self):
        for size, color, positions in self._chunks:
            for position in positions.tolist():
                yield (Vector(position), size, color)


def _build_rod_batches(scene, depsgraph):
    """Build GPU batches for all rod overlays. Returns list of (batch, color)."""
    batches = []
    thickness = 0.003

    # Edge ends grouped by color. They are thickened in one call per color: a
    # call per object cost more than reading the object.
    color_ends = {}
    resolve = assigned_resolver()

    for group in iterate_active_object_groups(scene):
        if group.object_type == "ROD" and group.show_overlay_color:
            color = tuple(group.color)

            for obj_ref in group.assigned_objects:
                if not obj_ref.included:
                    continue
                obj = resolve(obj_ref)
                if obj and obj.type == "MESH":
                    eval_obj = obj.evaluated_get(depsgraph)
                    mesh = eval_obj.data
                    # A rod shown through its Wireframe modifier evaluates to
                    # faces only, so there is nothing to thicken.
                    if not len(mesh.edges):
                        continue
                    ends = np.empty(len(mesh.edges) * 2, dtype=np.int32)
                    mesh.edges.foreach_get("vertices", ends)
                    world = _world_positions(
                        eval_obj.matrix_world, _local_positions(mesh))
                    starts, stops = color_ends.setdefault(color, ([], []))
                    starts.append(world[ends[0::2]])
                    stops.append(world[ends[1::2]])

    for color, (starts, stops) in color_ends.items():
        # Every edge is drawn, a zero-length one included.
        tris, _ = _lines_to_tris(
            np.concatenate(starts), np.concatenate(stops), thickness)
        tris = tris.reshape(-1, 3)
        if len(tris):
            batch = batch_for_shader(
                gpu.shader.from_builtin("UNIFORM_COLOR"), "TRIS", {"pos": tris}
            )
            batches.append((batch, color))

    return batches


def _pc2_frame_positions(obj, scene):
    """Read the current frame's vertex positions from the addon's PC2 cache.

    Returns an ``(N, 3)`` array (one row per base-mesh vertex) when the PC2
    file is present, holds this mesh's vertex count and the current frame
    falls inside it; otherwise (a mesh edited since the solve plays as itself)
    None so the caller falls back to ``obj.data`` rest positions. PC2 is
    the source of truth for simulation playback (the MESH_CACHE modifier
    drives it), and reading it directly avoids modifier output that
    would interpolate vertex-group weights.
    """
    import os

    from ....core.pc2 import (
        get_pc2_path,
        object_pc2_key_readonly,
        read_pc2_frame,
        read_pc2_frame_count,
        read_pc2_n_verts,
    )

    # Read-only: this runs while the viewport draws, where nothing is
    # written (no UUID assigned, no legacy cache renamed).
    key = object_pc2_key_readonly(obj)
    if not key:
        return None
    pc2 = get_pc2_path(key)
    if not os.path.exists(pc2):
        return None
    from ....core.encoder import resolve_start_frame_or_default

    n_verts = len(obj.data.vertices)
    n_frames = read_pc2_frame_count(pc2)
    # Same mapping the MESH_CACHE modifier applies to this cache: PC2 index 0
    # displays at the solve's starting frame. Reading index ``frame_current - 1``
    # here instead would draw the pin markers at an unrelated moment of the sim
    # whenever the solve does not start at frame 1.
    frame_idx = scene.frame_current - resolve_start_frame_or_default(scene)
    if n_frames <= 0 or not (0 <= frame_idx < n_frames):
        return None
    if read_pc2_n_verts(pc2) != n_verts:
        return None
    return read_pc2_frame(pc2, frame_idx, n_verts)


def _evaluated_pin_positions(obj, depsgraph, vert_indices, shared=None):
    """Return ``(sampled, world)`` for the index array *vert_indices* sampled
    from the depsgraph-evaluated mesh of *obj*: which of the indices the
    evaluated mesh has, and the world positions of those.

    Used when the object's modifier stack deforms the cloth (Armature,
    Lattice, Mesh Deform, Hook, shape keys, ...) and no simulation PC2
    cache is present yet: without this path the pin overlay would
    render at the rest-pose positions and visibly lag the bone
    deformation in the viewport.

    *shared*, one dict for all the pins of an object in one build, holds the
    evaluated positions after the first pin read them: the object evaluates to
    the same mesh for each of its pins, and reading it is the cost of the
    call, not the few vertices a pin takes.

    Returns ``None`` if the evaluated mesh isn't available; callers
    fall through to ``obj.data.vertices[i].co``.
    """
    if depsgraph is None:
        return None
    if shared is not None and "evaluated" in shared:
        matrix, local = shared["evaluated"]
        sampled = vert_indices < len(local)
        return sampled, _world_positions(matrix, local[vert_indices[sampled]])
    try:
        eval_obj = obj.evaluated_get(depsgraph)
    except Exception:
        return None
    try:
        eval_mesh = eval_obj.to_mesh()
    except Exception:
        return None
    try:
        local = _local_positions(eval_mesh)
        if shared is not None:
            shared["evaluated"] = (eval_obj.matrix_world.copy(), local)
        sampled = vert_indices < len(local)
        return sampled, _world_positions(
            eval_obj.matrix_world, local[vert_indices[sampled]])
    finally:
        try:
            eval_obj.to_mesh_clear()
        except Exception:
            pass


def _edit_mode_pin_positions(obj, vg_index):
    """Return ``(indices, world positions)`` of the verts in vg
    ``vg_index`` on a mesh object that is currently in Edit Mode, as arrays
    in vertex order. Reads positions from
    the live BMesh so vertex drags update the pin overlay in real time
    instead of staying at the object-mode snapshot. Returns ``None`` if
    the object isn't in edit mode or its bmesh has no deform layer.
    """
    if obj.mode != "EDIT":
        return None
    import bmesh
    try:
        bm = bmesh.from_edit_mesh(obj.data)
    except Exception:
        return None
    dl = bm.verts.layers.deform.active
    if dl is None:
        return np.empty(0, dtype=np.intp), np.empty((0, 3), dtype=np.float32)
    indices: list = []
    coords: list = []
    # Membership alone, whatever the weight, as the encoder pins and the
    # object-mode overlay draws: a member with weight 0 is still pinned.
    for bv in bm.verts:
        if vg_index in bv[dl]:
            indices.append(bv.index)
            coords.extend(bv.co)
    # Transformed as one array: a matrix product per vertex costs more than
    # reading the vertex.
    return np.array(indices, dtype=np.intp), _world_positions(
        obj.matrix_world, np.array(coords, dtype=np.float32).reshape(-1, 3))


def _vertex_group_members(mesh, start=0, stop=None, members=None):
    """``{group index: [vertex index, ...]}`` over the vertices *start* to
    *stop* of *mesh* (all of them by default), added to *members*, each list
    ascending and holding a vertex once, as testing every vertex for
    membership of one group at a time would list them."""
    if members is None:
        members = {}
    vertices = mesh.vertices
    if stop is not None:
        vertices = vertices[start:stop]
    for vert in vertices:
        vi = vert.index
        for g in vert.groups:
            listed = members.get(g.group)
            if listed is None:
                members[g.group] = [vi]
            elif listed[-1] != vi:
                listed.append(vi)
    return members


# Vertex group members kept across redraws: reading them is a Python step per
# vertex, and a played-back frame rebuilds the dots without changing any. A
# draw reads a large mesh over several timer ticks (``member_reader``).
_members = MemberReader()
# session_uid of an object or mesh -> how many geometry updates Blender has
# reported for it. Every edit of a vertex group's members is one.
_geometry_epochs: dict = {}


def note_geometry_update(data_block) -> None:
    """Blender reported a geometry update of this object or mesh."""
    uid = data_block.session_uid
    _geometry_epochs[uid] = _geometry_epochs.get(uid, 0) + 1


def geometry_edits(obj) -> tuple:
    """Grows when Blender reports an edit of the mesh object *obj*; starts
    anew after an undo, a redo or a file load."""
    return (_geometry_epochs.get(obj.session_uid, 0),
            _geometry_epochs.get(obj.data.session_uid, 0))


def forget_memberships() -> None:
    """Drop the kept members: an undo, a redo or a file load replaced the
    data they were read from."""
    _members.clear()
    _geometry_epochs.clear()


def members_epoch() -> int:
    """Grows when a sliced read has something for the next draw."""
    return _members.epoch


def begin_members_draw(reread=True) -> None:
    """A draw starts: it may read one slice itself. *reread* False for the
    draw a finished read asked for."""
    _members.begin_draw(reread)


def _data_key(obj) -> tuple:
    """What a read of *obj*'s members depends on, besides the add-on's overlay
    version."""
    mesh = obj.data
    return (
        *geometry_edits(obj),
        len(mesh.vertices),
        len(obj.vertex_groups),
    )


def _slice_reader(mesh):
    def read(start, stop, members):
        _vertex_group_members(mesh, start, stop, members)

    return read


def _pin_members(obj, overlay_version, defer=False) -> dict:
    """``_vertex_group_members`` of *obj*'s mesh as index arrays, kept until
    the mesh, the object or the add-on's overlay version changes.

    An object the view layer does not show gets no updates from Blender, and a
    linked mesh can be reloaded, so those are read every time.

    With *defer*, for a draw, a large mesh is read over several timer ticks,
    and this answers with the last read meanwhile, or with none.
    """
    mesh = obj.data
    kept = mesh.library is None and obj.visible_get()
    found = _members.request(
        (mesh.session_uid, overlay_version, _data_key(obj)),
        len(mesh.vertices),
        _slice_reader(mesh),
        where=obj.name_full,
        kept=kept,
        sliced=defer,
    )
    if _members.jobs and not bpy.app.timers.is_registered(_read_members_tick):
        bpy.app.timers.register(_read_members_tick, first_interval=0.0)
    return {} if found is None else found


def _read_members_tick():
    """Read the next slice of the meshes a draw left unread, and redraw once
    a draw has something new to show."""
    try:
        epoch = _members.epoch
        objects = None

        def current(mesh_id, name):
            nonlocal objects
            if objects is None:
                objects = {obj.name_full: obj for obj in bpy.data.objects}
            obj = objects.get(name)
            # In Edit Mode the mesh data is a snapshot, and the draw reads the
            # BMesh instead.
            if obj is None or obj.type != "MESH" or obj.mode == "EDIT":
                return None
            if obj.data.session_uid != mesh_id:
                return None
            return _data_key(obj), _slice_reader(obj.data)

        left = _members.tick(current)
        if _members.epoch != epoch:
            from ....core.utils import redraw_all_windows

            redraw_all_windows("VIEW_3D")
    except Exception as e:
        from ....core.timer_failures import report_timer_failure

        report_timer_failure("pin overlay read", e)
        _members.clear()
        return None
    from ....core.timer_failures import timer_step_ok

    timer_step_ok("pin overlay read")
    return 0.005 if left else None


def stop_members_read() -> None:
    """Unregister the read timer and forget what was read (add-on
    unregister)."""
    if bpy.app.timers.is_registered(_read_members_tick):
        bpy.app.timers.unregister(_read_members_tick)
    _members.clear()


def _build_pin_data(scene, depsgraph, defer=False):
    """Build pin vertex data. Returns a ``PointSet``. *defer*, for a draw,
    leaves the rest of a large mesh's read to timer ticks."""
    from ....core import pin_follow
    from ....mesh_ops import hold_ops

    pin_data = PointSet()
    overlay_version = get_addon_data(scene).state.overlay_version
    resolve = assigned_resolver()

    for group in iterate_active_object_groups(scene):
        if group.object_type != "STATIC":
            # Frames elapsed since the solve began. A pin duration is a COUNT
            # of frames measured from simulated time zero (the encoder emits
            # ``pin_duration / fps`` with no origin), so comparing it against
            # an absolute Blender frame only lines up when the solve starts at
            # frame 1. Rebasing here keeps the overlay's release moment on the
            # solver's.
            from ....core.encoder import resolve_start_frame_or_default
            current_frame = scene.frame_current - resolve_start_frame_or_default(scene)
            # The pins to draw this frame, by the object they are on. Only
            # these objects can contribute a pin dot, so the others are
            # skipped before the per-object setup below (PC2 read,
            # modifier-stack probe) ever runs, and each object goes through
            # its own pins rather than through every pin of the group.
            pins_of: dict = {}
            for pin_ref in group.pin_vertex_groups:
                if not pin_ref.show_overlay or not pin_ref.object_uuid:
                    continue
                if pin_ref.use_pin_duration and current_frame >= pin_ref.pin_duration:
                    continue
                pins_of.setdefault(pin_ref.object_uuid, []).append(pin_ref)
            if not pins_of:
                continue
            for obj_ref in group.assigned_objects:
                if not obj_ref.included:
                    continue
                if obj_ref.uuid not in pins_of:
                    continue
                from ....core.uuid_registry import resolve_pin
                obj = resolve(obj_ref)
                # The finished view stands in front of its pieces.
                if not obj or FINISHED_PIECE_MARK in obj:
                    continue
                _obj_uuid = obj_ref.uuid

                if obj.type == "MESH":
                    # Pin indices are defined on the base cage, so use
                    # obj.data (not eval_obj.data) to find which vertices
                    # belong to the pin's vertex group. The evaluated
                    # mesh has SUBSURF / other modifiers applied, and
                    # Blender interpolates vertex-group weights onto
                    # subdivided verts (edge midpoints, face centers,
                    # one-ring); iterating it would render pin dots over
                    # those interpolated locations instead of the actual
                    # pinned cage verts.
                    #
                    # Current world positions come from the PC2 cache
                    # when present so the overlay follows the simulation;
                    # fall back to the base-mesh rest pose otherwise.
                    base_mesh = obj.data
                    world_matrix = obj.matrix_world
                    animated_positions = _pc2_frame_positions(obj, scene)
                    # A mesh cache animates every vertex of the base mesh, so
                    # vertex ``vi`` moves exactly when ``vi < n_animated``.
                    from ....core.pc2 import has_mesh_cache
                    n_animated = len(base_mesh.vertices) if has_mesh_cache(obj) else 0
                    # When the cloth has a deforming modifier (Armature,
                    # Lattice, Mesh Deform, shape keys, ...) and the
                    # simulation hasn't produced a PC2 cache for it yet,
                    # the rest-pose fallback would render pin dots at
                    # the un-deformed positions while Blender draws the
                    # mesh bent by the bone. Sample the depsgraph-
                    # evaluated mesh for the pinned verts so the overlay
                    # follows the live bone deformation. Bounded by the
                    # pin's vertex count, not by the whole mesh.
                    from ....core.utils import has_deforming_modifier_stack
                    deforms_via_modifiers = (
                        animated_positions is None
                        and has_deforming_modifier_stack(obj)
                    )
                    # Members of every vertex group of the base cage, in
                    # vertex order, read the first time a pin of this object
                    # needs them and shared by the rest.
                    members_by_group = None
                    local = None
                    evaluated: dict = {}
                    # The pins read off the cage, in order, until the dots
                    # are formed: (cage positions, sampled positions, color).
                    # Their world positions are made in one product for the
                    # object, as a row's result does not depend on the rows
                    # beside it, and a pin of a few vertices cost more in
                    # setting up the product than in making it.
                    pending: list = []

                    def flush_pending(world_matrix=world_matrix,
                                      pending=pending, group=group):
                        if not pending:
                            return
                        world_all = _world_positions(
                            world_matrix,
                            np.concatenate([p[0] for p in pending]))
                        at = 0
                        for rows, eval_positions, color in pending:
                            world = world_all[at:at + len(rows)]
                            at += len(rows)
                            if eval_positions is not None:
                                sampled, evaluated = eval_positions
                                world[sampled] = evaluated
                            pin_data.add(world, group.pin_overlay_size, color)
                        pending.clear()

                    for pin_ref in pins_of[_obj_uuid]:
                        resolve_pin(pin_ref)
                        _, pin_vg_name = decode_vertex_group_identifier(
                            pin_ref.name
                        )
                        vg = obj.vertex_groups.get(pin_vg_name)
                        if vg:
                            has_ops = bool(pin_ref.follow_name) or any(
                                op.op_type in ("SPIN", "SCALE", "MOVE_BY", "TORQUE")
                                for op in pin_ref.operations
                            )
                            vg_index = vg.index
                            # While the user is editing this mesh,
                            # the live vertex positions live in
                            # BMesh; ``base_mesh.vertices[i].co``
                            # still holds the pre-edit snapshot
                            # until mode exit, so the overlay would
                            # lag behind a vertex drag. Read live
                            # positions from BMesh here. PC2-driven
                            # animated positions are skipped while
                            # in edit mode because the pin handler
                            # cannot rewrite the BMesh-owned data
                            # anyway and the user expects to see
                            # what they're dragging.
                            edit_positions = _edit_mode_pin_positions(
                                obj, vg_index,
                            )
                            if edit_positions is not None:
                                flush_pending()
                                # A vertex added while editing is past the
                                # mesh data the cache animates.
                                indices, world = edit_positions
                                moving = has_ops | (
                                    (indices >= 0) & (indices < n_animated))
                                # One run of dots per stretch that moves or
                                # holds, in vertex order.
                                edges = [0, *(np.flatnonzero(
                                    np.diff(moving)) + 1), len(moving)]
                                for start, stop in zip(edges, edges[1:]):
                                    if start < stop:
                                        pin_data.add(
                                            world[start:stop],
                                            group.pin_overlay_size,
                                            _MOVING_PIN if moving[start]
                                            else _HELD_PIN,
                                        )
                                continue
                            # First pass: collect pinned indices off
                            # the base cage (vertex-group membership
                            # lives on obj.data, not the eval mesh).
                            if members_by_group is None:
                                members_by_group = _pin_members(
                                    obj, overlay_version, defer)
                            pinned_idx = members_by_group.get(vg_index)
                            if pinned_idx is None:
                                continue
                            if group.object_type == "SHELL" and pin_follow.follows(pin_ref):
                                # Its line is drawn (_build_hold_batches).
                                pinned_idx = np.setdiff1d(pinned_idx, hold_ops.outline(obj, pinned_idx))
                                if not len(pinned_idx):
                                    continue
                            # If the cloth deforms via modifiers and
                            # has no PC2 yet, sample those indices
                            # from the depsgraph; otherwise this is
                            # None and we keep the rest-pose path.
                            eval_positions = (
                                _evaluated_pin_positions(
                                    obj, depsgraph, pinned_idx, evaluated,
                                )
                                if deforms_via_modifiers else None
                            )
                            if animated_positions is not None:
                                rows = animated_positions[pinned_idx]
                                eval_positions = None
                            else:
                                if local is None:
                                    local = _local_positions(base_mesh)
                                rows = local[pinned_idx]
                            pending.append((
                                rows, eval_positions,
                                _MOVING_PIN if has_ops or n_animated
                                else _HELD_PIN,
                            ))
                    flush_pending()

                elif obj.type == "CURVES":
                    # Hair Curves: a pin holds points, and a dot sits where
                    # the viewport shows the point (the frame being played
                    # back, or the groom before any solve).
                    from ....core.hair_curves import (
                        displayed_local_positions,
                        pin_indices as hair_pin_indices,
                    )
                    world_matrix = obj.matrix_world
                    hair_local = displayed_local_positions(obj)
                    for pin_ref in pins_of[_obj_uuid]:
                        resolve_pin(pin_ref)
                        _, pin_vg_name = decode_vertex_group_identifier(
                            pin_ref.name
                        )
                        moves = bool(pin_ref.has_captured_anim or pin_ref.follow_name) or any(
                            op.op_type in ("SPIN", "SCALE", "MOVE_BY", "TORQUE")
                            for op in pin_ref.operations
                        )
                        color = _MOVING_PIN if moves else _HELD_PIN
                        points = np.asarray(
                            hair_pin_indices(obj, pin_vg_name), dtype=np.intp)
                        pin_data.add(
                            _world_positions(
                                world_matrix,
                                hair_local[points[points < len(hair_local)]],
                            ),
                            group.pin_overlay_size, color,
                        )

                elif obj.type == "CURVE":
                    world_matrix = obj.matrix_world
                    for pin_ref in pins_of[_obj_uuid]:
                        resolve_pin(pin_ref)
                        _, pin_vg_name = decode_vertex_group_identifier(
                            pin_ref.name
                        )
                        key = f"_pin_{pin_vg_name}"
                        raw = obj.get(key)
                        if not raw:
                            continue
                        cp_indices = set(json.loads(raw))
                        has_ops = any(
                            op.op_type in ("SPIN", "SCALE", "MOVE_BY", "TORQUE")
                            for op in pin_ref.operations
                        )
                        color = _MOVING_PIN if has_ops else _HELD_PIN
                        idx = 0
                        found: list = []
                        for spline in obj.data.splines:
                            if spline.type == "BEZIER":
                                for bp in spline.bezier_points:
                                    if idx in cp_indices:
                                        found.append(world_matrix @ bp.co)
                                    idx += 1
                            else:
                                for pt in spline.points:
                                    if idx in cp_indices:
                                        found.append(world_matrix @ Vector(
                                            (pt.co[0], pt.co[1], pt.co[2])))
                                    idx += 1
                        pin_data.add(found, group.pin_overlay_size, color)

    _members.prune()
    return pin_data


def _overlay_object_points(scene, obj_uuid, depsgraph):
    """``(N, 3)`` world positions of the object's vertices as drawn, or
    ``None`` when there is no such object."""
    from ....core.uuid_registry import get_object_by_uuid
    obj = get_object_by_uuid(obj_uuid) if obj_uuid else None
    return None if obj is None else _points_as_drawn(scene, obj, depsgraph)


def _points_as_drawn(scene, obj, depsgraph):
    """``_overlay_object_points`` of an object that need not have a UUID yet."""
    if obj.type == "MESH":
        # Prefer the simulation PC2 cache (animated output positions).
        # _pc2_frame_positions returns local-space rows or None on a cache
        # miss / out-of-range frame.
        positions = _pc2_frame_positions(obj, scene)
        if positions is not None:
            return _world_positions(obj.matrix_world, positions)
        # No PC2: sample the EVALUATED mesh so a modifier-deformed target
        # (Armature, Lattice, Mesh Deform, shape keys, ...) draws its stitch
        # endpoints on the DEFORMED surface the snap targeted and the solver
        # runs on, not the rest/bind pose. For an armature-posed character the
        # bind pose sits far from the deformed surface, so a rest-pose fallback
        # makes the stitch lines shoot off to the bind pose. Mirrors
        # _evaluated_pin_positions; a deform modifier preserves vertex
        # count/order, so index i still names the same vertex the stitch ``ind``
        # does. Falls back to obj.data only when the evaluated mesh is
        # unavailable.
        if depsgraph is not None:
            try:
                eval_obj = obj.evaluated_get(depsgraph)
                eval_mesh = eval_obj.to_mesh()
            except Exception:
                eval_mesh = None
            if eval_mesh is not None:
                try:
                    pts = _world_positions(
                        eval_obj.matrix_world, _local_positions(eval_mesh))
                finally:
                    try:
                        eval_obj.to_mesh_clear()
                    except Exception:
                        pass
                return pts
        return _world_positions(obj.matrix_world, _local_positions(obj.data))
    if obj.type == "CURVE":
        from ....core.curve_rod import sample_curve

        vert, _, _ = sample_curve(obj, obj.matrix_world)
        return np.asarray(vert, dtype=np.float32).reshape(-1, 3)
    return None


def _arc_width(mark, thickness):
    """Wide enough to read beside the stitch lines on a large piece."""
    return max(thickness, 0.03 * float(np.linalg.norm(mark[-1][1] - mark[-1][0])))


def _arc_tris(mark, thickness):
    tris, has_length = _lines_to_tris(mark[:, 0], mark[:, 1], _arc_width(mark, thickness))
    return tris[has_length].reshape(-1, 3).astype(np.float32)


def _fold_line_tris(scene, depsgraph, thickness) -> list:
    """The triangles of the fold lines of every Shell piece, and of the arc of
    each that shows its side."""
    from ....mesh_ops import fold_ops

    out = []
    for group in iterate_active_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        for assigned in group.assigned_objects:
            obj = get_object_by_uuid(assigned.uuid) if assigned.included else None
            if obj is None or obj.type != "MESH" or FINISHED_PIECE_MARK in obj or not fold_ops.folded(group, obj):
                continue
            points = _overlay_object_points(scene, assigned.uuid, depsgraph)
            if points is None or len(points) != len(obj.data.vertices):
                continue
            lines, arcs = fold_ops.fold_marks(obj, np.asarray(points, dtype=np.float64))
            if len(lines):
                # As wide as the arcs: they lie in the cloth, which hides half.
                width = max(_arc_width(mark, thickness) for mark in arcs)
                tris, has_length = _lines_to_tris(lines[:, 0], lines[:, 1], width)
                out.append(tris[has_length].reshape(-1, 3).astype(np.float32))
            out += [_arc_tris(mark, thickness) for mark in arcs]
    return out


def _shows_grain(group, assigned) -> bool:
    """Whether the grain of a Shell piece matters or was set: an arrow on every
    isotropic piece would only be in the way."""
    return bool(assigned.grain_angle or group.bend_warp or group.bend_weft
                or group.shrink_x != group.shrink_y or group.warp_scale != group.weft_scale)


def _grain_tris(scene, depsgraph, thickness) -> list:
    """The triangles of the grainline arrow of every Shell piece that has one,
    lying on the cloth."""
    from ....core import grain
    from ....core.numpy_mesh_utils import loop_triangulate_mesh
    from ....core.pattern import pattern_islands

    out = []
    for group in iterate_active_object_groups(scene):
        if group.object_type != "SHELL":
            continue
        for assigned in group.assigned_objects:
            obj = get_object_by_uuid(assigned.uuid) if assigned.included else None
            if obj is None or obj.type != "MESH" or FINISHED_PIECE_MARK in obj or not _shows_grain(group, assigned):
                continue
            points = _overlay_object_points(scene, assigned.uuid, depsgraph)
            # In Edit Mode the mesh itself holds no UV value.
            if points is None or len(points) != len(obj.data.vertices) or obj.mode == "EDIT":
                continue
            uv_map = assigned.pattern_uv_map if assigned.rest_shape_source == "UV_PATTERN" else ""
            tri, uv = loop_triangulate_mesh(obj.data, uv_map)
            if not len(uv):
                continue
            corners = np.asarray(points, dtype=np.float64)[tri]
            part = pattern_islands(tri.astype(np.int64), len(points))
            for piece, run in grain.grainline(uv, corners, assigned.grain_angle, part):
                own = corners[part == piece]
                normal = np.cross(own[:, 1] - own[:, 0], own[:, 2] - own[:, 0]).sum(axis=0)
                lines = grain.arrow(run, normal)
                width = max(thickness, 0.006 * float(np.linalg.norm(run[-1] - run[0])))
                tris, has_length = _lines_to_tris(lines[:, 0], lines[:, 1], width)
                out.append(tris[has_length].reshape(-1, 3).astype(np.float32))
    return out


def _build_hold_batches(scene, depsgraph, overlay_version) -> list:
    """A line along what is held on a body (``mesh_ops/hold_ops.py``)."""
    from ....mesh_ops import hold_ops

    ends = []
    for obj in _shell_pieces(scene):
        slots = hold_ops.slots(scene, obj)
        if not slots or FINISHED_PIECE_MARK in obj:
            continue
        if obj.mode == "EDIT":
            ends.append(hold_ops.outline_in_edit(obj, slots))
            continue
        members = _pin_members(obj, overlay_version, defer=True)
        members = [members[k] for k in slots if k in members]
        points = _points_as_drawn(scene, obj, depsgraph) if members else None
        if points is not None and len(points) == len(obj.data.vertices):
            ends.append(points[hold_ops.outline(obj, np.concatenate(members))])
    ends = np.concatenate(ends) if ends else np.empty((0, 2, 3))
    if not len(ends):
        return []
    # Wide enough to read: the line lies in the cloth, which hides half.
    points = ends.reshape(-1, 3)
    width = _HOLD_WIDTH * float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
    tris, has_length = _lines_to_tris(ends[:, 0], ends[:, 1], width)
    pos = tris[has_length].reshape(-1, 3).astype(np.float32)
    return [(batch_for_shader(gpu.shader.from_builtin("UNIFORM_COLOR"), "TRIS", {"pos": pos}), _HOLD_COLOR)]


def _stitch_line_batches(scene, depsgraph, thickness) -> list:
    """The stitch lines of every visible mesh, a batch per color. A cloth in no
    group yet shows its lines too, since they are drawn before it is set up."""
    from ....mesh_ops import stitch_line_ops

    by_color = {}
    for obj in scene.objects:
        if obj.type != "MESH" or not obj.ppf_stitch_lines or not obj.visible_get():
            continue
        edges, ids = stitch_line_ops.edge_ids(obj)
        points = _points_as_drawn(scene, obj, depsgraph) if len(edges) else None
        if points is None or edges.max() >= len(points):
            continue
        ends = np.asarray(points, dtype=np.float64)[edges]
        # Wide enough to read: the line lies in the cloth, which hides half.
        width = max(thickness, 0.1 * float(np.median(np.linalg.norm(ends[:, 1] - ends[:, 0], axis=1))))
        for item in obj.ppf_stitch_lines:
            own = ends[ids == item.line_id]
            if len(own):
                tris, has_length = _lines_to_tris(own[:, 0], own[:, 1], width)
                by_color.setdefault((*item.color, 1.0), []).append(
                    tris[has_length].reshape(-1, 3).astype(np.float32))
    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    return [(batch_for_shader(shader, "TRIS", {"pos": np.concatenate(tris)}), color)
            for color, tris in by_color.items()]


def _fold_arcs(pair, source, points, thickness) -> list:
    """The triangles of the arc of each folded seam of a welded *pair*."""
    from ....mesh_ops import seam_ops

    points = np.asarray(points, dtype=np.float64)
    out = []
    for seam in seam_ops.read_seams(pair):
        mark = seam_ops.fold_mark(seam, source, points)
        if mark is not None:
            out.append(_arc_tris(mark, thickness))
    return out


def _build_snap_batches(scene, depsgraph):
    state = get_addon_data(scene).state
    all_tris = []
    fold_tris = []
    snap_points = PointSet()
    thickness = 0.0018
    stitch_cache.retain({
        stitch_cache.slot_of(other, pair)
        for other in bpy.data.scenes
        for pair in get_addon_data(other).state.merge_pairs
    })

    from ..tailor_mode import draws_seams

    in_mode = draws_seams(scene)
    for pair in state.merge_pairs:
        if not pair.show_stitch or in_mode and pair.seams_json:
            continue
        text = pair.cross_stitch_json
        if not text:
            continue
        stitch = stitch_cache.stitch_of(stitch_cache.slot_of(scene, pair), text)
        if stitch.error is not None:
            raise ValueError(
                f"merge pair {pair.object_a} <-> {pair.object_b}: its stored "
                f"stitch cannot be read ({stitch.error}); click Re-snap"
            )
        if not stitch.is_object:
            raise ValueError(
                f"merge pair {pair.object_a} <-> {pair.object_b}: its stored "
                "stitch is not an object; click Re-snap"
            )

        source_uuid, target_uuid = stitch.source_uuid, stitch.target_uuid
        if not source_uuid or not target_uuid or not stitch.drawable:
            continue
        # The finished view shows these two pieces sewn.
        sides = [get_object_by_uuid(uuid) for uuid in (source_uuid, target_uuid)]
        if all(obj is not None and FINISHED_PIECE_MARK in obj for obj in sides):
            continue

        source_points = _overlay_object_points(scene, source_uuid, depsgraph)
        target_points = _overlay_object_points(scene, target_uuid, depsgraph)
        if source_points is None or target_points is None:
            continue

        # Each drawn row's source vertex, target triangle and weights: the
        # source is a single Blender vertex (degenerate [si, si, si]), and a
        # row naming a vertex the objects no longer have is not drawn.
        sources, corners, weights = stitch.rows()
        drawn = (
            (sources >= 0) & (sources < len(source_points))
            & ((corners >= 0) & (corners < len(target_points))).all(axis=1)
        )
        if not drawn.any():
            continue
        sources, corners, weights = sources[drawn], corners[drawn], weights[drawn]

        source_pos = np.asarray(source_points, dtype=np.float32)[sources]
        target_pos = np.einsum(
            "ij,ijk->ik",
            weights,
            np.asarray(target_points, dtype=np.float64)[corners],
        ).astype(np.float32)
        tris, has_length = _lines_to_tris(source_pos, target_pos, thickness)
        all_tris.append(tris[has_length].reshape(-1, 3).astype(np.float32))
        snap_points.add(source_pos, _SNAP_SRC_POINT_SIZE, (1.0, 0.7, 0.2, 1.0))
        snap_points.add(target_pos, _SNAP_DST_POINT_SIZE, (1.0, 1.0, 0.2, 1.0))
        if pair.weld and pair.seams_json:
            fold_tris += _fold_arcs(pair, sides[0], source_points, thickness)

    ends = tack_ops.marks(scene, lambda obj: _overlay_object_points(scene, get_object_uuid(obj), depsgraph))
    if ends:
        ends = np.asarray(ends, dtype=np.float32)
        tris, has_length = _lines_to_tris(ends[:, 0], ends[:, 1], thickness)
        all_tris.append(tris[has_length].reshape(-1, 3).astype(np.float32))
        snap_points.add(ends[:, 0], _SNAP_SRC_POINT_SIZE, (1.0, 0.7, 0.2, 1.0))
        snap_points.add(ends[:, 1], _SNAP_DST_POINT_SIZE, (1.0, 1.0, 0.2, 1.0))

    fold_tris += _fold_line_tris(scene, depsgraph, thickness)
    fold_tris = [tris for tris in fold_tris if len(tris)]
    triangles = np.concatenate(all_tris) if all_tris else ()
    batches = _stitch_line_batches(scene, depsgraph, thickness)
    grain_tris = _grain_tris(scene, depsgraph, thickness)
    if grain_tris:
        batches.append((batch_for_shader(
            gpu.shader.from_builtin("UNIFORM_COLOR"), "TRIS", {"pos": np.concatenate(grain_tris)}), _GRAIN_COLOR))
    if not len(triangles) and not fold_tris:
        return batches, snap_points

    shader = gpu.shader.from_builtin("UNIFORM_COLOR")
    if len(triangles):
        batch = batch_for_shader(shader, "TRIS", {"pos": triangles})
        batches.append((batch, (1.0, 0.9, 0.2, 0.95)))
    if fold_tris:
        batches.append((
            batch_for_shader(shader, "TRIS", {"pos": np.concatenate(fold_tris)}), _FOLD_COLOR))
    return batches, snap_points
