# File: encoder/pin.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import json

import bpy  # pyright: ignore
import numpy as np
from mathutils import Vector  # pyright: ignore

from ...models.groups import decode_vertex_group_identifier, pin_is_plain
from ...models.material_maps import pin_tracks_rest_shape
from ..stepped import drain
from ..frame_mark import frame_mark, restore_mark
from ..numpy_mesh_utils import mesh_vertex_positions, points_through
from ..pin_follow import follows, track_key, track_steps
from ..pin_keys import renumbered_keys_refusal
from ..utils import (
    get_id_fcurves,
    get_vertices_in_group,
    keyframe_frames,
    pin_covers_all_vertices,
    world_matrix,
)
from . import (
    _swap_axes,
    _to_solver,
    check_frame_window,
    frame_to_time,
    op_type_label,
    resolve_solver_fps,
    resolve_start_frame,
    resolve_time_scale,
)
from ...i18n.text import iface_


def _solver_rot_matrix(obj):
    """Translation-stripped solver world matrix (rotation+scale only).

    The solver stores vertices in untranslated space and tracks object
    translation separately as displacement, so vertex-derived positions
    must drop the translation component. See README "Solver space
    convention".
    """
    return world_matrix(obj).to_3x3().to_4x4()


def _curve_point_cos(obj) -> list:
    """The control points of the CURVE *obj* in flat index order: the Bezier
    points of a spline, or its NURBS and poly points, spline after spline."""
    cos = []
    for s in obj.data.splines:
        if s.type == "BEZIER":
            cos.extend(bp.co for bp in s.bezier_points)
        elif s.type in ("NURBS", "POLY"):
            cos.extend(Vector((p.co[0], p.co[1], p.co[2])) for p in s.points)
    return cos


def _get_point_cos(obj, indices) -> list:
    """Control point positions by flat index (MESH, CURVE and Hair Curves), in
    the order of *indices*. A curve is walked once for all of them: walking it
    for each index made a pin over its points grow with the square of their
    count."""
    if obj.type == "MESH":
        vertices = obj.data.vertices
        return [vertices[i].co for i in indices]
    if obj.type == "CURVES":
        points = obj.data.points
        return [Vector(points[i].position) for i in indices]
    if obj.type == "CURVE":
        cos = _curve_point_cos(obj)
        out = []
        for i in indices:
            # Every caller reads an index it has checked against the object.
            if not 0 <= i < len(cos):
                raise IndexError(i)
            out.append(cos[i])
        return out
    if len(indices):
        raise IndexError(indices[0])
    return []


def _points_through(obj, indices, matrix):
    """``matrix @ co`` of each control point of *indices*, in their order, as
    rows of doubles. A mesh is read in bulk: an object made of each vertex of
    a large pin took a tenth of a second per question."""
    if obj.type != "MESH" or not len(indices):
        return np.array([list(matrix @ co) for co in _get_point_cos(obj, indices)])
    at = np.asarray(indices, dtype=np.int64)
    axes = points_through(mesh_vertex_positions(obj.data)[at], matrix)
    return np.array(axes.T, dtype=np.float64, order="C")


def _get_point_co(obj, idx):
    """Get control point position by flat index (MESH, CURVE and Hair Curves)."""
    return _get_point_cos(obj, [idx])[0]


def _center_vertex_co(obj, idx, prefix, vg_name, obj_name):
    """The position of the VERTEX center *idx* of a pin operation's *prefix*
    ("spin" or "scale") center, refused by name when it names no point of
    *obj*.

    The index is stored as typed, copied or loaded, and the mesh may have
    lost vertices since, so it is checked here, where it is read."""
    from ..center_vertex import control_point_count

    count = control_point_count(obj)
    if 0 <= idx < count:
        return _get_point_co(obj, idx)
    if prefix == "spin":
        template = iface_(
            "Pin '{vg_name}' on '{object}': Spin center vertex {index} names "
            "no vertex of the object, which has {count}: pick a vertex in "
            "Edit Mode"
        )
    else:
        template = iface_(
            "Pin '{vg_name}' on '{object}': Scale center vertex {index} names "
            "no vertex of the object, which has {count}: pick a vertex in "
            "Edit Mode"
        )
    raise ValueError(template.format(
        vg_name=vg_name, object=obj_name, index=idx, count=count))


def _get_pin_indices(obj, vg_name):
    """Get pin vertex indices for MESH, CURVE and Hair Curves objects."""
    if obj.type == "CURVE":
        raw = obj.get(f"_pin_{vg_name}")
        return json.loads(raw) if raw else []
    if obj.type == "CURVES":
        from ..hair_curves import pin_indices
        return pin_indices(obj, vg_name)
    vg = obj.vertex_groups.get(vg_name)
    if vg:
        return get_vertices_in_group(obj, vg)
    return []


def _config_indices(obj, vg_name):
    """The indices a pin's config is keyed by: the solver's vertex indices.

    A MESH or Hair Curves pin holds simulated vertices directly. A CURVE pin
    holds control points, and the rod it ships is sampled along the curve, so
    its indices are mapped onto the sampled vertices ``info["pin"]`` carries
    in encoder/mesh.py (the solver's ``pin_holder.index``). Keyed at the
    control points instead, a spin or move_by config would miss the
    frontend's lookup ``obj_cfg.get(sampled_idx)``.
    """
    indices = _get_pin_indices(obj, vg_name)
    if obj.type == "CURVE":
        from ..curve_rod import map_cp_pins_to_sampled
        return map_cp_pins_to_sampled(obj, indices)
    return indices


def pin_vertex_indices(obj, vg_name, pin_label, group_name):
    """The vertices (control points, on a CURVE) the pin *vg_name* holds on
    *obj*, refused by name when it holds none.

    A MESH pin reads its vertex group, a CURVE pin its ``_pin_<vg_name>``
    record, and a Hair Curves pin its point attribute or, for the pin named
    ``Roots`` with no such attribute, the first segment of every curve
    (``hair_curves.pin_indices``). A weighted Hair Curves pin whose weight is
    not a finite number somewhere is refused by name too, since that point
    would otherwise leave the pin unannounced (``hair_curves.pin_weights``).
    A pin whose group is gone (deleted, or renamed and then edited so
    its contents no longer identify it) and a pin whose group is empty both
    hold nothing, and skipping either would transfer the object without a pin
    the artist sees in the pin list. The data encoder and the param encoder
    both read a transferred object's pins through this, so they refuse the
    same pins in the same words. *pin_label* names the pin when *vg_name* is
    empty.
    """
    if obj.type == "CURVE":
        raw = obj.get(f"_pin_{vg_name}") if vg_name else None
        present = raw is not None
        indices = json.loads(raw) if raw else []
        held = iface_("control points")
    elif obj.type == "CURVES":
        from ..hair_curves import pin_exists, pin_indices, pin_weights
        present = pin_exists(obj, vg_name)
        if present:
            pin_weights(obj, vg_name)
        indices = pin_indices(obj, vg_name) if present else []
        held = iface_("points")
    else:
        vg = obj.vertex_groups.get(vg_name) if vg_name else None
        present = vg is not None
        indices = get_vertices_in_group(obj, vg) if present else []
        held = iface_("vertices")
    where = (
        iface_("Pin '{pin}' on '{object}' in group '{group_name}'").format(
            pin=vg_name or pin_label,
            object=obj.name,
            group_name=group_name,
        )
    )
    if not present:
        raise ValueError(
            iface_(
                "{where}: its vertex group no longer exists (deleted, or renamed "
                "and then edited). Pin the group you mean again, or remove the pin."
            ).format(where=where)
        )
    if not indices:
        raise ValueError(
            iface_(
                "{where}: its vertex group holds no {held}, so the pin holds "
                "nothing. Assign {held} to the group, or remove the pin."
            ).format(where=where, held=held)
        )
    return list(indices)


def _max_towards_center(obj, vg_name, state, direction, frame=None, eps=1e-3):
    """Compute center from pin vertices furthest towards a direction (grab-style).

    The direction is in Blender world space. Vertex selection is done in
    Blender world space, then the centroid is transformed to solver space
    via world_matrix (axis swap only).

    If frame is given, evaluates vertex positions at that frame.

    A zero-length direction selects no vertex as furthest, so it is refused by
    name. Answering with some other point instead would spin or scale the pin
    about a center the artist never picked, and one the viewport overlay does
    not draw either: it falls back to the centroid of the whole pin.
    """
    pin_indices = _get_pin_indices(obj, vg_name)
    if not pin_indices:
        return [0.0, 0.0, 0.0]
    d = np.array(direction, dtype=np.float64)
    d_norm = np.linalg.norm(d)
    if not d_norm >= 1e-12:
        raise ValueError(
            iface_(
                "Pin '{vg_name}' on '{object}': the Max Towards center has a "
                "zero-length direction, which picks no vertex as furthest; give it "
                "a direction"
            ).format(vg_name=vg_name, object=obj.name)
        )
    d = d / d_norm
    saved_frame = frame_mark(bpy.context.scene)
    try:
        if frame is not None:
            bpy.context.scene.frame_set(frame)
        # Select vertices in Blender world space (direction is Blender space)
        blender_mat = obj.matrix_world
        positions = _points_through(obj, pin_indices, blender_mat)
        projections = positions @ d
        max_val = projections.max()
        mask = projections > max_val - eps
        selected_indices = [pin_indices[i] for i in np.flatnonzero(mask)]
        # Compute centroid in solver space without translation (solver adds
        # displacement separately, so positions must be in untranslated space).
        solver_mat = _solver_rot_matrix(obj)
        solver_positions = _points_through(obj, selected_indices, solver_mat)
        centroid = solver_positions.mean(axis=0)
    finally:
        # A raise between the two frame sets left the timeline on the op's frame.
        if frame is not None:
            restore_mark(bpy.context.scene, saved_frame)
    return centroid.tolist()


_PIN_VERTEX_CO_RGX = None  # lazy-initialized in the collector below
# F-curves the collector reads between two yields.
_COLLECT_LOOK = 2000
# Pinned vertices whose configuration is laid out between two yields.
_CONFIG_LOOK = 1 << 14


def _collect_pin_vertex_fcurve_frames(obj, vg_name):
    """:func:`_collect_pin_vertex_fcurve_frames_steps` in one call."""
    return drain(_collect_pin_vertex_fcurve_frames_steps(obj, vg_name))


def _collect_pin_vertex_fcurve_frames_steps(obj, vg_name):
    """Read the vertex-co fcurves on pinned vertices from the action slot
    that animates ``obj.data``. Returns ``(sorted_unique_frames, lookup)``
    where ``lookup`` is ``{(vertex_index, axis_index): fcurve}``, or
    ``([], {})`` when no animation data or no matching fcurves exist.

    Only the mesh's own slot counts (``get_id_fcurves``): another slot of a
    shared action animates another datablock, and a mesh with no slot
    assigned is animated by none, as Blender plays it.
    """
    import re

    global _PIN_VERTEX_CO_RGX
    if _PIN_VERTEX_CO_RGX is None:
        _PIN_VERTEX_CO_RGX = re.compile(r"vertices\[(\d+)\]\.co$")
    rgx = _PIN_VERTEX_CO_RGX

    ad = obj.data.animation_data
    action = ad.action if ad is not None else None
    if action is None:
        return [], {}

    # A slice of its own: what ran before it is a large step too.
    yield
    pinned = set(_get_pin_indices(obj, vg_name))
    if not pinned:
        return [], {}

    lookup: dict[tuple[int, int], object] = {}
    keyed: list = []

    def consume(fc):
        m = rgx.match(fc.data_path)
        if m is None:
            return
        ai = fc.array_index
        if not (0 <= ai < 3):
            return
        vi = int(m.group(1))
        if vi not in pinned:
            return
        lookup[(vi, ai)] = fc
        keyed.append(keyframe_frames(fc))

    yield
    curves = get_id_fcurves(obj.data)
    for i, fc in enumerate(curves):
        if not i % _COLLECT_LOOK:
            yield
        consume(fc)

    if not keyed:
        return [], lookup
    # ``np.rint`` rounds half to even, as ``round`` does.
    frames = np.unique(np.rint(np.concatenate(keyed)).astype(np.int64))
    return frames.tolist(), lookup


def _encode_pin_config(context, groups, state, fps=None, start_frame=None,
                       follow_tracks=None):
    """:func:`_encode_pin_config_steps` run to its end."""
    return drain(_encode_pin_config_steps(
        context, groups, state, fps, start_frame, follow_tracks))


def _track_times(times) -> np.ndarray:
    """The sample *times* every vertex of a track shares, which the payload
    writes as the list of numbers they are. An array and not a list: a dict
    holding only numbers and arrays is none of the garbage collector's
    business, and three dicts for each of 120,000 tracked vertices made it
    stop the interface for a tenth of a second."""
    return np.array(times, dtype=np.float64)


def _parts(items, size: int):
    """The list *items*, *size* at a time."""
    for start in range(0, len(items), size):
        yield items[start:start + size]


def _encode_pin_config_steps(context, groups, state, fps=None, start_frame=None,
                             follow_tracks=None):
    """Encode pin vertex group config and animation, in steps
    (``steps.drain``).

    ``follow_tracks`` is what ``pin_follow.track_steps`` gives for the pins
    that follow a surface; a caller that omits it gets it worked out here.

    ``fps`` and ``start_frame`` are resolved once by ``_build_param_dict`` and
    threaded in so the whole param build shares a single frame rate and time
    origin; callers that omit them (e.g. debug scenarios) fall back to
    resolving them here.
    """
    if fps is None:
        # Solver-fps (Time Scale applied): pin schedules are solver seconds.
        fps = resolve_solver_fps(state)
    if start_frame is None:
        start_frame = resolve_start_frame(state)
    if follow_tracks is None and not any(
            follows(pin) for group in groups for pin in group.pin_vertex_groups):
        follow_tracks = {}
    if follow_tracks is None:
        from .mesh import evaluate_at_start_frame
        with evaluate_at_start_frame(context, state):
            follow_tracks = yield from track_steps(context, groups, state, start_frame)
    # Collect per-object pin config (duration, pull, operations) keyed by vertex index
    # Structure: {obj_name: {vertex_index: {"unpin_time": ..., "pull_strength": ..., "operations": [...]}}}
    pin_config = {}
    for group in groups:
        if group.object_type == "STATIC":
            continue
        # The objects the data encoder transfers, whose pins it reads.
        shipped = {a.uuid for a in group.assigned_objects if a.included}
        for pin_item in group.pin_vertex_groups:
            yield
            has_operations = len(pin_item.operations) > 0
            # EMBEDDED_MOVE (the fcurve-keyframed-pin sentinel) lives
            # in ``operations``, so ``has_operations`` already covers
            # the keyframed-pin case alongside Move/Spin/Scale/Torque.
            # SOLID is never skipped on the plain-pin condition: a static
            # (no duration / no pull / no ops) hard-intent SOLID pin must still
            # emit a cfg so it can carry the fix_weight_threshold toggle to the
            # decoder. Non-SOLID keeps the plain-pin skip.
            # ``allow_intersection`` joins the condition for the same reason
            # fix_weight_threshold keeps SOLID out of it: it is a per-pin
            # setting the decoder can only see through a cfg, so a non-SOLID
            # pin whose ONLY non-default setting is the allowance has to emit
            # one. Leaving it out of the test would drop that cfg here and the
            # checkbox would silently do nothing.
            plain = pin_is_plain(group, pin_item)
            from ..uuid_registry import resolve_pin, get_or_create_object_uuid
            obj = resolve_pin(pin_item)
            if not obj or obj.type not in ("MESH", "CURVE", "CURVES"):
                continue
            # Re-read after resolve_pin (handles object + VG renames)
            obj_name, vg_name = decode_vertex_group_identifier(pin_item.name)
            if plain:
                # A plain pin has no setting to emit, and a vertex with no cfg
                # is what the decoder holds exactly. The later pin in the list
                # wins on a vertex two pins share, so this one takes its
                # vertices back from every pin listed before it: the hard
                # roots of a strand stay hard under a pull pin that grades
                # the whole strand, provided the roots are listed after it.
                obj_uuid = get_or_create_object_uuid(obj)
                earlier = pin_config.get(obj_uuid)
                if earlier:
                    for part in _parts(_config_indices(obj, vg_name), _CONFIG_LOOK):
                        for vi in part:
                            earlier.pop(vi, None)
                        yield
                    if not earlier:
                        del pin_config[obj_uuid]
                continue
            if pin_item.object_uuid in shipped:
                # A pin that holds nothing is refused by name, as the data
                # encoder refuses it, so an Update Params that never sends
                # geometry still cannot drop it.
                pin_vertex_indices(obj, vg_name, pin_item.name, group.name)
            elif not obj_name or not vg_name or not _get_pin_indices(
                obj, vg_name
            ):
                # The object is excluded from its group, so neither payload
                # carries it or its pins.
                continue
            obj_uuid = get_or_create_object_uuid(obj)
            has_embedded_move = any(
                op.op_type == "EMBEDDED_MOVE" for op in pin_item.operations
            )
            # A Hair Curves pin carries the sentinel only through Capture
            # Deformation: its points take no keyframes, so the track below
            # can come from the captured cache alone.
            if has_embedded_move and obj.type not in ("MESH", "CURVES"):
                raise ValueError(
                    iface_(
                        "Pin '{vg_name}' on '{object}': keyframed pin animation is "
                        "only supported for mesh objects"
                    ).format(vg_name=vg_name, object=obj_name)
                )
            # Keyframed pin animation composes cleanly with Move/Spin/
            # Scale via ``embedded_move_index`` (the decoder splices
            # the per-vertex pin_anim track in among the explicit
            # ops). Only Torque is genuinely incompatible, since it
            # shares the per-pin force-vs-kinematic switch the
            # kinematic ops use.
            if has_embedded_move and has_operations:
                if any(op.op_type == "TORQUE" for op in pin_item.operations):
                    raise ValueError(
                        iface_(
                            "Pin '{vg_name}' on '{object}': keyframed pin "
                            "animation cannot be combined with Torque operations"
                        ).format(vg_name=vg_name, object=obj_name)
                    )
            cfg = {}
            if pin_item.use_pin_duration:
                cfg["unpin_time"] = float(pin_item.pin_duration) / fps
            if pin_item.use_pull:
                cfg["pull_strength"] = float(pin_item.pull_strength)
            # A captured deformation on a SOLID group can drive a time-varying
            # rest shape so the dynamic body settles into the motion instead of
            # fighting it. Applies to BOTH pin modes - a pull pin (weak soft
            # pull) and a fixed pin (exact Dirichlet fix) track the same rest
            # shape; only the pin constraint differs. This is OPT-IN via the
            # per-pin "Track Rest-Pose Deformation" toggle. Gated on a FULL pin
            # (every vertex in the group): with the whole mesh captured, the
            # rest pose is the captured deformation itself (every sim vertex is
            # driven), so there is no partial-pin reconstruction and no boundary
            # tear. SOLID only.
            if pin_tracks_rest_shape(group, pin_item):
                if not pin_covers_all_vertices(obj, vg_name):
                    raise ValueError(
                        iface_(
                            "Pin '{vg_name}' on '{object}': Track Rest-Pose "
                            "Deformation needs the pin to hold every vertex of the "
                            "object, and this one holds only some. Pin every "
                            "vertex, or turn the tracking off."
                        ).format(vg_name=vg_name, object=obj_name)
                    )
                cfg["rest_shape_track"] = True
            # Per-pin intersection allowance (issue #138). Unlike
            # rest_shape_track it is gated on nothing here: it applies to every
            # group type, to both pin modes, and with or without a capture,
            # because the element-level scope ("every vertex of the face or
            # segment is held by pins that set this") is resolved in the solver
            # from the pins it receives, not from mesh coverage the encoder
            # could measure. Only the True case is emitted, so a decoder that
            # finds no key leaves the holder at its default of False.
            if getattr(pin_item, "allow_intersection", False):
                cfg["allow_intersection"] = True
            if has_operations:
                ops_list = []
                # Centroid for CENTROID-mode spin/scale: frame-1 vertex
                # positions in the no-translation solver frame.
                centroid_blender = None
                pin_indices = _get_pin_indices(obj, vg_name)
                if pin_indices:
                    mat = _solver_rot_matrix(obj)
                    positions = _points_through(obj, pin_indices, mat)
                    centroid_blender = [
                        sum(positions[:, axis].tolist()) / len(positions)
                        for axis in range(3)
                    ]
                    yield
                # Validate: torque cannot be mixed with kinematic ops
                op_types = {o.op_type for o in pin_item.operations}
                has_torque = "TORQUE" in op_types
                has_kinematic = op_types & {"MOVE_BY", "SPIN", "SCALE"}
                if has_torque and has_kinematic:
                    raise ValueError(
                        iface_(
                            "Pin '{vg_name}' on '{object}': torque cannot be mixed "
                            "with Move/Spin/Scale operations"
                        ).format(vg_name=vg_name, object=obj_name)
                    )
                # Object's solver-space translation (displacement).
                # Subtract from absolute centers so they match the solver's
                # untranslated vertex space.
                disp = world_matrix(obj).to_translation()
                for op in pin_item.operations:
                    # EMBEDDED_MOVE is the sentinel signaling
                    # keyframe animation; it has no runtime semantics
                    # itself, the per-vertex pin_anim track is what
                    # the solver actually consumes.
                    if op.op_type == "EMBEDDED_MOVE":
                        continue
                    # Checked before anything else is read off the op, so a
                    # window the solve cannot honor is what gets reported.
                    check_frame_window(
                        iface_(
                            "Pin '{vg_name}' on '{object}': its {operation} "
                            "operation"
                        ).format(
                            vg_name=vg_name, object=obj_name,
                            operation=op_type_label(op),
                        ),
                        op.frame_start, op.frame_end, start_frame,
                    )
                    op_dict = {"type": op.op_type.lower()}
                    if op.op_type == "MOVE_BY":
                        op_dict["delta"] = _to_solver(op.delta)
                    elif op.op_type == "SPIN":
                        if op.spin_center_mode == "CENTROID" and centroid_blender:
                            op_dict["center_mode"] = "centroid"
                            op_dict["center"] = centroid_blender
                        elif op.spin_center_mode == "MAX_TOWARDS":
                            op_dict["center_mode"] = "absolute"
                            op_dict["center"] = _max_towards_center(
                                obj, vg_name, state, list(op.spin_center_direction),
                                frame=op.frame_start,
                            )
                        elif op.spin_center_mode == "VERTEX":
                            if op.spin_center_vertex < 0:
                                raise ValueError(
                                    iface_(
                                        "Pin '{vg_name}' on '{object}': Spin "
                                        "center vertex not set: pick a vertex in "
                                        "Edit Mode"
                                    ).format(
                                        vg_name=vg_name,
                                        object=obj_name,
                                    )
                                )
                            op_dict["center_mode"] = "absolute"
                            mat_nt = _solver_rot_matrix(obj)
                            op_dict["center"] = list(mat_nt @ _center_vertex_co(
                                obj, op.spin_center_vertex, "spin", vg_name, obj_name))
                        else:
                            op_dict["center_mode"] = "absolute"
                            c = Vector(_to_solver(op.spin_center)) - disp
                            op_dict["center"] = list(c)
                        # Normalize the spin axis so the frontend's rotation
                        # formula (which takes it as a unit vector) gets the
                        # angular velocity the user asked for, regardless of
                        # the magnitude they typed in the UI. A zero-length
                        # axis names no rotation, and the solver's rotation
                        # formula turns it into a collapse toward the center,
                        # so a spin that moves at all needs one.
                        axis = _swap_axes(op.spin_axis)
                        axis_arr = np.asarray(axis, dtype=np.float64)
                        axis_norm = float(np.linalg.norm(axis_arr))
                        if axis_norm > 0.0:
                            axis_arr = axis_arr / axis_norm
                        elif float(op.spin_angular_velocity) != 0.0:
                            raise ValueError(
                                iface_(
                                    "Pin '{vg_name}' on '{object}': Spin has a "
                                    "zero-length axis but an angular velocity of "
                                    "{angular_velocity} deg/s; give it an axis"
                                ).format(
                                    vg_name=vg_name,
                                    object=obj_name,
                                    angular_velocity=float(op.spin_angular_velocity),
                                )
                            )
                        if op.spin_flip:
                            axis_arr = -axis_arr
                        op_dict["axis"] = axis_arr.tolist()
                        # Authored in ANIMATION degrees/second; Time Scale re-interprets
                        # animation seconds, so convert to physical rate by
                        # multiplying, keeping rotation-per-frame invariant
                        # and SPIN in sync with keyframed motion.
                        op_dict["angular_velocity"] = (
                            float(op.spin_angular_velocity)
                            * resolve_time_scale(state)
                        )
                    elif op.op_type == "SCALE":
                        if op.scale_center_mode == "CENTROID" and centroid_blender:
                            op_dict["center_mode"] = "centroid"
                            op_dict["center"] = centroid_blender
                        elif op.scale_center_mode == "MAX_TOWARDS":
                            op_dict["center_mode"] = "absolute"
                            op_dict["center"] = _max_towards_center(
                                obj, vg_name, state, list(op.scale_center_direction),
                                frame=op.frame_start,
                            )
                        elif op.scale_center_mode == "VERTEX":
                            if op.scale_center_vertex < 0:
                                raise ValueError(
                                    iface_(
                                        "Pin '{vg_name}' on '{object}': Scale "
                                        "center vertex not set: pick a vertex in "
                                        "Edit Mode"
                                    ).format(
                                        vg_name=vg_name,
                                        object=obj_name,
                                    )
                                )
                            op_dict["center_mode"] = "absolute"
                            mat_nt = _solver_rot_matrix(obj)
                            op_dict["center"] = list(mat_nt @ _center_vertex_co(
                                obj, op.scale_center_vertex, "scale", vg_name, obj_name))
                        else:
                            op_dict["center_mode"] = "absolute"
                            c = Vector(_to_solver(op.scale_center)) - disp
                            op_dict["center"] = list(c)
                        op_dict["factor"] = float(op.scale_factor)
                    elif op.op_type == "TORQUE":
                        comp_idx = {"PC1": 0, "PC2": 1, "PC3": 2}.get(
                            op.torque_axis_component, 2,
                        )
                        op_dict["axis_component"] = comp_idx
                        op_dict["magnitude"] = float(op.torque_magnitude)
                        # Find the vertex with max projection onto PCA axis
                        # as orientation hint (index into the pin group)
                        pin_indices_hint = _get_pin_indices(obj, vg_name)
                        if len(pin_indices_hint) < 3:
                            raise ValueError(
                                iface_(
                                    "Pin '{vg_name}' on '{object}': TORQUE "
                                    "requires at least 3 vertices for PCA axis "
                                    "(got {count})"
                                ).format(
                                    vg_name=vg_name,
                                    object=obj_name,
                                    count=len(pin_indices_hint),
                                )
                            )
                        mat_hint = world_matrix(obj)
                        pos_hint = _points_through(
                            obj, pin_indices_hint, mat_hint)
                        centroid_hint = pos_hint.mean(axis=0)
                        centered_hint = pos_hint - centroid_hint
                        cov_hint = np.cov(centered_hint, rowvar=False)
                        _, eigvecs_hint = np.linalg.eigh(cov_hint)
                        sort_idx_hint = np.argsort(np.linalg.eigvalsh(cov_hint))[::-1]
                        eigvecs_hint = eigvecs_hint[:, sort_idx_hint]
                        axis_hint = eigvecs_hint[:, comp_idx]
                        projections = centered_hint @ axis_hint
                        if not np.all(np.isfinite(projections)):
                            raise ValueError(
                                iface_(
                                    "Pin '{vg_name}' on '{object}': TORQUE PCA "
                                    "produced non-finite axis (are pins collinear?)"
                                ).format(
                                    vg_name=vg_name,
                                    object=obj_name,
                                )
                            )
                        # The vertex that gives the principal axis its sign.
                        # The solver reads it in the numbering the config is
                        # keyed by, which on a CURVE is the sampled rod's and
                        # not the control points'.
                        extreme = (np.argmin if op.torque_flip else np.argmax)(projections)
                        hint = int(pin_indices_hint[extreme])
                        if obj.type == "CURVE":
                            from ..curve_rod import map_cp_pins_to_sampled
                            (hint,) = map_cp_pins_to_sampled(obj, [hint])
                        op_dict["hint_vertex"] = hint
                    # check_frame_window above holds the window at or after
                    # the starting frame and ending after it starts, so both
                    # times are at or after zero and t_end > t_start.
                    op_dict["t_start"] = frame_to_time(
                        op.frame_start, fps, start_frame,
                    )
                    op_dict["t_end"] = frame_to_time(
                        op.frame_end, fps, start_frame,
                    )
                    op_dict["transition"] = op.transition.lower()
                    ops_list.append(op_dict)
                    yield
                if ops_list:
                    cfg["operations"] = ops_list
            # Key by UUID for rename resilience.
            if obj_uuid not in pin_config:
                pin_config[obj_uuid] = {}
            # Keyframed pin animation. These motion sources can supply
            # ``pin_anim``:
            #
            # 1. Captured depsgraph cache (``_pindeform.pc2``) written
            #    by Capture Deformation. Dense one-sample-per-frame
            #    coverage for Armature / Lattice / mesh-deform / shape-
            #    key driven pins. PC2 wins over fcurves: when both
            #    exist on the same pin, the cache is the live source.
            #
            # 2. Sparse vertex-co fcurves on the mesh's action, authored
            #    via Make Keyframe. The sentinel is an EMBEDDED_MOVE op
            #    in ``pin_item.operations``; its presence tells the
            #    encoder to gather per-vertex pin_anim from the live
            #    action and splice it in at ``embedded_move_index``.
            #    Pub-main mirrors keyframes through
            #    ``state.saved_pin_keyframes`` first which is an O(N^2)
            #    walk; we read fcurves directly to avoid that.
            #
            # 3. The surface the pin follows (``pin_follow``), one sample per
            #    frame like the cache. Such a pin has no operations.
            #
            # STATIC mesh colliders use a separate dense path
            # (``_staticdeform.pc2`` + ``encoder/mesh.py``) and never
            # show up here.
            vert_tracks = {}
            embedded_move_count = sum(
                1 for op in pin_item.operations
                if op.op_type == "EMBEDDED_MOVE"
            )
            if embedded_move_count > 1:
                raise ValueError(
                    iface_(
                        "Pin '{vg_name}' on '{object}': more than one "
                        "EMBEDDED_MOVE operation is not supported"
                    ).format(vg_name=vg_name, object=obj_name)
                )

            # PC2-wins: check the captured cache first. Only a pin captured
            # itself reads it (the op alone also marks manual keyframes): a
            # file left under this name by a removed pin is not this pin's
            # motion.
            from ..pc2 import get_pin_anim_cache, pin_anim_key_clash
            pin_cache = None
            if (embedded_move_count == 1 and pin_item.has_captured_anim
                    and obj.type in ("MESH", "CURVES")):
                other = pin_anim_key_clash(obj, vg_name)
                if other:
                    raise ValueError(
                        iface_(
                            "Pins '{vg_name}' and '{other}' on '{object}' keep "
                            "their captured deformation in the same file. Rename "
                            "one and capture both again."
                        ).format(
                            vg_name=vg_name,
                            other=other,
                            object=obj_name,
                        )
                    )
                pin_cache = get_pin_anim_cache(obj, vg_name)
            if pin_cache is not None and pin_cache.shape[0] >= 2:
                live_pin_indices = _get_pin_indices(obj, vg_name)
                if pin_cache.shape[1] != len(live_pin_indices):
                    raise ValueError(
                        iface_(
                            "Pin '{vg_name}' on '{object}': captured deformation "
                            "cache has {cache_count} vertices but the live pin has "
                            "{live_count}. The vertex group changed since capture; "
                            "press Clear Deformation Cache and Capture Deformation "
                            "again."
                        ).format(
                            vg_name=vg_name,
                            object=obj_name,
                            cache_count=pin_cache.shape[1],
                            live_count=len(live_pin_indices),
                        )
                    )
                from ..pc2 import get_pin_anim_record
                from .capture_refusal import capture_refusal, pin_capture_label
                why = capture_refusal(
                    pin_capture_label(obj, vg_name),
                    get_pin_anim_record(obj, vg_name),
                    int(pin_cache.shape[0]), obj, context.scene,
                    context.evaluated_depsgraph_get(), start_frame,
                )
                if why:
                    raise ValueError(why)
                n_frames_cache = pin_cache.shape[0]
                # Cache row 0 is the pose at the starting frame, which is
                # simulated time zero, so row k is simply k / fps.
                # ``_effective_frame_range`` (static_deform_ops) anchors the
                # capture at the same resolved starting frame.
                cache_times = _track_times([k / fps for k in range(n_frames_cache)])
                # Cache stores positions in world solver space
                # (zup_to_yup @ matrix_world @ co_local), the space the
                # decoder holds the shipped mesh in. Most decoder paths use
                # only consecutive deltas, but a partial SOLID pin's rigid fit
                # pairs the track with the shipped rest pose, so the space is
                # not free.
                for j, vi in enumerate(live_pin_indices):
                    if j % _CONFIG_LOOK == _CONFIG_LOOK - 1:
                        yield
                    vert_tracks[int(vi)] = {
                        "time": cache_times,
                        "position": np.ascontiguousarray(
                            pin_cache[:, j, :].astype(np.float32, copy=False)
                        ),
                    }
                cfg["embedded_move_index"] = 0
                # Skip the fcurve scan entirely; PC2 owns the track.
                fcurve_frames, fcurve_lookup = [], {}
            elif embedded_move_count == 1 and (
                    obj.type == "CURVES"
                    or (obj.type == "MESH" and pin_item.has_captured_anim)):
                # The pin was captured and its cache is gone. With no
                # keyframes to fall back on, shipping it would hold the
                # points still where the artist recorded them moving.
                raise ValueError(
                    iface_(
                        "Pin '{vg_name}' on '{object}': its captured deformation "
                        "cache is missing. Press Capture Deformation again, or "
                        "Clear Deformation Cache to hold the points where they "
                        "start."
                    ).format(vg_name=vg_name, object=obj_name)
                )
            else:
                has_embedded_move_fcurves = (
                    embedded_move_count == 1 and obj.type == "MESH"
                )
                if has_embedded_move_fcurves:
                    moved = renumbered_keys_refusal(obj)
                    if moved:
                        raise ValueError(moved)
                fcurve_frames, fcurve_lookup = (
                    _collect_pin_vertex_fcurve_frames(obj, vg_name)
                    if has_embedded_move_fcurves else ([], {})
                )
            if fcurve_frames:
                wm = world_matrix(obj)
                rot = np.array(
                    [[wm[r][c] for c in range(3)] for r in range(3)],
                    dtype=np.float32,
                )
                # The translation too, so the track is in the solver world
                # space the captured cache above and the shipped mesh are in.
                offset = np.array(
                    [wm[r][3] for r in range(3)], dtype=np.float32,
                )
                # One (time, position) sample per frame below, indexed by
                # vertex. Axes the fcurve doesn't cover sit at the mesh's
                # rest position, mirroring native Blender playback.
                #
                # Sample 0 is the pose at the starting frame, which is
                # simulated time zero and the pose ``encode_obj`` ships each
                # vertex at. The decoder integrates the track as deltas from
                # that shipped position, as it does the captured cache above
                # (whose row 0 is the same pose), so the first sample has to
                # be that pose. Every later sample is an authored key after
                # the starting frame. A key at or before the starting frame
                # reaches the track through the curve's value there; placed
                # at time zero itself, it would offset the whole track by the
                # motion between that key and the starting frame, and a pin
                # keyed across a lead-in would end away from its last key.
                sample_frames = [start_frame] + [
                    f for f in fcurve_frames if f > start_frame
                ]
                n_verts_total = len(obj.data.vertices)
                rest_co = np.empty(n_verts_total * 3, dtype=np.float32)
                obj.data.vertices.foreach_get("co", rest_co)
                rest_pose = rest_co.reshape(n_verts_total, 3)
                times = _track_times([
                    frame_to_time(f, fps, start_frame) for f in sample_frames
                ])
                # Only the pin's own vertices are sampled and carried to solver
                # space: a stack over the whole mesh held every frame of every
                # vertex (hundreds of MB on a garment), and only these rows are
                # shipped.
                pinned_rows = sorted({
                    int(vi) for vi in _get_pin_indices(obj, vg_name)
                    if 0 <= vi < n_verts_total
                })
                row_of = {vi: row for row, vi in enumerate(pinned_rows)}
                pose_stack = np.broadcast_to(
                    rest_pose[pinned_rows],
                    (len(sample_frames), len(pinned_rows), 3),
                ).copy()
                for (vi, ai), fc in fcurve_lookup.items():
                    row = row_of.get(vi)
                    if row is not None:
                        for k, fr in enumerate(sample_frames):
                            pose_stack[k, row, ai] = fc.evaluate(fr)
                transformed = pose_stack @ rot.T + offset
                for vi, row in row_of.items():
                    vert_tracks[vi] = {
                        "time": times,
                        "position": np.ascontiguousarray(
                            transformed[:, row, :]
                        ),
                    }
                # ``embedded_move_index = 0``: Make Keyframe pins the
                # EMBEDDED_MOVE op to slot 0 of ``pin_item.operations``,
                # so after the encode loop skips it the pin_anim track
                # wants slot 0 of the emitted ``operations`` list.
                cfg["embedded_move_index"] = 0
            followed = follow_tracks.get(track_key(group, pin_item))
            if followed is not None:
                indices, positions = followed
                frame_times = _track_times([k / fps for k in range(len(positions))])
                for j, vi in enumerate(indices):
                    if j % _CONFIG_LOOK == _CONFIG_LOOK - 1:
                        yield
                    vert_tracks[int(vi)] = {
                        "time": frame_times,
                        "position": np.ascontiguousarray(positions[:, j, :]),
                    }
                cfg["embedded_move_index"] = 0
            # Tag with group identity so solver can merge torque vertices
            cfg["pin_group_id"] = f"{obj_uuid}:{vg_name}"
            # SOLID hard-pin surface/soft split threshold (per pin). The
            # decoder splits a hard-intent partial-pin SOLID holder into a hard
            # surface shell and a soft-pulled interior; this scalar sets how much
            # of the SURFACE is hard vs soft skirt. 0 = whole pinned surface
            # region hard. Irrelevant to pull pins / non-SOLID.
            if group.object_type == "SOLID":
                cfg["fix_weight_threshold"] = float(
                    getattr(pin_item, "fix_weight_threshold", 0.5)
                )
            config_indices = _config_indices(obj, vg_name)
            # A weighted Hair Curves pin that pulls does so point by point:
            # the decoder pulls each point with the pin's strength times its
            # own weight. A pin that holds exactly has no magnitude to scale,
            # so its weights only say which points it holds.
            point_weights = None
            if obj.type == "CURVES" and pin_item.use_pull:
                from ..hair_curves import pin_weights
                weights = pin_weights(obj, vg_name)
                if weights is not None:
                    point_weights = dict(
                        zip(config_indices, weights.tolist(), strict=True)
                    )
            for part in _parts(config_indices, _CONFIG_LOOK):
                yield
                for vi in part:
                    # Shared group fields, then what is this vertex's own: its
                    # track and its weight.
                    entry = cfg
                    if vi in vert_tracks:
                        entry = {**entry, "pin_anim": {vi: vert_tracks[vi]}}
                    if point_weights is not None:
                        entry = {**entry, "pull_weight": point_weights[vi]}
                    pin_config[obj_uuid][vi] = entry

    return pin_config
