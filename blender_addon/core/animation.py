# File: animation.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import numpy

from .compat.anchors import anchored_by_frame_one_key
from ..models.groups import get_addon_data, iterate_active_object_groups
from .curve_rod import set_handle_types, write_points
from .pc2 import cleanup_mesh_cache, has_mesh_cache
from .stepped import drain, sliced
from .utils import get_id_fcurves, keyframe_frames


def sync_scene_timeline_to_sim(scene, state) -> None:
    """Expand the Blender timeline to contain every simulation frame."""
    from .encoder import resolve_start_frame

    required_end = resolve_start_frame(state) + int(state.frame_count) - 1
    # Credit: reported by ysk424 (GitHub issue #127).
    scene.frame_end = max(int(scene.frame_end), required_end)


def clear_animation_steps(context, move_to_frame: bool = True, job=None):
    """Take the solved animation of every active group's objects away, an
    object a step. The record of fetched frames goes first, so a run left
    between two steps counts as not fetched, and the caches it had not reached
    play on until they are cleared or fetched again."""
    from ..models.groups import iterate_object_groups
    from .fluid_cache import clear_fluid_cache
    from .pc2 import group_pointers, held_outside, uuids_held_outside
    from .statistics_cache import clear_statistics_cache
    from .uuid_registry import get_object_by_uuid, object_index, resolve_assigned

    if move_to_frame:
        from .encoder import resolve_start_frame
        context.scene.frame_set(
            resolve_start_frame(get_addon_data(context.scene).state)
        )
    if job is not None:
        job.wrote = True
    get_addon_data(context.scene).state.clear_fetched_frames()
    clear_statistics_cache()
    clear_fluid_cache()
    mine = group_pointers(iterate_object_groups(context.scene))
    held = uuids_held_outside(mine)
    # UUIDs, not the objects: one may be deleted between two steps.
    members = []
    with object_index():
        for group in iterate_active_object_groups(context.scene):
            for assigned in group.assigned_objects:
                if resolve_assigned(assigned):
                    members.append((assigned.uuid, group.object_type == "STATIC"))

    def clear():
        for index, (uid, static) in enumerate(members):
            if job is not None:
                job.progress = index / len(members)
            yield
            # A Linked Copy shares its objects: a group of another scene that
            # still holds this one keeps playing its cache.
            if held_outside(uid, mine, held):
                continue
            obj = get_object_by_uuid(uid)
            # Mesh and curve: the MESH_CACHE modifier or playback and the PC2
            # file. UI-op static objects get a MESH_CACHE when they are
            # animated via move/spin/scale ops; rest-pose and fcurve-driven
            # ones have none, so for them this does nothing. A Hair Curves
            # object's groom was never overwritten, so there is no shape to
            # restore afterwards. Keyframed-pin PC2 caches use a separate key
            # and are left intact: their playback handler keeps driving the
            # mesh.
            if obj is not None and obj.type in (
                    ("MESH", "CURVE") if static else ("MESH", "CURVE", "CURVES")):
                cleanup_mesh_cache(obj)

    # One walk of the file a slice answers its lookups (a lookup by name walks
    # the object list); no object is added, removed or renamed in one.
    yield from sliced(clear(), object_index)


def clear_animation_data(context, move_to_frame: bool = True):
    """:func:`clear_animation_steps` in one call."""
    drain(clear_animation_steps(context, move_to_frame))


def _iterate_dynamic_objects(scene):
    for group in iterate_active_object_groups(scene):
        if group.object_type == "STATIC":
            continue
        for assigned in group.assigned_objects:
            from .uuid_registry import resolve_assigned
            obj = resolve_assigned(assigned)
            if not obj:
                continue
            if obj.type in ("MESH", "CURVE"):
                yield obj


def _capture_object_geometry(obj):
    if obj.type == "MESH":
        # In bulk: read a vertex at a time, the copy Fetch All, Run and Resume
        # take on the click held the interface for a second at 500k vertices.
        co = numpy.empty(len(obj.data.vertices) * 3, dtype=numpy.float32)
        obj.data.vertices.foreach_get("co", co)
        return ("MESH", co)
    spline_snapshot = []
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            spline_snapshot.append(
                (
                    "BEZIER",
                    [
                        (
                            bp.co.copy(),
                            bp.handle_left.copy(),
                            bp.handle_right.copy(),
                            bp.handle_left_type,
                            bp.handle_right_type,
                        )
                        for bp in spline.bezier_points
                    ],
                )
            )
        else:
            spline_snapshot.append(("POINTS", [tuple(pt.co) for pt in spline.points]))
    return ("CURVE", spline_snapshot)


def _restore_object_geometry(obj, snapshot):
    obj_type, data = snapshot
    if obj_type == "MESH":
        count = len(obj.data.vertices) * 3
        if count != len(data):
            # The mesh changed since the capture: the vertices it still has
            # in common with it are put back.
            co = numpy.empty(count, dtype=numpy.float32)
            obj.data.vertices.foreach_get("co", co)
            common = min(count, len(data))
            co[:common] = data[:common]
            data = co
        obj.data.vertices.foreach_set("co", data)
        obj.data.update()
        return
    for spline, spline_snapshot in zip(obj.data.splines, data, strict=False):
        snapshot_type, points = spline_snapshot
        if snapshot_type == "BEZIER":
            write_points(spline.bezier_points, "co", [p[0] for p in points])
            write_points(spline.bezier_points, "handle_left", [p[1] for p in points])
            write_points(spline.bezier_points, "handle_right", [p[2] for p in points])
            set_handle_types(spline, [p[3:] for p in points])
        else:
            write_points(spline.points, "co", points)
            if points and len(spline.points):
                # A bulk write tells nobody.
                spline.points[0].co = points[0]


# Mesh ID-property that records "the current shape in
# ``vertices[i].co`` is the preserved frame-1 anchor". Written by
# ``_insert_frame_one_keys`` and read by ``_has_frame_one_geometry_keys``.
# Keying every pinned vertex's ``vertices[N].co`` here instead would
# fan out to hundreds of per-axis fcurves across several meshes and
# tip Blender 5.x's parallel animation evaluator into heap corruption
# on the next ``frame_set``. The pose already lives in the mesh's
# vertex buffer, so a single bool property carries the same signal
# with zero per-frame evaluator load.
_FRAME_ONE_MARKER = "_pcs_frame_one_preserved"


def _insert_frame_one_keys(obj, context):
    if obj.type == "MESH":
        # The pose was just placed into ``vertices[i].co`` by
        # ``_restore_object_geometry``; setting the marker tells
        # ``_has_frame_one_geometry_keys`` not to re-snapshot on the
        # next ``prepare_animation_targets`` pass. The pin encoder
        # gates on the ``EMBEDDED_MOVE`` sentinel for fcurve reads,
        # so it sees nothing here either way.
        obj.data[_FRAME_ONE_MARKER] = True
    # Curves use PC2; no frame-1 keyframes needed.


def _has_frame_one_geometry_keys(obj):
    # Objects with a MESH_CACHE modifier are considered "ready":
    # their geometry is already driven.
    if has_mesh_cache(obj):
        return True
    if obj.type == "MESH" and obj.data.get(_FRAME_ONE_MARKER):
        return True
    return anchored_by_frame_one_key(obj)


def prepare_animation_targets(context):
    """Preserve the current visible shape as frame 1 before a Fetch All.

    Nothing is cleared here, so the shape to keep is the one the object holds:
    only a curve is written back (its handle types are restored with it). A
    mesh's vertices are already the shape, and reading every one to write it
    back to itself held the click for a second at 500k vertices; it is only
    marked as preserved.
    """
    from .uuid_registry import get_or_create_object_uuid, object_index

    with object_index():
        for obj in _iterate_dynamic_objects(context.scene):
            if not get_or_create_object_uuid(obj) or _has_frame_one_geometry_keys(obj):
                continue
            if obj.type != "MESH":
                _restore_object_geometry(obj, _capture_object_geometry(obj))
            _insert_frame_one_keys(obj, context)


def capture_animation_targets(context) -> dict:
    """The current visible shape of every dynamic object, by uuid: the first
    half of :func:`prepare_animation_targets`, for a caller that clears the
    animation later (a Run, once the server takes it up)."""
    from .uuid_registry import get_or_create_object_uuid, object_index

    snapshots = {}
    with object_index():
        for obj in _iterate_dynamic_objects(context.scene):
            uid = get_or_create_object_uuid(obj)
            if uid:
                snapshots[uid] = _capture_object_geometry(obj)
    return snapshots


def apply_animation_targets(context, snapshots: dict, *, clear_existing: bool):
    """The second half of :func:`prepare_animation_targets`: clear the
    animation (``clear_existing``) and key the shapes ``snapshots`` holds
    (:func:`capture_animation_targets`) as frame 1."""
    from .uuid_registry import get_or_create_object_uuid, object_index

    scene = context.scene
    if clear_existing:
        clear_animation_data(context, move_to_frame=False)
    with object_index():
        for obj in _iterate_dynamic_objects(scene):
            uid = get_or_create_object_uuid(obj)
            if not uid:
                continue
            snapshot = snapshots.get(uid)
            if snapshot is None:
                continue
            if clear_existing or not _has_frame_one_geometry_keys(obj):
                _restore_object_geometry(obj, snapshot)
                _insert_frame_one_keys(obj, context)
