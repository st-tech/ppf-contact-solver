# File: bake_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import os
import struct
import time

import bpy  # pyright: ignore
import numpy  # pyright: ignore

from bpy.types import Operator  # pyright: ignore
from ...i18n.text import iface_, join

from ...core import stepped
from ...core.op_reports import told
from ...core.client import communicator as com
from ...core.client import upload_mismatch
from ...core.stepped_op import NAVIGATION, SteppedOperator, history_moves
from ...core.derived import is_server_busy_from_response as is_running
from ...core.curve_rod import (
    free_handles,
    get_curve_cv_count,
    set_handle_types,
    write_points,
)
from ...core.linked_data import (
    linked_action_refusal,
    linked_data_refusal,
    shared_data_refusal,
)
from ...core.pc2 import (
    FRAME_VERTEX_SIZE,
    MODIFIER_NAME,
    PC2_FRAMECOUNT_OFFSET,
    PC2_HEADER,
    PC2_HEADER_SIZE,
    PC2_NVERTS_OFFSET,
    _curve_cache,
    cleanup_mesh_cache,
    current_cache_path,
    get_pc2_path,
    has_mesh_cache,
    load_curve_cache,
    modifiers_above_cache,
    object_pc2_key,
    object_pc2_key_readonly,
    read_pc2_frame,
    read_pc2_frame_count,
    read_pc2_n_verts,
    refresh_curves_at_current_frame,
    solve_kept_elsewhere,
)
from ...core.utils import (
    attach_modal,
    get_id_fcurves,
    id_fcurve_bags,
    redraw_all_areas,
    remove_id_fcurves,
    set_linear_curves_steps,
    set_linear_interpolation_steps,
)
from ...models.collection_utils import safe_update_index
from ...models.refined_mesh import make_final
from ..state import iterate_active_object_groups
from . import job_scene
from .job_outcomes import (
    BAKE,
    clear_outcome,
    last_outcomes,
    record_canceled,
    report_outcome,
)
from .utils import (
    dialog_target_changed,
    cleanup_group_references_for_object,
    cleanup_group_references_for_objects,
    get_group_from_index,
    reset_object_display,
    unregister_classes,
)
from ...core.availability import refuse_when_unavailable


# ---------------------------------------------------------------------------
# Job state (module-level singleton — read by UI panels, written by modal ops)
# ---------------------------------------------------------------------------

_bake_job: dict = {
    "active": False,
    "aborted": False,
    "undone": False,       # the abort was an undo's, not the user's
    "kind": "",            # "single" (per-object) or "all"
    "objects": [],         # list of per-object entry dicts
    "object_cursor": 0,    # index into objects of the in-flight entry
    "total_frames_processed": 0,
    "total_frames": 0,
    "status": "",
    "cleanup_failures": [],  # "name: error" of entries finalize could not clean
    "error": "",           # why the job stopped itself, when it did
    "scene_uid": 0,        # session_uid of the scene the bake started on
    "prepare": None,       # stepped.Runner of the queue build, from a button
    "finalize": None,      # stepped.Runner of the finalize, once keyframed
    "history": 0,          # history_moves() when the finalize began
}


def _reset_job() -> None:
    _bake_job.update({
        "active": False,
        "aborted": False,
        "undone": False,
        "kind": "",
        "objects": [],
        "object_cursor": 0,
        "total_frames_processed": 0,
        "total_frames": 0,
        "status": "",
        "cleanup_failures": [],
        "error": "",
        "scene_uid": 0,
        "prepare": None,
        "finalize": None,
        "history": 0,
    })


def interrupt_bake_for_undo() -> None:
    """An undo or redo takes back shape keys the running bake has made, so
    the bake cannot go on to delete the caches they were made from."""
    # A bake that already stopped itself keeps its own reason (the group it
    # left, say): the undo did not stop it.
    if _bake_job["active"] and not _bake_job["aborted"]:
        _bake_job["aborted"] = True
        _bake_job["undone"] = True


def is_bake_running() -> bool:
    """True while a modal Bake Animation job is still processing frames."""
    return bool(_bake_job.get("active"))


def is_bake_finalizing() -> bool:
    """True while a bake whose frames are all keyed removes the caches."""
    return _bake_job["finalize"] is not None


def bake_progress_snapshot() -> tuple[int, int, str, int]:
    """(done_frames, total_frames, status_line, object_count) for the UI."""
    return (
        int(_bake_job.get("total_frames_processed", 0)),
        int(_bake_job.get("total_frames", 0)),
        str(_bake_job.get("status", "")),
        len(_bake_job.get("objects", [])),
    )


# ---------------------------------------------------------------------------
# Bakeability detection
# ---------------------------------------------------------------------------


def _is_bakeable(obj) -> bool:
    """True when *obj* has PC2 simulation animation that can be baked."""
    return obj is not None and obj.type in ("MESH", "CURVE") and has_mesh_cache(obj)


def _hair_curves_left_on_cache(context, group_index: int | None = None) -> list:
    """Names of the Hair Curves objects in scope that carry a solve.

    A bake turns a solve into keyframes Blender plays without the add-on: shape
    keys on a mesh, control-point keys on a curve. Hair Curves points take
    neither, so a bake has nothing to turn their solve into, and they stay on
    the solver cache. The operators name them rather than pass over them.

    The scope is the one ``_build_queue`` takes: the selected object of one
    group, or every object of every active group.
    """
    from ...core.uuid_registry import object_index, resolve_assigned

    def carries_solve(assigned):
        obj = resolve_assigned(assigned)
        return obj is not None and obj.type == "CURVES" and has_mesh_cache(obj)

    if group_index is not None:
        group = get_group_from_index(context.scene, group_index)
        if group is None:
            return []
        idx = group.assigned_objects_index
        if not (0 <= idx < len(group.assigned_objects)):
            return []
        assigned = group.assigned_objects[idx]
        return [assigned.name] if carries_solve(assigned) else []
    with object_index():
        return [
            assigned.name
            for group in iterate_active_object_groups(context.scene)
            for assigned in group.assigned_objects
            if carries_solve(assigned)
        ]


def _report_hair_curves_left_on_cache(operator, names) -> None:
    """Tell the artist which Hair Curves objects a bake of everything left."""
    if not names:
        return
    # [feature] msg:_report_hair_curves_left_on_cache.hair_curves_object_s_were_not
    told(operator).report(
        {"WARNING"},
        iface_(
            "{count} Hair Curves object(s) were not baked and keep their "
            "solver cache: {names}"
        ).format(count=len(names), names=", ".join(names)),
    )


def _hair_curves_cannot_bake(name) -> str:
    """The refusal for a bake asked of one Hair Curves object by name."""
    return iface_(
        "'{name}' is a Hair Curves object and cannot be baked: Blender keeps "
        "no keyframes for hair points. Its animation stays on the solver cache."
    ).format(name=name)


def _has_animated_objects(context) -> bool:
    """Poll helper: True when at least one dynamic object has animation.

    Runs on every panel redraw. After the live server-state guards it uses
    the stateless ``scene_has_solver_cache`` scan, which reports a
    ContactSolverCache (or an in-memory curve cache) only on objects assigned
    to an active group -- the same objects the bake below walks, so a stray
    modifier on an unassigned copy neither enables nor disables the button.
    Recomputed every call, so it never goes stale.
    """
    if _solver_active():
        return False
    from ...core.pc2 import scene_has_solver_cache
    return scene_has_solver_cache(context.scene)


def unfetched_frame_count(scene) -> int:
    """How many of the finished run's frames are not fetched yet, the count
    the Solver panel warns about; 0 while a run is going, on a scene of another
    project (``core.pc2.answer_counts_for_record``), and on one with no object
    in any group, which Fetch All has nothing to write to."""
    from ...core.client import no_object_in_a_group
    from ...core.pc2 import answer_counts_for_record
    from ...models.groups import get_addon_data

    state = get_addon_data(scene).state
    # Frames of another upload than this file's are not this scene's to
    # fetch, so none of them is missing from it.
    if not answer_counts_for_record(state) or upload_mismatch(state):
        return 0
    if no_object_in_a_group(scene):
        return 0
    response = com.info.response
    remote_frames = int(response.get("frame", 0)) if response else 0
    if remote_frames <= 0 or is_running(response):
        return 0
    fetched = state.convert_fetched_frames_to_list()
    return max(0, remote_frames - len(fetched))


def offline_unfetched_frame_count(scene) -> int:
    """How many frames the server had solved of this file's upload that were
    never fetched, while no server answers to say; 0 with one up, whose answer
    :func:`unfetched_frame_count` reads."""
    from ...core import solved_frames
    from ...core.client import no_object_in_a_group
    from ...models.groups import get_addon_data

    if com.is_connected() and com.is_server_running():
        return 0
    if no_object_in_a_group(scene):
        return 0
    state = get_addon_data(scene).state
    record = state.sent_upload()
    if not record:
        return 0
    solved = solved_frames.last(
        record["project"], record["data"], record["param"])
    return max(0, solved - len(state.convert_fetched_frames_to_list()))


def warn_offline_unfetched_frames(op, context) -> None:
    """Say on *op* that it goes on without frames that were never fetched.
    Not a refusal: with no server there is nothing to fetch them with."""
    count = offline_unfetched_frame_count(context.scene)
    if count:
        # [feature] msg:warn_offline_unfetched_frames.solved_frames_never_fetched_they_are
        told(op).report({"WARNING"}, iface_(
            "Solved frames never fetched: {count}. They are not in this "
            "animation. Start the server and press \"Fetch All Animation\"."
        ).format(count=count))


def bake_removed_modifiers(context) -> dict:
    """``{object name: [modifier names]}`` that baking every group would
    delete, the list the bake dialog shows before it runs."""
    from ...core.uuid_registry import object_index, resolve_assigned

    with object_index():
        objects = [
            resolve_assigned(assigned)
            for group in iterate_active_object_groups(context.scene)
            for assigned in group.assigned_objects
        ]
    return dict(_removable_modifiers_for_objs(
        [obj for obj in objects if obj is not None and obj.type == "MESH"]))


def _has_unfetched_frames(scene) -> bool:
    """True when the connected run produced animation frames that have
    not been fetched into local PC2 yet. Baking now would commit an
    incomplete animation, so the Bake Animation operators refuse and
    ask the user to fetch first. Mirrors the render-time and panel
    warnings (see ``warn_missing_frames_on_render`` in ``core/pc2.py``).
    """
    return unfetched_frame_count(scene) > 0


def _refuse_unfetched_frames(op, context) -> bool:
    """Report on *op* and return True when the run has frames not fetched yet,
    which the Bake Animation operators must not commit."""
    if _has_unfetched_frames(context.scene):
        # [feature] msg:_refuse_unfetched_frames.unfetched_animation_frames_exist_fetch_all
        op.report(
            {"ERROR"},
            iface_(
                "Unfetched animation frames exist. "
                "Fetch all animation frames first."
            ),
        )
        return True
    warn_offline_unfetched_frames(op, context)
    return False


# ---------------------------------------------------------------------------
# Curve pose capture/apply (Bake Single Frame path)
# ---------------------------------------------------------------------------


def _capture_curve_pose(curve_data):
    """Snapshot current CV positions for a CURVE's data-block."""
    snapshot = []
    for spline in curve_data.splines:
        if spline.type == "BEZIER":
            snapshot.append((
                "BEZIER",
                [
                    (bp.co.copy(), bp.handle_left.copy(), bp.handle_right.copy())
                    for bp in spline.bezier_points
                ],
            ))
        else:
            snapshot.append((
                "POLY",
                [tuple(pt.co) for pt in spline.points],
            ))
    return snapshot


def _apply_curve_pose(curve_data, snapshot):
    """Write a :func:`_capture_curve_pose` result back onto *curve_data*."""
    for spline, (kind, points) in zip(curve_data.splines, snapshot):
        if kind == "BEZIER" and spline.type == "BEZIER":
            set_handle_types(spline, [("FREE", "FREE")] * len(points))
            for column, prop in enumerate(("co", "handle_left", "handle_right")):
                write_points(spline.bezier_points, prop, [p[column] for p in points])
            curve_data.update_tag()
        elif kind == "POLY" and spline.type != "BEZIER":
            for pt, co in zip(spline.points, points):
                pt.co[0] = co[0]
                pt.co[1] = co[1]
                pt.co[2] = co[2]


# ---------------------------------------------------------------------------
# Pre-bake snapshots for safe abort
# ---------------------------------------------------------------------------


def _snapshot_fcurves(obj) -> set:
    """Set of ``(data_path, array_index)`` for fcurves that exist on
    ``obj.data`` before the bake — used to discriminate newly-inserted
    fcurves during abort. Read from the slot that animates ``obj.data``: an
    action shared with another data-block holds that one's curves under its
    own slot."""
    return {(fc.data_path, fc.array_index) for fc in get_id_fcurves(obj.data)}


def _snapshot_animation(id_block) -> tuple:
    """``(had animation data, its action, its slot, the action's slots)`` of
    *id_block* before a bake, for :func:`_drop_created_action`."""
    ad = getattr(id_block, "animation_data", None)
    action = None if ad is None else ad.action
    return (
        ad is not None, action,
        None if action is None else ad.action_slot,
        None if action is None else {slot.handle for slot in action.slots},
    )


def _drop_created_action(id_block, before) -> None:
    """Take back the action and animation data a bake gave *id_block*, which
    removing its curves leaves behind, empty, in the file."""
    had_data, action, slot, slots = before
    ad = getattr(id_block, "animation_data", None)
    if ad is None:
        return
    if action is not None:
        # An action with no slot assigned was given one for the bake's keys.
        if slot is None and ad.action == action and ad.action_slot is not None:
            made_slot = ad.action_slot
            ad.action_slot = None
            if made_slot.handle not in slots:
                action.slots.remove(made_slot)
        return
    made = ad.action
    if had_data:
        ad.action = None
    else:
        id_block.animation_data_clear()
    if made is not None and made.users == 0:
        bpy.data.actions.remove(made)


# What a keyframe holds, in the order it is put back: the handle types before
# the handles, which an automatic type would otherwise recompute.
_KEY_FIELDS = ("interpolation", "easing", "type", "back", "amplitude",
               "period", "handle_left_type", "handle_right_type", "co",
               "handle_left", "handle_right")


def _snapshot_keys(fcurve) -> list:
    """Every key of *fcurve*, as :func:`_restore_keys` takes them."""
    def plain(value):
        return value if isinstance(value, (str, float)) else tuple(value)

    return [tuple(plain(getattr(kp, name)) for name in _KEY_FIELDS)
            for kp in fcurve.keyframe_points]


def _restore_keys(fcurve, keys) -> None:
    points = fcurve.keyframe_points
    points.clear()
    points.add(len(keys))
    for kp, values in zip(points, keys):
        for name, value in zip(_KEY_FIELDS, values):
            setattr(kp, name, value)
    fcurve.update()


def _snapshot_bezier_handles(obj):
    """Per-spline list of ``(handle_left_type, handle_right_type)`` tuples
    for every bezier point. Non-bezier splines yield ``None``. Returns
    ``None`` when *obj* isn't a CURVE."""
    if obj.type != "CURVE":
        return None
    snapshot = []
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            snapshot.append([
                (bp.handle_left_type, bp.handle_right_type)
                for bp in spline.bezier_points
            ])
        else:
            snapshot.append(None)
    return snapshot


def _restore_bezier_handles(obj, snapshot) -> None:
    if obj.type != "CURVE" or snapshot is None:
        return
    for spline, per_spline in zip(obj.data.splines, snapshot):
        if spline.type != "BEZIER" or per_spline is None:
            continue
        # Types are restored by index, so a spline that gained or lost points
        # during the bake would have them put on other points.
        if len(spline.bezier_points) != len(per_spline):
            continue
        set_handle_types(spline, per_spline)


def _force_bezier_free(obj) -> None:
    """Pin all bezier handle types to FREE so keyframe_insert captures
    the values we write directly (AUTO handles would be recomputed)."""
    if obj.type != "CURVE":
        return
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            free_handles(spline)


# ---------------------------------------------------------------------------
# A solve that cannot be baked or exported
# ---------------------------------------------------------------------------


def cache_misfit(obj, path: str) -> str:
    """Why the solver cache at *path* cannot be read onto *obj*, or "".

    Every bake ends by deleting the cache and taking the object out of its
    group, so a solve that cannot be read onto the object is refused before
    anything changes. An export samples what Blender plays, which for such a
    cache is the unsimulated object, so it is refused too. A cache file that
    is not there, or records no frame, holds nothing to lose.
    """
    if not os.path.exists(path):
        return ""
    try:
        with open(path, "rb") as f:
            header = f.read(PC2_HEADER_SIZE)
        size = os.path.getsize(path)
    except OSError as exc:
        return iface_("its cache file cannot be read: {error}").format(error=exc)
    if len(header) < PC2_HEADER_SIZE or not header.startswith(PC2_HEADER):
        return iface_("its cache file is not a PC2 file")
    n_points = struct.unpack_from("<i", header, PC2_NVERTS_OFFSET)[0]
    n_frames = struct.unpack_from("<i", header, PC2_FRAMECOUNT_OFFSET)[0]
    if n_frames == 0:
        return ""
    count = (get_curve_cv_count(obj) if obj.type == "CURVE"
             else len(obj.data.vertices))
    if n_points != count:
        return iface_(
            "its cache holds {cached} points and the object has {count}"
        ).format(cached=n_points, count=count)
    if size < PC2_HEADER_SIZE + n_frames * n_points * FRAME_VERTEX_SIZE:
        return iface_("its cache file is cut short")
    return ""


def _cache_misfit(obj) -> str:
    """:func:`cache_misfit` of the cache a bake of *obj* reads and deletes.

    A legacy cache that cannot be renamed to its UUID name is a misfit too:
    the bake would read nothing under the new name and delete the modifier
    that plays the solve kept under the old one."""
    try:
        key = object_pc2_key(obj)
    except OSError as exc:
        return str(exc)
    elsewhere = solve_kept_elsewhere(obj)
    if elsewhere:
        # The bake reads, then deletes, the cache under the current folder,
        # which holds nothing: it would strip the modifier playing the solve.
        return iface_(
            "its solve is kept at {there}, not at {here} where a bake reads "
            "it, since the .blend was renamed or copied. Run Migrate PC2 "
            "Cache first"
        ).format(there=elsewhere, here=get_pc2_path(key))
    return cache_misfit(obj, get_pc2_path(key))


def _curve_key_refusal(queue: list) -> str:
    """Why the curves of *queue* are too big to bake, or "".

    A curve is baked as one animation curve for every coordinate of every
    control point, with one key a frame. Past :data:`_CURVE_KEY_LIMIT` keys
    the bake would use all the memory, and past :data:`_CURVE_LIMIT` curves it
    would take minutes to make them, so it is refused before anything changes.
    """
    from ...core.uuid_registry import get_object_by_uuid

    keys = 0
    curves = 0
    for entry in queue:
        if entry["obj_type"] != "CURVE" or entry.get("n_frames", 0) <= 0:
            continue
        obj = get_object_by_uuid(entry["obj_uuid"])
        if obj is not None:
            curves += curve_fcurve_count(obj)
            keys += curve_key_count(obj, entry["n_frames"])
    if keys <= _CURVE_KEY_LIMIT and curves <= _CURVE_LIMIT:
        return ""
    return iface_(
        "Cannot bake, and nothing was changed: the curves would need {curves} "
        "animation curves and {keys} keyframes, over the limits of {max_curves} "
        "and {max_keys}. Bake fewer frames, use fewer control points, or keep "
        "the animation cached and export it with Export Alembic (ABC) or Export USD."
    ).format(curves=f"{curves:,}", keys=f"{keys:,}",
             max_curves=f"{_CURVE_LIMIT:,}", max_keys=f"{_CURVE_KEY_LIMIT:,}")


def _misfit_refusal(misfits: list) -> str:
    """The refusal over ``(object name, why)`` pairs from :func:`cache_misfit`."""
    return iface_(
        "Cannot bake, and nothing was changed: {details}. Restore the object "
        "or fetch the animation again, or use Clear Local Animation to discard "
        "the solve."
    ).format(details="; ".join(f"'{name}': {why}" for name, why in misfits))


# ---------------------------------------------------------------------------
# Queue builders
# ---------------------------------------------------------------------------


def _resolve_bake_start_frame() -> int:
    """Blender frame that PC2 index 0 was displayed at, so a bake reproduces
    the timeline placement the artist was scrubbing rather than snapping the
    result back to frame 1."""
    from ...core.encoder import resolve_start_frame
    from ...models.groups import get_addon_data
    return resolve_start_frame(get_addon_data(bpy.context.scene).state)


def _make_entry(obj, group_index: int, assigned_uuid: str, assigned_name: str,
                start_frame: int):
    """Build one bake-queue entry.

    Always returns an entry when the object is :func:`_is_bakeable` — a
    stale modifier with no PC2 file still needs finalize to strip it. With no
    file, or one that records no frame, the entry has ``n_frames == 0`` so
    ``_tick_job`` skips keyframing and ``_finalize_job`` just cleans up the
    modifier + file. A cache that cannot be read onto the object is recorded
    in ``misfit``, over which the bake is refused.
    """
    from ...core.uuid_registry import get_or_create_object_uuid

    misfit = _cache_misfit(obj)
    # With the misfit recorded the bake is refused unread, so the key it
    # names needs no rename (which is what failed, when it failed).
    key = object_pc2_key_readonly(obj) if misfit else object_pc2_key(obj)
    path = get_pc2_path(key)

    entry = {
        "obj_uuid": get_or_create_object_uuid(obj),
        "obj_type": obj.type,
        "obj_name": assigned_name or obj.name,
        "key": key,
        "path": path,
        "n_frames": 0,
        "group_index": group_index,
        "assigned_uuid": assigned_uuid,
        "frames_done": 0,
        # Resolved once per bake so every frame of it keys onto the same
        # timeline placement: PC2 index f bakes onto scene frame
        # f + start_frame, matching where MESH_CACHE displayed it.
        "start_frame": start_frame,
    }

    entry["misfit"] = misfit
    pc2_n_frames = 0
    if not entry["misfit"] and os.path.exists(path):
        pc2_n_frames = read_pc2_frame_count(path)

    if obj.type == "MESH":
        sk_block = obj.data.shape_keys
        entry["pre_sk_block_existed"] = sk_block is not None
        entry["pre_animation"] = _snapshot_animation(sk_block)
        entry["pre_sk_names"] = (
            {kb.name for kb in sk_block.key_blocks} if sk_block is not None else set()
        )
        entry["added_sk_names"] = []
        entry["sk_prefix"] = "ContactSolverBake"
        if pc2_n_frames > 0:
            entry["n_verts"] = read_pc2_n_verts(path)
            entry["n_frames"] = pc2_n_frames
    else:
        entry["pre_fcurves"] = _snapshot_fcurves(obj)
        entry["pre_animation"] = _snapshot_animation(obj.data)
        entry["handle_snapshot"] = _snapshot_bezier_handles(obj)
        entry["layout"] = _curve_layout(obj)
        if pc2_n_frames > 0:
            if key not in _curve_cache:
                load_curve_cache(key)
            cache = _curve_cache.get(key)
            if cache is not None and cache.shape[0] > 0:
                entry["cache"] = cache
                entry["n_frames"] = int(cache.shape[0])
    return entry


def _picked_row(scene, group_index: int) -> str:
    """The group in slot *group_index* and its selected row, as a dialog
    records what it was opened for."""
    group = get_group_from_index(scene, group_index)
    if group is None:
        return "no group"
    idx = group.assigned_objects_index
    picked = (group.assigned_objects[idx].uuid
              if 0 <= idx < len(group.assigned_objects) else "")
    return f"{group.uuid}\n{picked}"


def _queue_members(scene, group_index: int | None) -> list:
    """``(group index, object, uuid, name)`` of every assigned MESH/CURVE in
    scope: the selected object of one group, or every object of every active
    group."""
    from ...core.uuid_registry import object_index, resolve_assigned

    if group_index is not None:
        group = get_group_from_index(scene, group_index)
        if group is None:
            return []
        idx = group.assigned_objects_index
        rows = [(group_index, group.assigned_objects[idx])] \
            if 0 <= idx < len(group.assigned_objects) else []
    else:
        from ...models.groups import get_addon_data
        from ..state import N_MAX_GROUPS
        addon_data = get_addon_data(scene)
        rows = []
        for gi in range(N_MAX_GROUPS):
            group = getattr(addon_data, f"object_group_{gi}", None)
            if group is None or not group.active:
                continue
            rows.extend((gi, assigned) for assigned in group.assigned_objects)

    members = []
    with object_index():
        for gi, assigned in rows:
            obj = resolve_assigned(assigned)
            if obj is not None and obj.type in ("MESH", "CURVE"):
                members.append((gi, obj, assigned.uuid, assigned.name))
    return members


def _queue_steps(scene, group_index: int | None):
    """Build the job entries of :func:`_queue_members`, one per step, and
    return them. The "all groups" case (``group_index is None``) queues STATIC
    colliders and fcurve-driven statics too, so finalize can purge them all
    from their groups as a terminal Bake step. Entries without a readable
    cache get ``n_frames == 0`` and skip keyframing but still reach finalize
    for modifier + group cleanup."""
    from ...core.encoder import resolve_start_frame
    from ...core.uuid_registry import get_object_by_uuid, object_index
    from ...models.groups import get_addon_data

    start_frame = resolve_start_frame(get_addon_data(scene).state)
    # Uuids, not the objects: one may be deleted between two steps.
    members = [(gi, uid, name)
               for gi, _obj, uid, name in _queue_members(scene, group_index)]
    queue: list = []

    def entries():
        for gi, uid, name in members:
            yield
            obj = get_object_by_uuid(uid)
            if obj is not None and obj.type in ("MESH", "CURVE"):
                queue.append(_make_entry(obj, gi, uid, name, start_frame))

    # One walk of the file a slice for its lookups, none held over a redraw.
    yield from stepped.sliced(entries(), object_index)
    return queue


def _build_queue(context, *, group_index: int | None = None) -> list:
    """:func:`_queue_steps` in one call."""
    return stepped.drain(_queue_steps(context.scene, group_index))


def _single_frame_pose(context, obj) -> tuple:
    """The vertex positions a single-frame bake gives mesh *obj*:
    ``(positions, "")``, or ``(None, why it cannot be baked)``.

    A solve is read from its PC2 file, at the row the timeline is on, rather
    than off the evaluated object. The evaluated object runs every modifier
    below the cache as well (a Subdivision Surface changes the vertex count,
    a Displace was baked in and then applied a second time), and it is the
    unsimulated mesh for an object disabled in viewports or with the cache
    switched off. Baking either one then deleted the solve.

    Before the Starting Frame the cache is keyed off and the object shows its
    own animation, which is evaluated, as is an object whose cache file holds
    nothing to read. The caller has refused a cache that does not fit the
    object (:func:`_cache_misfit`).
    """
    scene = context.scene
    mod = obj.modifiers.get(MODIFIER_NAME)
    path = get_pc2_path(object_pc2_key(obj))
    n_verts = len(obj.data.vertices)
    n_frames = read_pc2_frame_count(path) if os.path.exists(path) else 0
    solved = n_frames > 0
    lead_in = False
    if solved:
        keys = obj.data.shape_keys
        if keys is not None and len(keys.key_blocks) > 1:
            return None, _shape_key_refusal(
                [_shape_key_blocker(obj.name, keys)])
        start = mod.frame_start if mod is not None else _resolve_bake_start_frame()
        lead_in = start > 1 and scene.frame_current < start
        if not lead_in:
            at = min(max(scene.frame_current_final - start, 0.0), n_frames - 1.0)
            row = int(at)
            positions = read_pc2_frame(path, row, n_verts)
            if at > row:
                after = read_pc2_frame(path, row + 1, n_verts)
                positions += (after - positions) * (at - row)
            return numpy.ascontiguousarray(positions, dtype=numpy.float32), ""

    below = []
    if mod is not None:
        below = list(obj.modifiers)[obj.modifiers.find(MODIFIER_NAME) + 1:]
    shown = [(m, m.show_viewport) for m in below]
    try:
        for m, _ in shown:
            m.show_viewport = False
        eval_obj = obj.evaluated_get(context.evaluated_depsgraph_get())
        if lead_in and not eval_obj.is_evaluated:
            return None, iface_(
                "'{name}' is disabled in viewports, so its pose before the "
                "Starting Frame cannot be read. Enable it first."
            ).format(name=obj.name)
        vertices = eval_obj.data.vertices
        if len(vertices) != n_verts:
            return None, iface_(
                "'{name}' evaluates to {shown} vertices where its mesh has "
                "{count}, so its pose cannot be baked onto it."
            ).format(name=obj.name, shown=len(vertices), count=n_verts)
        positions = numpy.empty(n_verts * 3, dtype=numpy.float32)
        vertices.foreach_get("co", positions)
    finally:
        for m, visible in shown:
            m.show_viewport = visible
    return positions.reshape(n_verts, 3), ""


def _write_pose(obj, positions) -> None:
    """Make *positions* the mesh's own. A shape key block shows its Basis, not
    the vertices written to the mesh, so the Basis takes them too."""
    flat = positions.ravel()
    keys = obj.data.shape_keys
    if keys is not None:
        keys.reference_key.data.foreach_set("co", flat)
    obj.data.vertices.foreach_set("co", flat)
    obj.data.update()


# ---------------------------------------------------------------------------
# Pre-bake validation
# ---------------------------------------------------------------------------


def _edited(objs) -> list[str]:
    """Names of the objects in Edit Mode, or sharing data edited there.

    What is written into such data is discarded when Edit Mode is left, and a
    bake deletes the solve it wrote from.
    """
    return [
        obj.name for obj in objs
        if obj is not None and obj.data is not None
        and (obj.mode == "EDIT" or getattr(obj.data, "is_editmode", False))
    ]


def _edit_mode_refusal(objs) -> str:
    names = _edited(objs)
    if not names:
        return ""
    return iface_(
        "Leave Edit Mode of {names} before baking: what a bake writes into it "
        "is lost"
    ).format(names=", ".join(names))


def _waiting_on_edit_mode() -> str:
    """What a running bake waits for, or "": it writes nothing while an object
    it writes into is in Edit Mode."""
    from ...core.uuid_registry import get_object_by_uuid
    names = _edited([
        get_object_by_uuid(entry["obj_uuid"])
        for entry in _bake_job["objects"] if entry["n_frames"] > 0
    ])
    if not names:
        return ""
    return iface_("Leave Edit Mode of {names} to continue the bake").format(
        names=", ".join(names))


def _shape_key_blocker(name: str, keys) -> str:
    """One object's line in the refusal over its non-Basis shape keys."""
    # Index 0 is always the Basis (reference_key) in Blender.
    extras = [kb.name for kb in list(keys.key_blocks)[1:]]
    preview = ", ".join(extras[:3])
    if len(extras) > 3:
        preview = join("", [
            preview, iface_(" (+{count} more)").format(count=len(extras) - 3)])
    return f"{name} [{preview}]"


def _shape_key_refusal(blockers: list) -> str:
    return iface_(
        "Remove all shape keys except Basis before baking — "
        "conflicts on: {conflicts}"
    ).format(conflicts="; ".join(blockers))


def _check_mesh_shape_keys(queue: list) -> list[str]:
    """Return blocker lines for MESH entries that already carry non-Basis
    shape keys. Baking absolute poses into additional shape keys would
    double-blend with the user's existing keys, so refuse and ask them
    to remove extras manually."""
    from ...core.uuid_registry import get_object_by_uuid, object_index
    blockers: list[str] = []
    with object_index():
        objects = [get_object_by_uuid(entry["obj_uuid"]) for entry in queue]
    for entry, obj in zip(queue, objects):
        if entry["obj_type"] != "MESH":
            continue
        # Entries with n_frames == 0 only need a modifier sweep — we
        # aren't adding shape keys for them, so existing non-Basis keys
        # can't double-blend against anything.
        if entry.get("n_frames", 0) <= 0:
            continue
        if obj is None:
            continue
        sk_block = obj.data.shape_keys
        if sk_block is None:
            continue
        if len(sk_block.key_blocks) > 1:
            blockers.append(_shape_key_blocker(entry["obj_name"], sk_block))
    return blockers


# ---------------------------------------------------------------------------
# Job lifecycle: start, tick, finalize, abort
# ---------------------------------------------------------------------------


def _solver_active() -> bool:
    """True while a run (started or asked for), a fetch or a server operation
    is changing what a bake would read."""
    from ..solver import starting_refusal

    return bool(com.busy() or com.frames_arriving()
                or is_running(com.info.response)
                or starting_refusal())


def _bake_refusal() -> str:
    """Why no bake can start now, or "". Shared by every bake button's poll,
    per object or for all, and by ``_start_job``."""
    from .static_deform_ops import capture_refusal
    from ..solver import solver_writes_refusal
    from ...nodes import passes
    # ``solver_writes_refusal`` already names every state ``_solver_active``
    # tests (busy, frames arriving, a run or build, a start in flight).
    # A bake between two passes takes the cloth out of its group under them.
    return passes.step_refusal() or capture_refusal("BAKE") or solver_writes_refusal()


def _bake_poll_refused(cls) -> bool:
    """True (with the reason set as the greyed button's tooltip) when a bake
    operator's poll must fail because ``_start_job`` would refuse."""
    refusal = _bake_refusal()
    if refusal:
        cls.poll_message_set(refusal)
        return True
    return False


def _start_job(queue: list, kind: str, *, scene=None,
               check: bool = True) -> tuple[bool, str]:
    """Make *queue* the running job's. ``check=False`` is for a job that has
    been running since its queue build began, which checked then."""
    refusal = _bake_refusal() if check else ""
    if refusal:
        return False, refusal
    if not queue:
        return False, iface_("No bakeable objects")

    from ...core.uuid_registry import get_object_by_uuid
    for entry in queue:
        # Only a curve the bake keys: the handles of one it merely takes out
        # of its group stay as they are.
        if entry["obj_type"] == "CURVE" and entry["n_frames"] > 0:
            obj = get_object_by_uuid(entry["obj_uuid"])
            if obj is not None:
                _force_bezier_free(obj)

    _bake_job.update({
        "active": True,
        "aborted": False,
        "kind": kind,
        "objects": queue,
        "object_cursor": 0,
        "total_frames_processed": 0,
        "total_frames": sum(e["n_frames"] for e in queue),
        "status": "Baking...",
        "scene_uid": (scene or bpy.context.scene).session_uid,
    })
    return True, ""


def _sk_value_fcurve(shape_keys, sk_name):
    """Find the fcurve driving ``key_blocks["<sk_name>"].value`` on the
    shape-keys action, from the slot that animates *shape_keys*, or return
    ``None``."""
    if shape_keys is None:
        return None
    target = f'key_blocks["{sk_name}"].value'
    for fc in get_id_fcurves(shape_keys):
        if fc.data_path == target:
            return fc
    return None


def _process_one_frame_mesh(entry, obj) -> None:
    """MESH: one shape key per PC2 frame. Positions via foreach_set
    (native C loop — orders of magnitude faster than per-vertex
    keyframe_insert). Value is keyed 0→1→0 with CONSTANT interpolation
    so each shape key is "on" for exactly its frame."""
    entry["touched"] = True
    f = entry["frames_done"]
    scene_frame = f + entry["start_frame"]
    n_verts = entry["n_verts"]
    # The first save of the file moves the cache out of the temporary folder
    # between two steps; the bake reads it where it went.
    entry["path"] = current_cache_path(entry["path"])
    positions = read_pc2_frame(entry["path"], f, n_verts)
    flat = numpy.ascontiguousarray(positions, dtype=numpy.float32).ravel()

    sk_name = f"{entry['sk_prefix']}_{scene_frame:05d}"
    kb = obj.shape_key_add(name=sk_name, from_mix=False)
    kb.data.foreach_set("co", flat)
    entry["added_sk_names"].append(kb.name)

    kb.value = 0.0
    kb.keyframe_insert("value", frame=scene_frame - 1)
    kb.value = 1.0
    kb.keyframe_insert("value", frame=scene_frame)
    kb.value = 0.0
    kb.keyframe_insert("value", frame=scene_frame + 1)

    fc = _sk_value_fcurve(obj.data.shape_keys, kb.name)
    if fc is not None:
        for kp in fc.keyframe_points:
            kp.interpolation = "CONSTANT"


# Keyframes a curve bake writes: a bezier point keys nine curves (co,
# handle_left and handle_right, three axes each), any other point four (co),
# one key a frame on each. A bake past this many cannot be held in memory.
_CURVE_KEY_LIMIT = 50_000_000
# Curves a bake makes (the same count a frame): Blender checks each new curve
# against all the object has, with no call that skips it, so making them takes
# time that grows with the square of their number: 100000 take 8 s and this
# many about a minute, in slices.
_CURVE_LIMIT = 250_000
# How long one call writes before it hands the event loop back.
_CURVE_SLICE_S = 0.02


def curve_fcurve_count(obj) -> int:
    """How many animation curves baking the curve *obj* makes."""
    count = 0
    for spline in obj.data.splines:
        if spline.type == "BEZIER":
            count += 9 * len(spline.bezier_points)
        else:
            count += 4 * len(spline.points)
    return count


def curve_key_count(obj, n_frames: int) -> int:
    """How many keyframes baking *n_frames* of the curve *obj* writes."""
    return curve_fcurve_count(obj) * n_frames


def _curve_points(obj) -> list:
    """``(spline index, point index, is bezier, first cache column)`` of every
    control point, in the order the cache lays them out."""
    points = []
    column = 0
    for si, spline in enumerate(obj.data.splines):
        if spline.type == "BEZIER":
            for j in range(len(spline.bezier_points)):
                points.append((si, j, True, column))
                column += 3
        else:
            for j in range(len(spline.points)):
                points.append((si, j, False, column))
                column += 1
    return points


def _curve_bag(curve_data, first_path: str):
    """The collection the baked curves go in: the one that already animates
    *curve_data*, else one made the way Blender makes it."""
    bags = id_fcurve_bags(curve_data)
    if bags:
        return bags[0]
    # A key inserted once makes the action, slot, layer and strip; the curve it
    # made is dropped, to be written again with the rest.
    curve_data.keyframe_insert(first_path, frame=0)
    bag = id_fcurve_bags(curve_data)[0]
    for fc in list(bag):
        bag.remove(fc)
    return bag


def _write_key_curve(bag, path, index, frames, values, existing,
                     overwritten) -> None:
    """One curve of keys: every frame's value of one coordinate. A curve the
    object already had gets its keys inserted over its own, which
    *overwritten* keeps as they were for an abort."""
    fc = bag.find(path, index=index) if (path, index) in existing else None
    if fc is not None:
        overwritten[(path, index)] = _snapshot_keys(fc)
        # FAST leaves the handles to the one update below: recalculating them
        # at every insert grew with the square of the frame count (0.7 s a
        # curve at 4000 frames).
        points = fc.keyframe_points
        for frame, value in zip(frames.tolist(), values.tolist()):
            points.insert(frame, value, options={"FAST"})
        fc.update()
        return
    fc = bag.new(path, index=index)
    points = fc.keyframe_points
    points.add(len(frames))
    flat = numpy.empty(2 * len(frames), dtype=numpy.float32)
    flat[0::2] = frames
    flat[1::2] = values
    points.foreach_set("co", flat)
    fc.update()


def _curve_layout(obj) -> list:
    """Each spline's type and point count: what says which control point a
    cache column belongs to."""
    return [
        (s.type, len(s.bezier_points if s.type == "BEZIER" else s.points))
        for s in obj.data.splines
    ]


def _detach_action(entry, obj) -> None:
    """Take the action the bake made for the curve *obj* off it while the keys
    are written. Assigned, every curve added rebuilds the dependency graph over
    all of them between two ticks: a bake of a 10000-point rod spent most of
    its time there and held the window for up to a second a tick.
    :func:`_attach_action` puts it back."""
    animation = obj.data.animation_data
    action = animation.action
    entry["detached"] = (action.session_uid, animation.action_slot.handle)
    # Kept from a purge of unused data while nothing holds it.
    action.use_fake_user = True
    animation.action = None


def _detached_action(entry):
    """The action :func:`_detach_action` took off, or None once it is gone:
    deleted, or replaced with its data by an undo or a file load."""
    uid = entry["detached"][0]
    return next((a for a in bpy.data.actions if a.session_uid == uid), None)


def _attach_action(entry, obj) -> None:
    """Give the curve *obj* the action :func:`_detach_action` took off it."""
    action = _detached_action(entry)
    handle = entry.pop("detached")[1]
    if action is None:
        return
    action.use_fake_user = False
    animation = obj.data.animation_data or obj.data.animation_data_create()
    # An action the artist gave the curve meanwhile stays.
    if animation.action is None:
        animation.action = action
        animation.action_slot = next(s for s in action.slots if s.handle == handle)


def _attach_actions(entries: list) -> None:
    from ...core.uuid_registry import get_object_by_uuid

    for entry in entries:
        if "detached" in entry:
            obj = get_object_by_uuid(entry["obj_uuid"])
            if obj is not None:
                _attach_action(entry, obj)


def _process_curve_slice(entry, obj) -> None:
    """CURVE: key the control points' every frame, a slice of points a call.

    Every frame of a point is written at once, one curve at a time, from the
    cache. Keying a frame at a time with ``keyframe_insert`` looked each
    curve up among all the object's, which cost the square of the point
    count: a thousand-point rod took seconds a frame, and a rod with
    thousands of points hung the window. ``frames_done`` follows the share of
    points written, so the status and the totals still run to the frame count.
    """
    # The artist can edit the curve between two slices, and the columns of
    # the cache belong to the points the bake was queued on.
    if _curve_layout(obj) != entry["layout"]:
        raise ValueError(iface_(
            "'{name}' had points or splines added or removed during the bake, "
            "so the bake was stopped and the animation caches are kept."
        ).format(name=entry["obj_name"]))
    entry["touched"] = True
    cache = entry["cache"]
    n_frames = entry["n_frames"]
    if "points" not in entry:
        entry["points"] = _curve_points(obj)
        entry["point_cursor"] = 0
        entry["frames"] = (numpy.arange(n_frames, dtype=numpy.float32)
                           + entry["start_frame"])
        first = entry["points"][0] if entry["points"] else None
        kind = "bezier_points" if first and first[2] else "points"
        # Only an action made here is taken off: the curve's own keeps
        # playing what the artist keyed on it.
        animation = obj.data.animation_data
        made = animation is None or animation.action is None
        entry["bag"] = (_curve_bag(obj.data, f"splines[{first[0]}].{kind}[0].co")
                        if first else None)
        if first and made:
            _detach_action(entry, obj)
    elif "detached" in entry and _detached_action(entry) is None:
        # Its curves went with it, and the bag still points at them.
        raise ValueError(iface_(
            "The action the bake was writing '{name}' into was deleted, so "
            "the bake was stopped and the animation caches are kept."
        ).format(name=entry["obj_name"]))
    points = entry["points"]
    bag = entry["bag"]
    frames = entry["frames"]
    existing = entry["pre_fcurves"]
    overwritten = entry.setdefault("overwritten_keys", {})
    splines = obj.data.splines
    deadline = time.perf_counter() + _CURVE_SLICE_S
    cursor = entry["point_cursor"]
    while cursor < len(points) and (cursor == entry["point_cursor"]
                                    or time.perf_counter() < deadline):
        si, j, is_bezier, column = points[cursor]
        if is_bezier:
            base = f"splines[{si}].bezier_points[{j}]"
            bp = splines[si].bezier_points[j]
            for prop, offset in (("handle_left", 0), ("co", 1), ("handle_right", 2)):
                values = cache[:, column + offset, :]
                for axis in range(3):
                    _write_key_curve(bag, f"{base}.{prop}", axis, frames,
                                     values[:, axis], existing, overwritten)
            # The point is left where the last frame put it, as a frame-by-frame
            # bake left it.
            bp.handle_left = cache[n_frames - 1, column]
            bp.co = cache[n_frames - 1, column + 1]
            bp.handle_right = cache[n_frames - 1, column + 2]
        else:
            base = f"splines[{si}].points[{j}]"
            pt = splines[si].points[j]
            w = float(pt.co[3])
            values = cache[:, column, :]
            for axis in range(3):
                _write_key_curve(bag, f"{base}.co", axis, frames,
                                 values[:, axis], existing, overwritten)
            _write_key_curve(bag, f"{base}.co", 3, frames,
                             numpy.full(n_frames, w, dtype=numpy.float32),
                             existing, overwritten)
            pt.co[0] = float(cache[n_frames - 1, column, 0])
            pt.co[1] = float(cache[n_frames - 1, column, 1])
            pt.co[2] = float(cache[n_frames - 1, column, 2])
        cursor += 1
    entry["point_cursor"] = cursor
    entry["frames_done"] = (n_frames if cursor >= len(points)
                            else n_frames * cursor // len(points))


def _process_one_frame(entry) -> bool:
    """Process one PC2 frame of *entry*'s object. Returns ``False`` if
    the object is no longer resolvable (skip it)."""
    from ...core.uuid_registry import get_object_by_uuid
    obj = get_object_by_uuid(entry["obj_uuid"])
    if obj is None:
        return False
    if entry["obj_type"] == "MESH":
        _process_one_frame_mesh(entry, obj)
        entry["frames_done"] += 1
    else:
        _process_curve_slice(entry, obj)
    return True


def left_group_refusal(entries: list) -> str:
    """Why the running bake must stop because an object it bakes has left its
    group, or "".

    The panel and the MCP tools stay live while a bake runs. Finalize takes
    each baked object out of the group slot it was queued from and deletes its
    solver cache, so an object moved to another group, or whose group was
    deleted, switched off or replaced in the slot, would be baked and stripped
    from a group the bake never read it from. The job ends with this reason
    and undoes what it wrote.
    """
    from ...models.groups import get_addon_data

    # The groups of the scene the bake started on, not the active one.
    scene = job_scene.scene_with_uid(_bake_job["scene_uid"])
    if scene is None:
        return ""
    addon_data = get_addon_data(scene)
    # Each group's members, read once: searched again for every entry, a tick
    # of a thousand-object bake spent 120 ms here.
    members: dict[int, set | None] = {}
    for entry in entries:
        index = entry["group_index"]
        if index not in members:
            group = getattr(addon_data, f"object_group_{index}", None)
            members[index] = (
                {a.uuid for a in group.assigned_objects}
                if group and group.active else None
            )
        if members[index] is None or entry["assigned_uuid"] not in members[index]:
            return iface_(
                "'{name}' is no longer in the group it was queued from, so "
                "the bake was stopped and the animation caches are kept."
            ).format(name=entry["obj_name"])
    return ""


_TICK_SECONDS = 0.04


def _tick_job(*, budget_ms: int = 40) -> bool:
    """Run work until the per-tick budget expires. Returns ``True`` if
    more frames remain after the tick, ``False`` when keyframing is
    complete (or aborted)."""
    deadline = time.perf_counter() + budget_ms / 1000.0
    objects = _bake_job["objects"]
    waiting = _waiting_on_edit_mode()
    if waiting:
        _bake_job["status"] = waiting
        return True
    refusal = left_group_refusal(objects)
    if refusal:
        _bake_job["error"] = refusal
        _bake_job["aborted"] = True
        return False
    while time.perf_counter() < deadline:
        if _bake_job["aborted"]:
            return False
        idx = _bake_job["object_cursor"]
        if idx >= len(objects):
            return False
        entry = objects[idx]
        if entry["frames_done"] >= entry["n_frames"]:
            _bake_job["object_cursor"] += 1
            continue
        _bake_job["status"] = iface_("Baking {name} [{done}/{total}]").format(
            name=entry["obj_name"],
            done=entry["frames_done"] + 1,
            total=entry["n_frames"],
        )
        before = entry["frames_done"]
        if not _process_one_frame(entry):
            _bake_job["object_cursor"] += 1
            continue
        _bake_job["total_frames_processed"] += entry["frames_done"] - before
    return _bake_job["object_cursor"] < len(_bake_job["objects"])


def _finalize_job(context) -> tuple[int, int]:
    """:func:`_finalize_steps` in one call."""
    return stepped.drain(_finalize_steps(context, stepped.Job("")))


def _finalize_steps(context, job):
    """After all keyframes are in, drop PC2 + ContactSolverCache modifier
    and remove baked objects from their groups. Returns
    ``(objects_baked, total_frames_baked)``. An object whose cleanup raises
    stays in its group and is listed in the job's ``cleanup_failures``.

    Yields before each object, and before each row it removes from a group. A
    run closed early has taken out of their groups exactly the objects it
    cleaned up, and the others keep their
    caches; one closed over data an undo or a file load replaced
    (``job.stale``) touches the groups no more."""
    from ...core.uuid_registry import get_object_by_uuid

    baked_frames = _bake_job["total_frames_processed"]
    scene_uid = _bake_job["scene_uid"]
    objects_baked = 0
    uuids_per_group: dict[int, set] = {}
    failures = _bake_job["cleanup_failures"] = []
    removed_per_group: dict[int, set] = {}
    try:
        for entry in _bake_job["objects"]:
            yield
            obj = get_object_by_uuid(entry["obj_uuid"])
            if obj is None:
                continue
            # A curve's keys are made linear before its cache is dropped, in
            # steps: a run closed between them leaves the object with its
            # cache and its place in its group, as one not reached.
            if entry["obj_type"] == "CURVE":
                try:
                    if "detached" in entry:
                        yield from set_linear_curves_steps(
                            entry["bag"])
                    else:
                        yield from set_linear_interpolation_steps(obj.data)
                except Exception as exc:  # noqa: BLE001 - the modal reports it
                    failures.append(f"{entry['obj_name']}: {exc}")
                    continue
                obj = get_object_by_uuid(entry["obj_uuid"])
                if obj is None:
                    continue
            # Always drop the ContactSolverCache modifier + PC2 file for every
            # queued entry, even if frames_done is 0 (a stale modifier with no
            # PC2 file can otherwise survive the bake). cleanup is
            # idempotent — safe if nothing is there.
            try:
                # Strip Case-3 upstream deformers (Armature, Lattice, ...)
                # before removing the cache. They fed the simulator via the
                # captured-deformation pipeline and would otherwise re-deform
                # the local-space baked shape keys at playback. No-op when
                # ContactSolverCache is at index 0, which covers dynamics,
                # Case 1 (fcurves), and Case 2 (UI ops).
                cleanup_mesh_cache(
                    obj,
                    keep_baked_pose=(entry["obj_type"] == "CURVE"),
                    strip_above=(entry["obj_type"] == "MESH"),
                )
                if entry["frames_done"] > 0:
                    make_final(obj)
                reset_object_display(obj)
            except Exception as exc:  # noqa: BLE001 - the modal reports it
                failures.append(f"{entry['obj_name']}: {exc}")
                continue
            # Always remove from the group — Bake Animation is the terminal
            # group step. Colliders and fcurve-driven statics that had nothing
            # to keyframe still get evicted so groups are empty afterwards.
            if entry["frames_done"] > 0:
                objects_baked += 1
            uuids_per_group.setdefault(
                entry["group_index"], set()).add(entry["assigned_uuid"])
        yield from _leave_groups_steps(
            scene_uid, uuids_per_group, removed_per_group)
    finally:
        # A run closed early leaves the groups here. After a whole run this
        # finds nothing left to do.
        if not job.stale:
            _attach_actions(_bake_job["objects"])
            stepped.drain(_leave_groups_steps(
                scene_uid, uuids_per_group, removed_per_group))
    return objects_baked, baked_frames


def _follow_removed_row(group, removed: int) -> None:
    """Keep the object list's selection on its row after the row *removed*
    was taken out: a removal below it moves it up one place. Called at each
    removal, so a run closed early has it right too."""
    if removed < group.assigned_objects_index:
        group.assigned_objects_index -= 1


def _leave_groups_steps(scene_uid: int, uuids_per_group: dict,
                        removed_per_group: dict):
    """Take the baked objects out of their groups and drop what named them.

    Yields before each row. Removing a row moves every row after it, which
    over a whole group is the longest part of a finalize. What has been
    removed is kept in *removed_per_group*, and a group is taken out of
    *uuids_per_group* once done, so a second call finishes what a closed one
    left."""
    from ...models.groups import get_addon_data

    # The groups of the scene the bake started on, which is not the active
    # one if the window was given another scene meanwhile. Deleted with it,
    # they hold nothing to remove from.
    scene = job_scene.scene_with_uid(scene_uid)
    if scene is None:
        return
    addon_data = get_addon_data(scene)
    for gi, uuids in list(uuids_per_group.items()):
        prop_name = f"object_group_{gi}"
        group = getattr(addon_data, prop_name, None)
        if group is None:
            del uuids_per_group[gi]
            continue
        removed = removed_per_group.setdefault(gi, set())
        i = len(group.assigned_objects) - 1
        while i >= 0:
            yield
            if group.assigned_objects[i].uuid in uuids:
                removed.add(group.assigned_objects[i].uuid)
                group.assigned_objects.remove(i)
                _follow_removed_row(group, i)
            i -= 1
        del uuids_per_group[gi]
        cleanup_group_references_for_objects(group, removed)
        group.assigned_objects_index = safe_update_index(
            group.assigned_objects_index, len(group.assigned_objects)
        )


def _baked_message(n_objs: int, n_frames: int, failures: list) -> str:
    """How a bake that ran to its end reports it."""
    message = iface_(
        "Baked {frame_count} frame(s) for {object_count} object(s)"
    ).format(frame_count=n_frames, object_count=n_objs)
    if failures:
        message = join(". ", [message, iface_(
            "The solver cache could not be cleaned up, and these "
            "objects stay in their groups: {failures}"
        ).format(failures="; ".join(failures))])
    return message


def finish_bake_finalize() -> None:
    """Run what is left of a finalize now. The add-on unregisters with the
    modal that drives it, and a finalize left there would keep the keyframes
    and the caches of the objects it had not reached."""
    runner = _bake_job["finalize"]
    if runner is None or not runner.running:
        return
    if history_moves() != _bake_job["history"]:
        runner.job.stale = True
        runner.cancel()
    else:
        done, result = runner.advance(3600.0)
        while not done:
            done, result = runner.advance(3600.0)
        failures = _bake_job["cleanup_failures"]
        last_outcomes[BAKE] = {
            "level": "ERROR" if failures else "INFO",
            "message": _baked_message(*result, failures),
        }
    _reset_job()


def _abort_job() -> None:
    """Undo whatever was written so far, leaving PC2 files, MESH_CACHE
    modifiers, and group membership intact so the pre-bake state is
    fully recoverable. For MESH: remove shape keys we added (plus Basis
    if we created the block) and their value fcurves. For CURVE: remove
    inserted per-CV fcurves, put back the keys written over and restore bezier
    handle types."""
    from ...core.uuid_registry import get_object_by_uuid
    _attach_actions(_bake_job["objects"])
    for entry in _bake_job["objects"]:
        obj = get_object_by_uuid(entry["obj_uuid"])
        if obj is None:
            continue
        if entry["obj_type"] == "MESH":
            _abort_mesh_entry(obj, entry)
        else:
            _abort_curve_entry(obj, entry)
    # A key put back is evaluated onto its point, over the solve's frame the
    # point showed: play that frame back again.
    if any(entry.get("overwritten_keys") for entry in _bake_job["objects"]):
        # The pending evaluation of the changed curves first: run after the
        # playback it would put a keyed point back on its own animation.
        bpy.context.view_layer.update()
        refresh_curves_at_current_frame()


def _abort_mesh_entry(obj, entry) -> None:
    sk_block = obj.data.shape_keys
    # An object the bake had not reached holds nothing of it: what it has that
    # it did not when queued is the user's.
    if sk_block is None or not entry.get("touched"):
        return
    keys_block = sk_block
    ad = keys_block.animation_data
    made_action = None if ad is None else ad.action
    # Remove the value-channel fcurves we added, matching by data_path
    # (per-shape-key, so we know exactly which to strip).
    added_paths = {
        f'key_blocks["{name}"].value' for name in entry.get("added_sk_names", [])
    }
    # Only from the slot that animates this shape-key block: an action shared
    # with another one holds its curves, of the same names, under its own slot.
    remove_id_fcurves(sk_block, lambda fc: fc.data_path in added_paths)
    # Remove the shape keys themselves. Non-Basis first so Basis can be
    # removed cleanly afterwards if we were the ones who created it.
    for name in list(entry.get("added_sk_names", [])):
        kb = sk_block.key_blocks.get(name)
        if kb is not None:
            obj.shape_key_remove(kb)
    if not entry.get("pre_sk_block_existed", False) and obj.data.shape_keys is not None:
        remaining = [kb for kb in obj.data.shape_keys.key_blocks]
        for kb in remaining:
            obj.shape_key_remove(kb)
    before = entry.get("pre_animation")
    if before is None:
        return
    if before[1] is not None:
        if obj.data.shape_keys is not None:
            _drop_created_action(obj.data.shape_keys, before)
        return
    if obj.data.shape_keys is not None:
        _drop_created_action(obj.data.shape_keys, before)
    elif made_action is not None and made_action.users == 0:
        # The block went with its last key, leaving its action unused.
        bpy.data.actions.remove(made_action)


def _abort_curve_entry(obj, entry) -> None:
    _restore_bezier_handles(obj, entry.get("handle_snapshot"))
    if not entry.get("touched"):
        return
    pre = entry["pre_fcurves"]
    # Only from the slot that animates this curve's data: an action shared
    # with another data-block holds that one's curves under its own slot,
    # and none of them were in the snapshot.
    remove_id_fcurves(
        obj.data, lambda fc: (fc.data_path, fc.array_index) not in pre)
    # An undo already took the baked keys back, to a state that may be older
    # than the one kept here: writing these over it would redo what it undid.
    overwritten = None if _bake_job.get("undone") else entry.get("overwritten_keys")
    if overwritten:
        for fc in get_id_fcurves(obj.data):
            keys = overwritten.get((fc.data_path, fc.array_index))
            if keys is not None:
                _restore_keys(fc, keys)
    before = entry.get("pre_animation")
    if before is not None:
        _drop_created_action(obj.data, before)


# ---------------------------------------------------------------------------
# Bake-confirm dialog: list the deforming modifiers bake will strip
# ---------------------------------------------------------------------------


def _removable_modifiers_for_objs(objs) -> list:
    """For each object that has at least one modifier above
    ContactSolverCache in its stack, return ``(obj_name, [mod_names])``
    in stack order. Objects with no upstream modifiers (or no
    ContactSolverCache, or non-MESH) are skipped. The bake-confirm
    dialog renders this list so the user sees which modifiers the
    finalize step will delete (so PC2 isn't re-deformed at playback)
    before clicking OK."""
    result = []
    for obj in objs:
        if obj is None:
            continue
        mods = modifiers_above_cache(obj)
        if mods:
            result.append((obj.name, mods))
    return result


def _draw_offline_unfetched(layout, scene) -> None:
    """The line a Bake Animation dialog shows where no server answers and
    solved frames were never fetched."""
    count = offline_unfetched_frame_count(scene)
    if count:
        layout.label(
            text=iface_("Solved frames never fetched: {count}").format(count=count),
            icon="ERROR",
        )


def _draw_bake_dialog(layout, prompt: str, removable: list) -> None:
    """Render the shared bake-confirm dialog body."""
    layout.label(text=prompt, icon="QUESTION")
    if removable:
        layout.separator()
        box = layout.box()
        box.label(
            text="These deforming modifiers will also be removed:",
            icon="ERROR",
        )
        for obj_name, mod_names in removable:
            box.label(text=obj_name, icon="OBJECT_DATA")
            for mod_name in mod_names:
                box.label(text="     " + mod_name, icon="MODIFIER")
        box.separator()
        # [feature] hint:_draw_bake_dialog.they_fed_the_captured_deformation_cache
        box.label(
            text="They fed the captured-deformation cache; leaving them in",
        )
        # [feature] hint:_draw_bake_dialog.would_re_deform_the_baked_shape
        box.label(
            text="would re-deform the baked shape keys at playback.",
        )


# ---------------------------------------------------------------------------
# Modal operator mixin (shared between per-object and all-object bakes)
# ---------------------------------------------------------------------------


class _HeldReport:
    """Stands in for the operator while a button's job prepares: keeps the
    refusal, for the job to end with."""

    refusal = ""

    def report(self, _level, message):
        self.refusal = message


class _ModalBakeBase:
    """Shared modal loop. Subclasses provide ``_kind`` and, for one group,
    ``_group_scope``; everything else here is reused."""

    _kind = ""
    #: Set by ``invoke``: a button (or its dialog) rather than a script.
    _from_ui = False

    def _group_scope(self) -> int | None:
        """The group whose selected object is baked, or None for all."""
        return None

    def _dialog_moved(self, scene) -> bool:
        """Whether the confirm dialog's object is no longer the one the bake
        would take, reporting it. A bake of everything names none."""
        return False

    def _prepare_steps(self, context, scene, reporter):
        """Build the queue and check all of it can be baked, writing nothing.
        Returns the queue, or None after telling *reporter* why not."""
        queue = yield from _queue_steps(scene, self._group_scope())
        if self._kind == "single":
            # A bake removes the object from its group, so one that carries
            # no solve is refused rather than evicted with nothing baked.
            from ...core.uuid_registry import get_object_by_uuid
            for entry in queue:
                if not _is_bakeable(get_object_by_uuid(entry["obj_uuid"])):
                    # [feature] msg:_ModalBakeBase.no_animation_data_on
                    told(reporter).report({"WARNING"}, iface_("No animation data on '{name}'").format(name=entry["obj_name"]))
                    return None
        misfits = [(e["obj_name"], e["misfit"]) for e in queue if e["misfit"]]
        if misfits:
            told(reporter).report({"ERROR"}, _misfit_refusal(misfits))
            return None
        # Before anything is baked: an entry with frames writes into the
        # object's data, and finishing it deletes the solve cache.
        from ...core.uuid_registry import get_object_by_uuid, object_index
        with object_index():
            written = [
                obj for obj in (
                    get_object_by_uuid(entry["obj_uuid"])
                    for entry in queue if entry.get("n_frames", 0) > 0
                ) if obj is not None
            ]
        linked = (_edit_mode_refusal(written) or linked_data_refusal(written)
                  or shared_data_refusal(written) or linked_action_refusal(written))
        if linked:
            told(reporter).report({"ERROR"}, linked)
            return None
        blockers = _check_mesh_shape_keys(queue)
        if blockers:
            told(reporter).report({"ERROR"}, _shape_key_refusal(blockers))
            return None
        too_many = _curve_key_refusal(queue)
        if too_many:
            told(reporter).report({"ERROR"}, too_many)
            return None
        return queue

    def _start(self, queue, reporter, **kwargs) -> bool:
        ok, err = _start_job(queue, kind=self._kind, **kwargs)
        if not ok:
            told(reporter).report({"WARNING"}, err)
            # With nothing but hair carrying a solve there is no job to
            # start, and the hair is the reason.
            _report_hair_curves_left_on_cache(self, self._hair_left)
            return False
        clear_outcome(BAKE)
        return True

    def execute(self, context):
        # Checked here as well as in invoke(): the MCP tools and the scripting
        # API run the operator without its dialog, so invoke() never runs.
        if _refuse_unfetched_frames(self, context):
            return {"CANCELLED"}
        if self._dialog_moved(context.scene):
            return {"CANCELLED"}
        group_index = self._group_scope()
        self._hair_left = _hair_curves_left_on_cache(context, group_index)
        if self._kind == "single" and self._hair_left:
            self.report({"ERROR"}, _hair_curves_cannot_bake(self._hair_left[0]))
            return {"CANCELLED"}
        # From a button the queue is built in the job's own ticks. A script or
        # an MCP call gets the refusals in this call, so it is built here.
        sliced = (self._from_ui and not bpy.app.background
                  and context.window is not None)
        # The button has returned before its job prepares, so a refusal there
        # is how the job ends.
        reporter = self._held = _HeldReport() if sliced else self
        prepare = self._prepare_steps(context, context.scene, reporter)
        if sliced:
            refusal = _bake_refusal()
            if refusal:
                told(self).report({"WARNING"}, refusal)
                return {"CANCELLED"}
            # A job from here on: a client watching it must not read the
            # last bake's ending as this one's.
            clear_outcome(BAKE)
            _bake_job.update({
                "active": True,
                "kind": self._kind,
                "status": "Baking...",
                "prepare": stepped.Runner(prepare, stepped.Job("")),
                "scene_uid": context.scene.session_uid,
            })
        else:
            queue = stepped.drain(prepare)
            if queue is None or not self._start(queue, self):
                return {"CANCELLED"}
        try:
            self._timer = attach_modal(self, context, 0.01)
        except BaseException:
            # No modal exists to end the job: left active it greyed every
            # action out until the add-on was reloaded.
            _reset_job()
            raise
        redraw_all_areas(context)
        return {"RUNNING_MODAL"}

    #: ``_timer.time_duration`` at the last tick.
    _fired = 0.0
    #: Set while the finalize runs, so that an MCP call does not edit under it
    #: (``mcp.undo_steps.user_operator_running``).
    holds_input = False

    def modal(self, context, event):
        if event.type != "TIMER":
            # A finalize takes each object out of its group as it goes, so
            # nothing may be edited under it. It cannot be canceled, as it
            # could not when it was one call.
            if (_bake_job["finalize"] is not None
                    and event.type not in NAVIGATION
                    and not event.type.startswith("TIMER")):
                return {"RUNNING_MODAL"}
            return {"PASS_THROUGH"}
        # A TIMER event of another timer of the window is not this job's: a
        # tick on it would run a second slice before the window is redrawn.
        timer = getattr(self, "_timer", None)
        if timer is not None:
            if timer.time_duration == self._fired:
                return {"PASS_THROUGH"}
            self._fired = timer.time_duration
        # Blender drops a modal that raised without calling cancel(), so the
        # job flag would stay set and grey every action out. Whatever a tick
        # raises, the abort of an earlier stop and the finalize included,
        # ends the job. Nothing is undone here: a finalize that raised has
        # already removed the caches of the objects it finished, and
        # undoing the keyframes of those would lose the bake.
        try:
            return self._modal_tick(context)
        except Exception as exc:  # noqa: BLE001 - must end the job
            try:
                self._teardown(context)
            finally:
                redraw_all_areas(context)
                report_outcome(
                    self, BAKE, "ERROR",
                    iface_("Bake failed: {error}").format(error=exc))
            return {"CANCELLED"}

    def _modal_tick(self, context):
        if _bake_job["finalize"] is not None:
            return self._finalize_tick(context)
        if _bake_job["aborted"]:
            undone = _bake_job.get("undone", False)
            error = _bake_job.get("error", "")
            # Taking back the keys of a mesh in Edit Mode is discarded with the
            # other writes, so an abort waits too.
            if not undone and (waiting := _waiting_on_edit_mode()):
                _bake_job["status"] = waiting
                redraw_all_areas(context)
                return {"RUNNING_MODAL"}
            # The job ends whatever the undo of the entries raises (after an
            # undo their shape keys or fcurves can be gone): Blender drops a
            # modal that raises without calling cancel(), and the job flag
            # would stay set.
            try:
                _abort_job()
            finally:
                self._teardown(context)
            redraw_all_areas(context)
            if undone:
                report_outcome(self, BAKE, "ERROR", iface_(
                    "Bake stopped by undo; the animation caches are kept"))
            elif error:
                report_outcome(self, BAKE, "ERROR", error)
            else:
                report_outcome(self, BAKE, "INFO", iface_("Bake aborted"))
            return {"CANCELLED"}
        if _bake_job["prepare"] is not None:
            return self._prepare_tick(context)
        # A frame that raises must still end the job: Blender drops the modal
        # on an exception without calling cancel(), and the job flag would
        # stay set, greying every action out.
        try:
            more = _tick_job()
        except Exception as exc:  # noqa: BLE001 - must restore state
            try:
                _abort_job()
            finally:
                self._teardown(context)
            redraw_all_areas(context)
            report_outcome(
                self, BAKE, "ERROR", join(": ", [iface_("Bake aborted"), str(exc)]))
            return {"CANCELLED"}
        redraw_all_areas(context)
        if not more and not _bake_job["aborted"]:
            _bake_job["finalize"] = stepped.Runner(
                _finalize_steps(context, job := stepped.Job("")), job)
            _bake_job["history"] = history_moves()
            self.holds_input = True
            return self._finalize_tick(context)
        return {"RUNNING_MODAL"}

    def _prepare_tick(self, context):
        runner = _bake_job["prepare"]
        done, queue = runner.advance(_TICK_SECONDS)
        redraw_all_areas(context)
        if not done:
            return {"RUNNING_MODAL"}
        scene = job_scene.scene_with_uid(_bake_job["scene_uid"])
        _reset_job()
        held = self._held
        if queue is not None:
            if scene is None:
                held.refusal = iface_(
                    "The scene the bake started on was removed; nothing was "
                    "written")
            elif self._start(queue, held, scene=scene, check=False):
                return {"RUNNING_MODAL"}
        self._teardown(context)
        report_outcome(self, BAKE, "ERROR", held.refusal)
        return {"CANCELLED"}

    def _finalize_tick(self, context):
        runner = _bake_job["finalize"]
        if _bake_job["aborted"] or history_moves() != _bake_job["history"]:
            # An undo or a redo: what was baked went back with it, so the
            # remaining caches are kept and the groups are left alone.
            runner.job.stale = True
            runner.cancel()
            self._teardown(context)
            redraw_all_areas(context)
            report_outcome(self, BAKE, "ERROR", iface_(
                "Bake stopped by undo; the animation caches are kept"))
            return {"CANCELLED"}
        done, result = runner.advance(_TICK_SECONDS)
        redraw_all_areas(context)
        if not done:
            return {"RUNNING_MODAL"}
        n_objs, n_frames = result
        failures = list(_bake_job["cleanup_failures"])
        self._teardown(context)
        from .overlay import apply_object_overlays
        apply_object_overlays()
        redraw_all_areas(context)
        report_outcome(
            self, BAKE, "ERROR" if failures else "INFO",
            _baked_message(n_objs, n_frames, failures))
        hair_left = getattr(self, "_hair_left", [])
        if hair_left:
            last_outcomes[BAKE]["unbaked_hair_curves"] = list(hair_left)
        _report_hair_curves_left_on_cache(self, hair_left)
        return {"FINISHED"}

    def cancel(self, context):
        runner = _bake_job["finalize"]
        # A bake the unregister already finished (finish_bake_finalize ran it to
        # the end and recorded how it ended) has nothing left to cut short: its
        # outcome stays the one it recorded.
        live = runner is not None or _bake_job["active"]
        if runner is not None:
            # The file is being left or the window closed: the caches the
            # finalize has not reached are kept.
            if history_moves() != _bake_job["history"]:
                runner.job.stale = True
            runner.cancel()
        elif _bake_job["active"]:
            _abort_job()
        if live:
            record_canceled(BAKE)
        self._teardown(context)
        redraw_all_areas(context)

    def _teardown(self, context):
        try:
            wm = context.window_manager
            timer = getattr(self, "_timer", None)
            if timer is not None:
                self._timer = None
                wm.event_timer_remove(timer)
        finally:
            _reset_job()


# ---------------------------------------------------------------------------
# Per-object Bake Animation (modal with progress)
# ---------------------------------------------------------------------------


# [node] action.bake_group_animation
# [feature] op:object.bake_animation
@refuse_when_unavailable
class OBJECT_OT_BakeAnimation(_ModalBakeBase, Operator):
    """Bake animation for the selected object and remove it from the group"""

    bl_idname = "object.bake_animation"
    bl_label = "Bake Animation"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_BakeAnimation.opened_for
    opened_for: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore

    # [feature] prop:OBJECT_OT_BakeAnimation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    _kind = "single"

    def _group_scope(self) -> int | None:
        return self.group_index

    def _dialog_moved(self, scene) -> bool:
        if dialog_target_changed(self, _picked_row(scene, self.group_index)):
            return True
        return False

    @classmethod
    def poll(cls, context):
        return not _bake_poll_refused(cls)

    def invoke(self, context, event):
        if _refuse_unfetched_frames(self, context):
            return {"CANCELLED"}
        self._removable = _removable_modifiers_for_objs([
            obj for _gi, obj, _uid, _name in _queue_members(
                context.scene, self._group_scope()) if obj.type == "MESH"
        ])
        self.opened_for = _picked_row(context.scene, self.group_index)
        self._from_ui = True
        return context.window_manager.invoke_props_dialog(
            self, width=420, title="Bake Animation", confirm_text="Bake",
        )

    def draw(self, context):
        _draw_bake_dialog(
            self.layout,
            "Bake animation for the selected object?",
            getattr(self, "_removable", []),
        )
        _draw_offline_unfetched(self.layout, context.scene)


# ---------------------------------------------------------------------------
# Per-object Bake Single Frame (stays synchronous — cheap, no hang risk)
# ---------------------------------------------------------------------------


# [node] action.bake_group_single_frame
# [feature] op:object.bake_single_frame
@refuse_when_unavailable
class OBJECT_OT_BakeSingleFrame(Operator):
    """Make the pose at the current frame the object's shape, and remove it from the group"""

    bl_idname = "object.bake_single_frame"
    bl_label = "Bake Single Frame"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_BakeSingleFrame.opened_for
    opened_for: bpy.props.StringProperty(options={"HIDDEN", "SKIP_SAVE"})  # pyright: ignore
    # [feature] prop:OBJECT_OT_BakeSingleFrame.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        return not _bake_poll_refused(cls)

    def invoke(self, context, event):
        group = get_group_from_index(context.scene, self.group_index)
        if group is not None and 0 <= group.assigned_objects_index < len(group.assigned_objects):
            picked = group.assigned_objects[group.assigned_objects_index]
            self.opened_for = f"{group.uuid}\n{picked.uuid}"
        obj = self._resolve_target_obj(context)
        self._removable = _removable_modifiers_for_objs([obj] if obj else [])
        return context.window_manager.invoke_props_dialog(
            self, width=420, title="Bake Single Frame", confirm_text="Bake",
        )

    def draw(self, context):
        _draw_bake_dialog(
            self.layout,
            "Make the pose at the current frame the shape of the selected object?",
            getattr(self, "_removable", []),
        )

    def _resolve_target_obj(self, context):
        from ...core.uuid_registry import resolve_assigned
        group = get_group_from_index(context.scene, self.group_index)
        if group is None:
            return None
        idx = group.assigned_objects_index
        if not (0 <= idx < len(group.assigned_objects)):
            return None
        return resolve_assigned(group.assigned_objects[idx])

    def execute(self, context):
        from .overlay import apply_object_overlays

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_BakeSingleFrame.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}

        index = group.assigned_objects_index
        if not (0 <= index < len(group.assigned_objects)):
            # [feature] msg:OBJECT_OT_BakeSingleFrame.no_object_selected
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}

        assigned = group.assigned_objects[index]
        if dialog_target_changed(self, f"{group.uuid}\n{assigned.uuid}"):
            return {"CANCELLED"}
        from ...core.uuid_registry import resolve_assigned
        obj = resolve_assigned(assigned)
        obj_name = assigned.name
        if obj is not None and obj.type == "CURVES":
            self.report({"ERROR"}, _hair_curves_cannot_bake(obj_name))
            return {"CANCELLED"}
        if not obj or obj.type not in ("MESH", "CURVE"):
            # [feature] msg:OBJECT_OT_BakeSingleFrame.object_not_found
            self.report({"ERROR"}, iface_("Object '{name}' not found").format(name=obj_name))
            return {"CANCELLED"}

        if not _is_bakeable(obj):
            # [feature] msg:OBJECT_OT_BakeSingleFrame.no_animation_data_on
            told(self).report({"WARNING"}, iface_("No animation data on '{name}'").format(name=obj_name))
            return {"CANCELLED"}

        misfit = _cache_misfit(obj)
        if misfit:
            self.report({"ERROR"}, _misfit_refusal([(obj_name, misfit)]))
            return {"CANCELLED"}

        linked = (_edit_mode_refusal([obj]) or linked_data_refusal([obj])
                  or shared_data_refusal([obj]))
        if linked:
            self.report({"ERROR"}, linked)
            return {"CANCELLED"}

        data = obj.data
        # The frame the pose is read at; the playhead moves afterwards.
        baked_frame = scene.frame_current

        # Capture the pose FIRST, while the cache is there.
        if obj.type == "CURVE":
            eval_obj = obj.evaluated_get(context.evaluated_depsgraph_get())
            pose = _capture_curve_pose(eval_obj.data)
        else:
            pose, refusal = _single_frame_pose(context, obj)
            if refusal:
                self.report({"ERROR"}, refusal)
                return {"CANCELLED"}
        # The Case-3 upstream deformers of a mesh go with the cache, so they
        # don't re-deform the captured positions.
        try:
            cleanup_mesh_cache(
                obj, keep_baked_pose=(obj.type == "CURVE"),
                strip_above=(obj.type == "MESH"),
            )
        except OSError as exc:
            # [feature] msg:OBJECT_OT_BakeSingleFrame.nothing_was_baked_the_solver_cache
            self.report({"ERROR"}, iface_(
                "Nothing was baked: the solver cache of '{name}' could not be "
                "deleted: {error}"
            ).format(name=obj_name, error=exc))
            return {"CANCELLED"}
        scene.frame_set(_resolve_bake_start_frame())
        if obj.type == "CURVE":
            _apply_curve_pose(data, pose)
        else:
            _write_pose(obj, pose)
            make_final(obj)

        reset_object_display(obj)
        # Read before the row goes: ``assigned`` then names the row that
        # moved into its place, another object's.
        object_uuid = assigned.uuid
        group.assigned_objects.remove(index)
        cleanup_group_references_for_object(group, object_uuid)
        group.assigned_objects_index = safe_update_index(index, len(group.assigned_objects))

        apply_object_overlays()
        # [feature] msg:OBJECT_OT_BakeSingleFrame.baked_the_pose_of_frame_as
        told(self).report({"INFO"}, iface_("Baked the pose of frame {frame} as the shape of '{name}'").format(frame=baked_frame, name=obj_name))
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# All-object Bake Animation (modal with progress)
# ---------------------------------------------------------------------------


# [node] action.bake_all_animation
# [feature] op:solver.bake_all_animation
@refuse_when_unavailable
class SOLVER_OT_BakeAllAnimation(_ModalBakeBase, Operator):
    """Bake animation for all objects and remove them from their groups"""

    bl_idname = "solver.bake_all_animation"
    bl_label = "Bake Animation"
    bl_options = {"UNDO"}
    _kind = "all"

    @classmethod
    def poll(cls, context):
        if _bake_poll_refused(cls):
            return False
        return _has_animated_objects(context)

    def invoke(self, context, event):
        if _refuse_unfetched_frames(self, context):
            return {"CANCELLED"}
        self._removable = _removable_modifiers_for_objs([
            obj for _gi, obj, _uid, _name in _queue_members(
                context.scene, self._group_scope()) if obj.type == "MESH"
        ])
        self._from_ui = True
        return context.window_manager.invoke_props_dialog(
            self, width=420, title="Bake Animation",
            confirm_text="Bake All",
        )

    def draw(self, context):
        _draw_bake_dialog(
            self.layout,
            "Bake animation for all objects in active groups?",
            getattr(self, "_removable", []),
        )
        _draw_offline_unfetched(self.layout, context.scene)


# ---------------------------------------------------------------------------
# All-object Bake Single Frame (in slices from the button)
# ---------------------------------------------------------------------------


# [node] action.bake_all_single_frame
# [feature] op:solver.bake_all_single_frame
@refuse_when_unavailable
class SOLVER_OT_BakeAllSingleFrame(SteppedOperator, Operator):
    """Make the pose at the current frame the shape of every object, and remove them from their groups"""

    bl_idname = "solver.bake_all_single_frame"
    bl_label = "Bake Single Frame"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        if _bake_poll_refused(cls):
            return False
        return _has_animated_objects(context)

    def invoke(self, context, event):
        from ...core.uuid_registry import object_index, resolve_assigned
        objs = []
        with object_index():
            for group in iterate_active_object_groups(context.scene):
                for assigned in group.assigned_objects:
                    obj = resolve_assigned(assigned)
                    if obj is not None and _is_bakeable(obj):
                        objs.append(obj)
        self._removable = _removable_modifiers_for_objs(objs)
        self._from_ui = True
        return context.window_manager.invoke_props_dialog(
            self, width=420, title="Bake Single Frame",
            confirm_text="Bake All",
        )

    def draw(self, context):
        _draw_bake_dialog(
            self.layout,
            "Make the pose at the current frame the shape of all objects in active groups?",
            getattr(self, "_removable", []),
        )

    def steps(self, context, job):
        from .overlay import apply_object_overlays
        from ...core.uuid_registry import get_object_by_uuid, resolve_assigned

        scene = context.scene
        total = sum(
            len(group.assigned_objects)
            for group in iterate_active_object_groups(scene)
        )

        # Capture the current pose for every bakeable object, and refuse
        # before anything changes if one of them cannot be.
        # STATIC groups are included; UI-op motion produces PC2 caches
        # that must be cleaned up with the same teardown path.
        captured = {}
        failed = []
        seen = 0
        for group in iterate_active_object_groups(scene):
            for assigned in group.assigned_objects:
                job.progress = 0.3 * seen / max(total, 1)
                seen += 1
                yield
                obj = resolve_assigned(assigned)
                uid = assigned.uuid
                if not uid:
                    failed.append(assigned.name or "<unknown>")
                    continue
                if uid in captured:
                    continue
                if not obj:
                    failed.append(assigned.name or uid)
                    continue
                if not _is_bakeable(obj):
                    continue
                misfit = _cache_misfit(obj)
                if misfit:
                    told(self).report({"ERROR"}, _misfit_refusal([(assigned.name, misfit)]))
                    return {"CANCELLED"}
                if obj.type == "MESH":
                    positions, refusal = _single_frame_pose(context, obj)
                    if refusal:
                        told(self).report({"ERROR"}, refusal)
                        return {"CANCELLED"}
                    captured[uid] = ("MESH", positions)
                else:
                    eval_obj = obj.evaluated_get(context.evaluated_depsgraph_get())
                    captured[uid] = ("CURVE", _capture_curve_pose(eval_obj.data))

        # Refused whole, before any object loses its cache.
        baked = [get_object_by_uuid(uid) for uid in captured]
        linked = (_edit_mode_refusal(baked) or linked_data_refusal(baked)
                  or shared_data_refusal(baked))
        if linked:
            told(self).report({"ERROR"}, linked)
            return {"CANCELLED"}

        # With nothing but hair carrying a solve there is nothing to bake, and
        # the hair is the reason: refused as Bake Animation refuses it, before
        # the timeline moves.
        if failed:
            # [feature] msg:SOLVER_OT_BakeAllSingleFrame.uuid_resolve_failed_for
            told(self).report({"ERROR"}, iface_("UUID resolve failed for: {names}").format(names=', '.join(failed)))
            return {"CANCELLED"}
        if not captured:
            # [feature] msg:SOLVER_OT_BakeAllSingleFrame.no_bakeable_objects
            told(self).report({"WARNING"}, iface_("No bakeable objects"))
            _report_hair_curves_left_on_cache(
                self, _hair_curves_left_on_cache(context),
            )
            return {"CANCELLED"}

        # Tear down existing caches and apply the captured pose at frame 1.
        # One object per step: a run canceled here leaves each object either
        # baked and out of its group, or untouched with its cache.
        frame_before = (scene.frame_current, scene.frame_subframe)
        scene.frame_set(_resolve_bake_start_frame())
        count = 0
        # An object whose cache file cannot be deleted keeps its solve and its
        # place in its group; the others bake.
        failures = []
        seen = 0
        try:
            for group in iterate_active_object_groups(scene):
                removed = set()
                try:
                    i = len(group.assigned_objects) - 1
                    while i >= 0:
                        job.progress = 0.3 + 0.7 * seen / max(total, 1)
                        seen += 1
                        yield
                        assigned_item = group.assigned_objects[i]
                        obj = resolve_assigned(assigned_item)
                        uid = assigned_item.uuid
                        if obj and uid and uid in captured:
                            cap_type, cap_data = captured[uid]
                            # Edit Mode may have been entered between steps.
                            edited = _edit_mode_refusal([obj])
                            if edited:
                                failures.append(f"{assigned_item.name}: {edited}")
                                i -= 1
                                continue
                            try:
                                cleanup_mesh_cache(
                                    obj, keep_baked_pose=(cap_type == "CURVE"),
                                    strip_above=(cap_type == "MESH"),
                                )
                            except OSError as exc:
                                failures.append(f"{assigned_item.name}: {exc}")
                                i -= 1
                                continue
                            job.wrote = True
                            if cap_type == "MESH":
                                _write_pose(obj, cap_data)
                                make_final(obj)
                            else:
                                _apply_curve_pose(obj.data, cap_data)
                            reset_object_display(obj)
                            group.assigned_objects.remove(i)
                            _follow_removed_row(group, i)
                            # ``uid``, not ``assigned_item``, which now names
                            # the row that moved into the removed one's place.
                            removed.add(uid)
                            count += 1
                        i -= 1
                finally:
                    # Also when a later object raises or the run is canceled:
                    # what was baked has left.
                    if not job.stale:
                        cleanup_group_references_for_objects(group, removed)
                        group.assigned_objects_index = safe_update_index(
                            group.assigned_objects_index,
                            len(group.assigned_objects),
                        )
        finally:
            if not job.stale:
                if job.wrote:
                    apply_object_overlays()
                else:
                    scene.frame_set(frame_before[0], subframe=frame_before[1])

        if failures and not count:
            # [feature] msg:SOLVER_OT_BakeAllSingleFrame.nothing_was_baked_no_solver_cache
            told(self).report({"ERROR"}, iface_(
                "Nothing was baked: no solver cache could be deleted: "
                "{failures}"
            ).format(failures="; ".join(failures)))
            return {"CANCELLED"}
        message = iface_("Baked single frame for {count} object(s)").format(count=count)
        if failures:
            message = join(". ", [message, iface_(
                "The solver cache could not be cleaned up, and these "
                "objects stay in their groups: {failures}"
            ).format(failures="; ".join(failures))])
        told(self).report({"ERROR" if failures else "INFO"}, message)
        _report_hair_curves_left_on_cache(
            self, _hair_curves_left_on_cache(context),
        )
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Abort button (reads/writes the module-level job flag)
# ---------------------------------------------------------------------------


# [node] action.abort_bake
# [feature] op:solver.bake_abort
@refuse_when_unavailable
class SOLVER_OT_BakeAbort(Operator):
    """Abort the running bake and revert any partially-inserted keyframes"""

    bl_idname = "solver.bake_abort"
    bl_label = "Abort"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return (bool(_bake_job.get("active")) and not _bake_job.get("aborted")
                and _bake_job.get("finalize") is None)

    def execute(self, context):
        _bake_job["aborted"] = True
        _bake_job["status"] = "Aborting..."
        redraw_all_areas(context)
        return {"FINISHED"}


classes = (
    OBJECT_OT_BakeAnimation,
    OBJECT_OT_BakeSingleFrame,
    SOLVER_OT_BakeAllAnimation,
    SOLVER_OT_BakeAllSingleFrame,
    SOLVER_OT_BakeAbort,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(classes)
