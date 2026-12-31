# File: pin_capture_ops.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Capture Deformation for SHELL/SOLID/ROD pins. Walks the scene frame
# range on a modal timer, samples the depsgraph-evaluated mesh (or the
# points of a Hair Curves object) per frame, extracts only the pinned
# vertices, and stores them as a ``_pindeform.pc2`` cache. The encoder's pin path consumes this cache
# in preference to the manual Make-Keyframe vertex-co fcurves
# (implicit PC2-wins).
#
# Structurally mirrors ``static_deform_ops.py``; the differences are:
#   - per-pin (not per-object) granularity, so the entry carries the
#     vg_name alongside the object UUID and the pin item index;
#   - vertex storage is the pinned subset, not the full mesh;
#   - finalize sets ``pin_item.has_captured_anim = True`` and ensures
#     the EMBEDDED_MOVE sentinel is on the pin's operations list so
#     the encoder treats this pin as animated.

import time

import bpy  # pyright: ignore
import numpy as np

from bpy.types import Operator  # pyright: ignore
from ...i18n.text import iface_

from ...core.pc2 import (
    CAPTURE_SAMPLED,
    capture_record_for,
    display_only_modifier_names,
    pin_anim_pc2_key,
    pin_capture_held_elsewhere,
    remove_pin_anim_pc2,
    resume_mesh_cache_display,
    stage_pin_anim,
    suspend_mesh_cache_display,
)
from ...core import stepped
from ...core.op_reports import told
from ...core.transform import zup_to_yup
from ...core.utils import (
    attach_modal,
    _may_move,
    has_deforming_modifier_stack,
    own_timer_event,
    redraw_all_areas,
)
from .utils import get_group_from_index, unregister_classes
from . import capture_end, job_scene
from .job_outcomes import (
    PIN_CAPTURE,
    clear_outcome,
    record_canceled,
    report_outcome,
)
from ...core.availability import refuse_when_unavailable

# Object types whose pins can carry a captured deformation: a mesh's
# vertices, and a Hair Curves object's points, which are its rod vertices.
_CAPTURABLE_TYPES = ("MESH", "CURVES")


# ---------------------------------------------------------------------------
# Job state (module-level singleton, mirrors the static-deform pattern)
# ---------------------------------------------------------------------------

_capture_job: dict = {
    "active": False,
    "aborted": False,
    # One entry per pin captured in this run. Each carries:
    # obj_uuid, obj_name, vg_name, group_uuid,
    # pin_indices (snapshot at job start), frame_start, frame_end,
    # range_source, frames (ndarray), frames_done.
    "entries": [],
    "entry_cursor": 0,
    "total_frames_processed": 0,
    "total_frames": 0,
    "saved_frame": 1,
    "saved_subframe": 0.0,
    # session_uid of the scene the job started on (see job_scene).
    "scene_uid": 0,
    "status": "",
    "error": "",
    # {obj_uuid: prior show_viewport} for ContactSolverCache modifiers
    # suspended for the duration of the capture (see _start_job).
    "suspended_caches": {},
    # The runner of the first read of the pins' vertices, until it is over.
    "read": None,
    # What follows the last frame, in steps (see capture_end).
    **capture_end.fresh(),
}


def _reset_job() -> None:
    _capture_job.update({
        "active": False,
        "aborted": False,
        "entries": [],
        "entry_cursor": 0,
        "total_frames_processed": 0,
        "total_frames": 0,
        "saved_frame": 1,
        "saved_subframe": 0.0,
        "scene_uid": 0,
        "status": "",
        "error": "",
        "suspended_caches": {},
        "read": None,
        **capture_end.fresh(),
    })


def interrupt_pin_capture_for_undo() -> None:
    """An undo or redo rewinds the scene a running capture is reading (the
    frame, and the rows it records), so the job ends and writes nothing."""
    if _capture_job.get("active") and not _capture_job.get("aborted"):
        _capture_job["aborted"] = True
        _capture_job["error"] = iface_(
            "The pin capture was stopped by an undo or redo; no pin was captured."
        )


def is_pin_capture_running() -> bool:
    """True while a Capture Pin Deformation job is in flight."""
    return bool(_capture_job.get("active"))


def pin_capture_progress_snapshot() -> tuple[int, int, str, int]:
    """(done_frames, total_frames, status_line, pin_count) for the UI."""
    return (
        int(_capture_job.get("total_frames_processed", 0)),
        int(_capture_job.get("total_frames", 0)),
        str(_capture_job.get("status", "")),
        len(_capture_job.get("entries", [])),
    )


# ---------------------------------------------------------------------------
# Per-frame sampling: extract pinned-vertex positions in solver world space
# ---------------------------------------------------------------------------


def _sample_pin_frame_world(eval_obj, co) -> np.ndarray:
    """Sample one frame's world-space positions for the pin's vertices.

    Returns ``(n_pin_verts, 3)`` float32 in solver world space
    (``zup_to_yup @ eval_obj.matrix_world @ co_local``). Translation is
    included so the captured frame-0 row matches the cloth mesh's
    initial-upload position exactly; the encoder builds MoveBy deltas
    between consecutive frames, so the absolute frame is irrelevant
    beyond that alignment.
    """
    co = np.asarray(co, dtype=np.float64)
    mw = np.array(eval_obj.matrix_world, dtype=np.float64).reshape(4, 4)
    z2y = np.array(zup_to_yup(), dtype=np.float64).reshape(4, 4)
    m = z2y @ mw
    homog = np.concatenate(
        [co, np.ones((co.shape[0], 1), dtype=np.float64)], axis=1,
    )
    world = (homog @ m.T)[:, :3]
    return world.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# Frame range discovery: reuse the static-deform helper unchanged, since
# the question "what frames could change the evaluated mesh of *this*
# object" is the same for STATIC colliders and for cloth meshes whose
# pins ride along with bone deformation.
# ---------------------------------------------------------------------------


def _effective_frame_range(scene, obj) -> tuple[int, int, str]:
    from .static_deform_ops import _effective_frame_range as _sd_range
    return _sd_range(scene, obj)


# ---------------------------------------------------------------------------
# Job lifecycle
# ---------------------------------------------------------------------------


def _torque_refusal(pin_item, vg_name: str, obj_name: str) -> str:
    """Why a pin carrying these operations cannot hold a capture; empty if it can."""
    if not any(op.op_type == "TORQUE" for op in pin_item.operations):
        return ""
    return iface_(
        "Pin '{pin}' on '{object}': torque cannot be combined with "
        "captured embedded animation"
    ).format(pin=vg_name, object=obj_name)


def _live_pin(scene, entry):
    """The pin *entry* captures, as the scene holds it now; None once removed."""
    from ...models.groups import (
        decode_vertex_group_identifier,
        get_active_group_by_uuid,
    )

    group = get_active_group_by_uuid(scene, entry["group_uuid"])
    return None if group is None else next(
        (item for item in group.pin_vertex_groups
         if item.object_uuid == entry["obj_uuid"]
         and decode_vertex_group_identifier(item.name)[1] == entry["vg_name"]),
        None,
    )


def _build_entry(scene, group_index, pin_index, error_collector: list):
    """Validate a single pin and return a ready-to-capture entry."""
    from ...core.client import _simulated_point_count
    from ...core.encoder.pin import _get_pin_indices
    from ...core.uuid_registry import resolve_pin, get_or_create_object_uuid
    from ...models.groups import decode_vertex_group_identifier

    group = get_group_from_index(scene, group_index)
    if group is None or group.object_type == "STATIC":
        error_collector.append(iface_("Pin capture: invalid or STATIC group"))
        return None
    from ...models.groups import rigid_pin_refusal

    refusal = rigid_pin_refusal(group, iface_("captured animation"))
    if refusal:
        error_collector.append(refusal)
        return None
    if not (0 <= pin_index < len(group.pin_vertex_groups)):
        error_collector.append(iface_("Pin capture: pin index out of range"))
        return None
    pin_item = group.pin_vertex_groups[pin_index]
    from ...core.pin_follow import other_motion_refusal

    following = other_motion_refusal(pin_item)
    if following:
        error_collector.append(following)
        return None
    try:
        obj = resolve_pin(pin_item)
    except ValueError as exc:
        error_collector.append(str(exc))
        return None
    if obj is None or obj.type not in _CAPTURABLE_TYPES:
        error_collector.append(iface_("Pin capture: only mesh and Hair Curves pins can be captured"))
        return None
    _, vg_name = decode_vertex_group_identifier(pin_item.name)
    if not vg_name:
        error_collector.append(iface_("Pin capture: pin identifier is missing the vertex group"))
        return None
    torque = _torque_refusal(pin_item, vg_name, obj.name)
    if torque:
        error_collector.append(torque)
        return None
    if not _holds_a_vertex(obj, vg_name):
        error_collector.append(
            iface_(
                "Pin '{pin}' on '{object}': no pinned vertices to capture"
            ).format(pin=vg_name, object=obj.name)
        )
        return None
    from ...core.pc2 import pin_anim_key_clash, pin_anim_name_refusal
    bad_name = pin_anim_name_refusal(vg_name)
    if bad_name:
        error_collector.append(
            iface_("Pin '{pin}' on '{object}': {why}").format(
                pin=vg_name, object=obj.name, why=bad_name)
        )
        return None
    other = pin_anim_key_clash(obj, vg_name)
    if other:
        error_collector.append(
            iface_(
                "Pin '{pin}' on '{object}' would keep its capture in the same "
                "file as pin '{other}'; rename one of them"
            ).format(pin=vg_name, object=obj.name, other=other)
        )
        return None
    uid = get_or_create_object_uuid(obj)
    if not uid:
        error_collector.append(
            iface_(
                "'{name}' has no UUID (library-linked?); skipped"
            ).format(name=obj.name)
        )
        return None
    frame_start, frame_end, range_source = _effective_frame_range(scene, obj)
    n_frames = frame_end - frame_start + 1
    if n_frames <= 0:
        error_collector.append(
            iface_(
                "Pin '{pin}' on '{object}': empty frame range "
                "(start={start}, end={end})"
            ).format(pin=vg_name, object=obj.name, start=frame_start, end=frame_end)
        )
        return None
    from .static_deform_ops import capture_size_refusal
    # The vertices are counted here only where all of the object's would be too
    # many: the read takes as long as the mesh is large, and the job makes it
    # in steps.
    too_big = capture_size_refusal(obj.name, n_frames, _simulated_point_count(obj)) and \
        capture_size_refusal(obj.name, n_frames, len(_get_pin_indices(obj, vg_name)))
    if too_big:
        error_collector.append(too_big)
        return None
    return {
        "obj_uuid": uid,
        "obj_name": obj.name,
        "vg_name": vg_name,
        "group_uuid": group.uuid,
        # Both are given their size by the job's first read (_hold_pins).
        "pin_indices": np.empty(0, dtype=np.int64),
        "object_type": group.object_type,
        "frame_start": frame_start,
        "frame_end": frame_end,
        "range_source": range_source,
        "frames": np.empty((n_frames, 0, 3), dtype=np.float32),
        "frames_done": 0,
    }


def _process_one_frame(scene, depsgraph, entry, frame: int, reader) -> tuple[bool, str]:
    """Capture one frame of one pin's deformed positions into ``entry``.
    *reader* is the slice's (``capture_end.slice_of_frames``)."""
    from ...core.client import _simulated_point_count
    from ...core.uuid_registry import get_object_by_uuid
    from .static_deform_ops import unevaluated_refusal

    obj = get_object_by_uuid(entry["obj_uuid"])
    if obj is None:
        return False, iface_("'{name}' disappeared during capture").format(name=entry['obj_name'])
    n_verts_total = _simulated_point_count(obj)
    pin_idx = entry["pin_indices"]
    if int(pin_idx.max(initial=-1)) >= n_verts_total:
        return False, (
            iface_(
                "Pin '{pin}' on '{object}': vertex count dropped below "
                "pin's max index at frame {frame} (have {count} verts, "
                "need >{max_index}). A topology-changing modifier moved "
                "above the deformer mid-capture, or the mesh was edited; "
                "re-bind the pin and retry."
            ).format(
                pin=entry['vg_name'],
                object=entry['obj_name'],
                frame=frame,
                count=n_verts_total,
                max_index=int(pin_idx.max()),
            )
        )
    refusal = unevaluated_refusal(obj, depsgraph, frame)
    if refusal:
        return False, refusal
    # The SAME evaluation the encoder ships the object at (display-only
    # modifiers hidden, a count-changing stack cut where the output cache
    # sits), so row 0 of the cache is the shipped pose by construction.
    # Indexing a mesh whose count a modifier changed would read other
    # vertices, or none at all.
    local = reader.points(
        obj, entry["obj_uuid"], bpy.context,
        display_only_modifier_names(obj, entry["object_type"]), frame)
    if local is None:
        return False, (
            iface_(
                "Pin '{pin}' on '{object}': a modifier changes the vertex "
                "count at frame {frame} in front of the cache, where only a "
                "modifier the add-on does not count as topology-changing can "
                "sit (a Fluid domain, an Ocean in Generate mode, or a Mesh "
                "Sequence Cache of different topology), so the pinned "
                "vertices cannot be read. Remove or disable it and capture "
                "again."
            ).format(pin=entry['vg_name'], object=entry['obj_name'], frame=frame)
        )
    eval_obj = obj.evaluated_get(depsgraph)
    if entry["frames_done"] == 0:
        # The transform row 0 is placed with, which the capture's record
        # keeps: the encoder refuses the capture once it changes.
        entry["start_matrix"] = [list(row) for row in eval_obj.matrix_world]
    world = _sample_pin_frame_world(eval_obj, local[pin_idx])
    if world.shape != (len(pin_idx), 3):
        return False, (
            iface_(
                "Pin '{pin}' on '{object}': unexpected sample shape "
                "{shape} at frame {frame}"
            ).format(pin=entry['vg_name'], object=entry['obj_name'], shape=world.shape, frame=frame)
        )
    entry["frames"][entry["frames_done"]] = world
    entry["frames_done"] += 1
    return True, ""


def _start_job(context, entries: list) -> tuple[bool, str]:
    from .static_deform_ops import capture_refusal
    refusal = capture_refusal("PIN")
    if refusal:
        return False, refusal
    if not entries:
        return False, iface_("No eligible pins to capture")
    scene = context.scene
    total = sum(e["frames"].shape[0] for e in entries)
    # Suspend each captured object's ContactSolverCache so the per-frame
    # sample reads the pure deformer output, not the solver's previous
    # (OVERWRITE) result. Restored in _teardown on every exit path.
    from ...core.uuid_registry import get_object_by_uuid
    suspended: dict = {}
    try:
        for entry in entries:
            uid = entry["obj_uuid"]
            if uid in suspended:
                continue
            obj = get_object_by_uuid(uid)
            suspended[uid] = suspend_mesh_cache_display(obj)
    except BaseException:
        # No job exists yet to resume the ones already hidden.
        for uid, prior in suspended.items():
            resume_mesh_cache_display(get_object_by_uuid(uid), prior)
        raise
    _capture_job.update({
        "active": True,
        "aborted": False,
        "entries": entries,
        "entry_cursor": 0,
        "total_frames_processed": 0,
        "total_frames": total,
        "saved_frame": int(scene.frame_current),
        "saved_subframe": float(scene.frame_subframe),
        "scene_uid": scene.session_uid,
        "status": iface_("Capturing pin..."),
        "error": "",
        "suspended_caches": suspended,
        "read": stepped.Runner(_members_steps(entries), stepped.Job(""), clock=time.perf_counter),
        **capture_end.fresh(),
    })
    return True, ""


# Reads of the pins' vertices begun again after an edit under them, before one
# is made in a single step: edits that never pause would keep the job for ever.
_READS_AGAIN = 3
# Vertices of a mesh read per step.
_READ_STEP = 4096


def _holds_a_vertex(obj, vg_name: str) -> bool:
    """Whether the pin *vg_name* of *obj* holds anything, looking no further
    than its first vertex."""
    from ...core.encoder.pin import _get_pin_indices

    if obj.type != "MESH":
        return bool(_get_pin_indices(obj, vg_name))
    group = obj.vertex_groups.get(vg_name)
    if group is None:
        return False
    index, vertices = group.index, obj.data.vertices
    return any(
        g.group == index
        for start in range(0, len(vertices), 1024)
        for vertex in vertices[start:start + 1024]
        for g in vertex.groups
    )


def _members_key(entry):
    """What the vertices of the pin of *entry* depend on, or None where
    Blender does not report every change of them."""
    from ...core.uuid_registry import get_object_by_uuid
    from .overlay_geometry.pins import geometry_edits, reported_updates

    obj = get_object_by_uuid(entry["obj_uuid"])
    if obj is None or obj.data.library is not None or reported_updates(obj) is None:
        return None
    group = obj.vertex_groups.get(entry["vg_name"])
    return (geometry_edits(obj), obj.data.session_uid, len(obj.data.vertices),
            None if group is None else group.index)


def _members_steps(entries: list):
    """The vertices each pin of *entries* holds now, in steps: an index array
    per entry, or None for one whose object is gone.

    They are all of one moment, the end of the last step: a pin edited while
    they are read has them read again.
    """
    from ...core.encoder.pin import _get_pin_indices
    from ...core.uuid_registry import get_object_by_uuid
    from .overlay_geometry.pins import _vertex_group_members

    def keys():
        # An edit no handler has been told of yet is reported by this.
        bpy.context.view_layer.update()
        return [_members_key(entry) for entry in entries]

    for again in range(_READS_AGAIN + 1):
        before = keys()
        read: dict = {}
        # Those read in one step come last, after the last yield.
        for entry, key in zip(entries, before):
            uid = entry["obj_uuid"]
            if key is None or again == _READS_AGAIN or uid in read:
                continue
            members = read[uid] = {}
            for start in range(0, key[2], _READ_STEP):
                obj = get_object_by_uuid(uid)
                if obj is None or len(obj.data.vertices) != key[2]:
                    break
                for first in range(start, min(start + _READ_STEP, key[2]), 1024):
                    _vertex_group_members(
                        obj.data, first, min(first + 1024, start + _READ_STEP, key[2]), members)
                yield
        if keys() == before:
            break
    live = []
    for entry, key in zip(entries, before):
        obj = get_object_by_uuid(entry["obj_uuid"])
        members = read.get(entry["obj_uuid"]) if key is not None else None
        if obj is None:
            live.append(None)
            continue
        live.append(np.asarray(
            _get_pin_indices(obj, entry["vg_name"]) if members is None
            else members.get(key[3], ()), dtype=np.int64))
    return live


def _hold_pins(entries: list, live: list) -> str:
    """Record the vertices *live* of the pins, or say why there is nothing to
    record."""
    for entry, indices in zip(entries, live):
        if indices is None:
            return iface_("'{name}' disappeared during capture").format(name=entry["obj_name"])
        if not len(indices):
            return iface_(
                "Pin '{pin}' on '{object}': no pinned vertices to capture"
            ).format(pin=entry["vg_name"], object=entry["obj_name"])
        entry["pin_indices"] = indices
        entry["frames"] = np.empty((entry["frames"].shape[0], len(indices), 3), dtype=np.float32)
    return ""


def _tick_job(context, *, budget_ms: int = 40) -> bool:
    """Read the pins' vertices, capture the frames, then write what was
    captured beside the caches, until the per-tick budget expires. Returns
    ``True`` if more of it remains, ``False`` once :func:`_finalize_job` can
    put it in place, or when aborted/failed, as it is when a pin's vertices
    changed meanwhile (:func:`changed_pin_refusal`)."""
    deadline = time.perf_counter() + budget_ms / 1000.0
    entries = _capture_job["entries"]
    if _capture_job["read"] is not None:
        if not _still_wanted(context):
            return False
        done, live = _capture_job["read"].advance(budget_ms / 1000.0)
        if not done:
            return True
        _capture_job["read"] = None
        return not _stop(_hold_pins(entries, live))
    if _capture_job["finish"] is None:
        if _tick_frames(context, budget_ms=budget_ms):
            return True
        if _capture_job["aborted"]:
            return False
        capture_end.begin(_capture_job, capture_end.steps(
            (_staged(entry) for entry in entries),
            lambda: _restore(context), _check_pins))
    elif not _still_wanted(context):
        return False
    return capture_end.advance(_capture_job, deadline)


def _stop(reason: str) -> bool:
    """Stop the job for *reason*, if there is one. Whether it is stopped."""
    if reason:
        _capture_job["error"] = reason
        _capture_job["aborted"] = True
    return _capture_job["aborted"]


def _check_pins():
    """The last steps before the captures are put in place."""
    entries = _capture_job["entries"]
    _stop(changed_pin_refusal(entries, (yield from _members_steps(entries))))


def changed_pin_refusal(entries: list, live: list) -> str:
    """Why a capture whose frames are all in must not be written because a
    pin's vertices changed while it ran, or "". *live* are the vertices the
    pins hold now (:func:`_members_steps`).

    The vertices a pin holds are read once, when the capture starts, and each
    frame records those. The panel, the MCP tools and Blender's own vertex
    group tools stay live meanwhile, so the pin's vertex group can be given
    other vertices (Create Pin Vertex Group over an existing name,
    create_vertex_group with replace). The cache would then hold the motion of
    the old vertices and be played on the new ones, which the encoder cannot
    tell when the count is the same. The job ends with this reason and writes
    nothing.
    """
    for entry, indices in zip(entries, live):
        if indices is not None and not np.array_equal(indices, entry["pin_indices"]):
            return iface_(
                "Pin '{pin}' on '{object}' holds other vertices than when its "
                "capture started, so the pin capture was stopped and no pin was "
                "captured. Capture it again."
            ).format(pin=entry["vg_name"], object=entry["obj_name"])
    return ""


def _still_wanted(context) -> bool:
    """False, with the job stopped for it, once the scene or a pin is no
    longer what the capture was started on."""
    entries = _capture_job["entries"]
    # The scene change first: the pin check below reads the active scene.
    if _stop(job_scene.changed(
        _capture_job["scene_uid"],
        iface_(
            "The active scene changed while the pin capture ran, so it "
            "was stopped; run it again on the scene it was started on"
        ),
    )):
        return False
    # The panel stays live while the job runs, so what was refused at the
    # start can be added since.
    from ...core.pin_follow import other_motion_refusal

    for entry in entries:
        pin_item = _live_pin(context.scene, entry)
        if pin_item is not None and _stop(_torque_refusal(
            pin_item, entry["vg_name"], entry["obj_name"]
        ) or other_motion_refusal(pin_item)):
            return False
    return not _stop(removed_pin_refusal(context.scene, entries))


def _tick_frames(context, *, budget_ms: int) -> bool:
    """Capture frames until the per-tick budget expires."""
    deadline = time.perf_counter() + budget_ms / 1000.0
    entries = _capture_job["entries"]
    if not _still_wanted(context):
        return False
    scene = context.scene
    # Every entry is read at a frame before the next frame is set: a frame costs
    # an evaluation of the whole scene, whichever object is read there. They all
    # begin at the starting frame, so the cursor going round keeps them level.
    shown = None
    with capture_end.slice_of_frames(_capture_job) as reader:
        while time.perf_counter() < deadline:
            if _capture_job["aborted"]:
                return False
            if _capture_job["total_frames_processed"] >= _capture_job["total_frames"]:
                return False
            entry = entries[_capture_job["entry_cursor"]]
            _capture_job["entry_cursor"] = (_capture_job["entry_cursor"] + 1) % len(entries)
            if entry["frames_done"] >= entry["frames"].shape[0]:
                continue
            frame = entry["frame_start"] + entry["frames_done"]
            if frame != shown:
                scene.frame_set(frame)
                shown = frame
            depsgraph = context.evaluated_depsgraph_get()
            ok, reason = _process_one_frame(scene, depsgraph, entry, frame, reader)
            if not ok:
                _capture_job["error"] = reason
                _capture_job["aborted"] = True
                return False
            _capture_job["total_frames_processed"] += 1
            _capture_job["status"] = (
                iface_(
                    "Capturing pin '{pin}' on '{object}' "
                    "[{done}/{total}] ({source})"
                ).format(
                    pin=entry['vg_name'],
                    object=entry['obj_name'],
                    done=entry['frames_done'],
                    total=entry['frames'].shape[0],
                    source=entry['range_source'],
                )
            )
    return _capture_job["total_frames_processed"] < _capture_job["total_frames"]


def removed_pin_refusal(scene, entries: list) -> str:
    """Why a running capture must stop because a pin it records is gone, or "".

    The panel and the MCP tools stay live while a capture runs, so a pin can
    be removed, its group deleted, switched off or turned into a STATIC
    collider, which holds no pins. The job ends with this reason and writes
    nothing, rather than finishing and reporting zero pins.
    """
    from ...models.groups import (
        decode_vertex_group_identifier,
        get_active_group_by_uuid,
    )

    for entry in entries:
        group = get_active_group_by_uuid(scene, entry["group_uuid"])
        found = group is not None and group.object_type != "STATIC" and any(
            item.object_uuid == entry["obj_uuid"]
            and decode_vertex_group_identifier(item.name)[1] == entry["vg_name"]
            for item in group.pin_vertex_groups
        )
        if not found:
            return iface_(
                "Pin '{pin}' on '{object}' is gone or its group is no longer "
                "an active non-STATIC group, so the pin capture was stopped and "
                "no pin was captured."
            ).format(pin=entry["vg_name"], object=entry["obj_name"])
    return ""


def _staged(entry):
    """The staged cache of *entry*, or None for one whose object is gone or
    whose frames are not all in."""
    from ...core.uuid_registry import get_object_by_uuid

    obj = get_object_by_uuid(entry["obj_uuid"])
    if obj is None or entry["frames_done"] < entry["frames"].shape[0]:
        return None
    return capture_end.staged(
        _capture_job, pin_anim_pc2_key(obj, entry["vg_name"]),
        lambda: stage_pin_anim(
            obj, entry["vg_name"], entry["frames"],
            capture_record_for(
                entry["start_matrix"], entry["frame_start"], CAPTURE_SAMPLED,
            ),
        ))


def _finalize_job(context) -> tuple[int, int]:
    """Put the completed entries in the place of their caches."""
    from .pin_ops import _ensure_embedded_move_op

    pins_written = 0
    frames_written = 0
    for entry in _capture_job["entries"]:
        capture = _staged(entry)
        if capture is None:
            continue
        # Re-resolve the live pin item by identity, not by its row: the
        # panel stays live while the job runs, so a pin moved or removed in
        # the meantime leaves another pin in the row the job started from.
        pin_item = _live_pin(context.scene, entry)
        if pin_item is None:
            continue
        capture.commit()
        pin_item.has_captured_anim = True
        _ensure_embedded_move_op(pin_item)
        pins_written += 1
        frames_written += entry["frames"].shape[0]
    return pins_written, frames_written


def _restore_frame(context) -> None:
    saved = _capture_job.get("saved_frame")
    # The frame goes back on the scene the capture stepped, which is not the
    # active one when the capture stopped for a scene change.
    scene = job_scene.scene_with_uid(_capture_job.get("scene_uid"))
    if saved is not None and scene is not None:
        scene.frame_set(int(saved), subframe=float(_capture_job["saved_subframe"]))


def _restore(context) -> None:
    """Put back what the capture changed to read the frames: the solver
    caches it hid and the frame."""
    from ...core.uuid_registry import get_object_by_uuid

    if _capture_job["restored"]:
        return
    # The caches first: the frame is then evaluated once, as it is shown.
    # Either can raise (a tick that failed inside frame_set fails again here),
    # and the other is still put back.
    try:
        for uid, prior in _capture_job["suspended_caches"].items():
            resume_mesh_cache_display(get_object_by_uuid(uid), prior)
        _capture_job["suspended_caches"] = {}
    finally:
        _restore_frame(context)
    _capture_job["restored"] = True


def _cleanup_after_job(context) -> None:
    """Put back what the job changed, drop what it staged and did not put in
    place, and reset the job singleton (the non-timer half of the modal
    teardown, shared with the all-pins coordinator)."""
    # The job ends whatever raises, or Bake, Capture and Resolve stay refused
    # for the session.
    try:
        _restore(context)
    finally:
        try:
            capture_end.drop(_capture_job)
        finally:
            _reset_job()


# ---------------------------------------------------------------------------
# Modal capture operator
# ---------------------------------------------------------------------------


# Credit: Armature-driven pins were requested by ZZtj12 (GitHub issue #35);
# capture on solids by EricW-cg and RathalosArt (GitHub issue #67).
# [node] action.capture_pin_deformation
# [feature] op:object.capture_pin_deformation
@refuse_when_unavailable
class OBJECT_OT_CapturePinDeformation(Operator):
    """Sample the pin's vertices from the depsgraph each frame and
    store them as a captured-animation cache the solver consumes in
    place of manual keyframes"""

    bl_idname = "object.capture_pin_deformation"
    bl_label = "Capture Deformation"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_CapturePinDeformation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_CapturePinDeformation.pin_index
    pin_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        from .static_deform_ops import capture_start_refusal
        refusal = capture_start_refusal("PIN")
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return True

    def execute(self, context):
        # Refuse if the pin already carries manual vertex-co fcurves.
        # The user should clear them first so the captured cache owns
        # the EMBEDDED_MOVE sentinel without ambiguity, and so the
        # encoder doesn't have to choose between two animation sources
        # at transfer time.
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is not None and 0 <= self.pin_index < len(group.pin_vertex_groups):
            pin_item = group.pin_vertex_groups[self.pin_index]
            if _pin_has_vertex_co_fcurves(pin_item):
                # [feature] msg:OBJECT_OT_CapturePinDeformation.pin_has_manual_keyframes_vertex_co
                told(self).report(
                    {"WARNING"},
                    iface_(
                        "Pin has manual keyframes (vertex-co fcurves); press "
                        "Delete All Keyframes first, then re-run Capture "
                        "Deformation"
                    ),
                )
                return {"CANCELLED"}
            # Refuse on non-deformable objects up front so EXEC_DEFAULT
            # (panel button, MCP, Python API) never starts a modal job
            # that would just bake the rest pose. The panel greys the
            # button out via the same predicate; this is the same check
            # for callers that bypass the panel.
            from ...core.uuid_registry import resolve_pin as _rp
            try:
                _pin_obj = _rp(pin_item)
            except ValueError:
                _pin_obj = None
            if _pin_obj is None or not pin_object_supports_capture(_pin_obj):
                # [feature] msg:OBJECT_OT_CapturePinDeformation.pin_object_has_no_deforming_modifier
                told(self).report(
                    {"WARNING"},
                    iface_(
                        "Pin object has no deforming modifier "
                        "(Armature, Lattice, Mesh Deform, ...; shape keys or "
                        "drivers alone do not count), "
                        "and a Hair Curves object nothing that moves it "
                        "either; Capture Deformation has nothing to record"
                    ),
                )
                return {"CANCELLED"}

        errors: list = []
        entry = _build_entry(scene, self.group_index, self.pin_index, errors)
        if entry is None:
            told(self).report({"WARNING"}, errors[0] if errors else iface_("Nothing to capture"))
            return {"CANCELLED"}
        ok, err = _start_job(context, [entry])
        if not ok:
            told(self).report({"WARNING"}, err)
            return {"CANCELLED"}
        clear_outcome(PIN_CAPTURE)
        try:
            self._timer = attach_modal(self, context, 0.01)
        except BaseException:
            # No modal exists to run _teardown: the suspended caches would stay
            # hidden and the job flag set.
            _cleanup_after_job(context)
            raise
        redraw_all_areas(context)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or not own_timer_event(self):
            return {"PASS_THROUGH"}
        # Any exception inside the tick must still run _teardown, or the
        # suspended ContactSolverCache stays disabled and the job flag
        # stays set forever (worse than a visible failure).
        try:
            if _capture_job["aborted"]:
                err = _capture_job.get("error", "")
                self._teardown(context)
                redraw_all_areas(context)
                if err:
                    report_outcome(self, PIN_CAPTURE, "ERROR", err)
                else:
                    report_outcome(self, PIN_CAPTURE, "INFO", iface_("Pin capture aborted"))
                return {"CANCELLED"}
            more = _tick_job(context)
            redraw_all_areas(context)
            if not more and not _capture_job["aborted"]:
                n_pins, n_frames = _finalize_job(context)
                self._teardown(context)
                redraw_all_areas(context)
                from ...models.groups import invalidate_overlays
                invalidate_overlays()
                report_outcome(
                    self, PIN_CAPTURE, "INFO",
                    iface_("Captured {frames} frame(s) across {pins} pin(s)").format(
                        frames=n_frames, pins=n_pins
                    ),
                )
                return {"FINISHED"}
            return {"RUNNING_MODAL"}
        except Exception as exc:  # noqa: BLE001 — must restore state
            # The teardown can raise too (its frame restore fails where the
            # tick did): the outcome is recorded all the same, and the
            # teardown's own error then propagates.
            try:
                self._teardown(context)
            finally:
                redraw_all_areas(context)
                report_outcome(self, PIN_CAPTURE, "ERROR", iface_("Pin capture failed: {error}").format(error=exc))
            return {"CANCELLED"}

    def cancel(self, context):
        record_canceled(PIN_CAPTURE)
        self._teardown(context)
        redraw_all_areas(context)

    def _teardown(self, context):
        wm = context.window_manager
        timer = getattr(self, "_timer", None)
        if timer is not None:
            wm.event_timer_remove(timer)
            self._timer = None
        _cleanup_after_job(context)


# ---------------------------------------------------------------------------
# Clear operator: drop the cache and (when no manual fcurves exist) the
# EMBEDDED_MOVE sentinel.
# ---------------------------------------------------------------------------


def _pin_has_vertex_co_fcurves(pin_item) -> bool:
    """True if the pin's object has any vertex-co fcurves on its mesh action.

    Used to decide whether Clear should also drop the EMBEDDED_MOVE
    sentinel. If the manual Make-Keyframe path authored fcurves, the
    sentinel still belongs to it.
    """
    from ...core.encoder.pin import _collect_pin_vertex_fcurve_frames
    from ...core.uuid_registry import resolve_pin
    from ...models.groups import decode_vertex_group_identifier

    try:
        obj = resolve_pin(pin_item)
    except ValueError:
        return False
    if obj is None or obj.type != "MESH":
        return False
    _, vg_name = decode_vertex_group_identifier(pin_item.name)
    if not vg_name:
        return False
    frames, _ = _collect_pin_vertex_fcurve_frames(obj, vg_name)
    return bool(frames)


# [node] action.clear_pin_deformation
# [feature] op:object.clear_pin_deformation
@refuse_when_unavailable
class OBJECT_OT_ClearPinDeformation(Operator):
    """Delete this pin's captured-deformation cache. If the pin has no
    manual keyframes, also remove the embedded-move sentinel."""

    bl_idname = "object.clear_pin_deformation"
    bl_label = "Clear Deformation Cache"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_ClearPinDeformation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_ClearPinDeformation.pin_index
    pin_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # The encoder reads the captures across timer ticks, and the other
        # jobs that do read their files hold them: a capture deleted under
        # one is gone from what it already started on.
        from .static_deform_ops import poll_capture_clear
        return poll_capture_clear(cls)

    def execute(self, context):
        from ...core.uuid_registry import resolve_pin
        from ...models.groups import decode_vertex_group_identifier
        from .pin_ops import _remove_embedded_move_ops

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_ClearPinDeformation.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}
        if not (0 <= self.pin_index < len(group.pin_vertex_groups)):
            # [feature] msg:OBJECT_OT_ClearPinDeformation.pin_index_out_of_range
            self.report({"ERROR"}, iface_("Pin index out of range"))
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[self.pin_index]
        try:
            obj = resolve_pin(pin_item)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        if obj is None or obj.type not in _CAPTURABLE_TYPES:
            # [feature] msg:OBJECT_OT_ClearPinDeformation.pin_object_not_found
            self.report({"ERROR"}, iface_("Pin object not found"))
            return {"CANCELLED"}
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        if not vg_name:
            # [feature] msg:OBJECT_OT_ClearPinDeformation.invalid_pin_identifier
            self.report({"ERROR"}, iface_("Invalid pin identifier"))
            return {"CANCELLED"}
        # The file is the object's and the vertex group's, so a pin of the
        # same group in another scene (a Linked Copy shares the object) that
        # still holds a capture keeps playing it.
        if not pin_capture_held_elsewhere(pin_item):
            try:
                remove_pin_anim_pc2(obj, vg_name)
            except OSError as exc:
                # [feature] msg:OBJECT_OT_ClearPinDeformation.the_captured_deformation_of_pin_on
                self.report({"ERROR"}, iface_(
                    "The captured deformation of pin '{pin}' on '{object}' "
                    "could not be deleted and is still used: {error}"
                ).format(pin=vg_name, object=obj.name, error=exc))
                return {"CANCELLED"}
        pin_item.has_captured_anim = False
        # Drop the sentinel only if the manual Make Keyframe path
        # didn't author its own fcurves. Otherwise it still owns the
        # EMBEDDED_MOVE slot.
        if not _pin_has_vertex_co_fcurves(pin_item):
            _remove_embedded_move_ops(pin_item)
        redraw_all_areas(context)
        from ...models.groups import invalidate_overlays
        invalidate_overlays()
        # [feature] msg:OBJECT_OT_ClearPinDeformation.cleared_captured_deformation_for_pin_on
        self.report(
            {"INFO"},
            iface_("Cleared captured deformation for pin '{pin}' on '{object}'").format(
                pin=vg_name, object=obj.name
            ),
        )
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Abort button (mirrors the static-deform abort)
# ---------------------------------------------------------------------------


# [node] action.abort_pin_deformation_capture
# [feature] op:solver.pin_capture_abort
@refuse_when_unavailable
class SOLVER_OT_PinCaptureAbort(Operator):
    """Abort the running Capture Pin Deformation job"""

    bl_idname = "solver.pin_capture_abort"
    bl_label = "Abort"
    bl_options = {"INTERNAL"}

    @classmethod
    def poll(cls, context):
        return bool(_capture_job.get("active")) and not _capture_job.get("aborted")

    def execute(self, context):
        _capture_job["aborted"] = True
        _capture_job["status"] = iface_("Aborting...")
        redraw_all_areas(context)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Public predicates the panel uses to gate the row
# ---------------------------------------------------------------------------


def pin_object_supports_capture(obj) -> bool:
    """True if *obj* has a deforming modifier stack worth capturing.

    Cheap declarative check (matches the STATIC predicate's tier 1).
    The deeper depsgraph-sampling tiers in ``is_deforming_static_object``
    would force per-redraw frame_set calls, which is too expensive for
    a panel poll. The button, the operator and the MCP tool all gate on it,
    so a mesh moved by shape keys or drivers alone cannot be captured.

    A Hair Curves object also qualifies when anything can move it as a
    whole (``utils._may_move``). Blender parents hair to the surface it is
    attached to, so a head that only turns carries the roots with it, and
    the capture, which records world positions, is what tells the solver.
    """
    if obj is None or obj.type not in _CAPTURABLE_TYPES:
        return False
    if has_deforming_modifier_stack(obj):
        return True
    return obj.type == "CURVES" and _may_move(obj)


def pin_has_captured_anim(pin_item) -> bool:
    """True if this pin was captured. The pin's own flag says so, never the
    file on disk: a removed pin leaves its file under the same name, and a
    pin added again there has captured nothing."""
    return pin_item is not None and bool(pin_item.has_captured_anim)


def pin_captured_frame_count(pin_item) -> int:
    """Frame count of this pin's captured cache, or 0 if absent."""
    from ...core.pc2 import get_pin_anim_cache
    from ...core.uuid_registry import resolve_pin
    from ...models.groups import decode_vertex_group_identifier

    if pin_item is None:
        return 0
    try:
        obj = resolve_pin(pin_item)
    except ValueError:
        return 0
    if obj is None or obj.type not in _CAPTURABLE_TYPES:
        return 0
    _, vg_name = decode_vertex_group_identifier(pin_item.name)
    if not vg_name:
        return 0
    cache = get_pin_anim_cache(obj, vg_name)
    if cache is None:
        return 0
    return int(cache.shape[0])


# ---------------------------------------------------------------------------
# Refresh full-pin coverage (gates the rest-pose tracking toggle)
# ---------------------------------------------------------------------------


# [node] action.refresh_full_pin_state
# [feature] op:object.refresh_full_pin_state
class OBJECT_OT_RefreshFullPinState(Operator):
    """Check whether this pin's vertex group covers every vertex of the mesh
    (a full pin) and cache the result on the pin. "Track Rest-Pose
    Deformation" needs a full pin, so its toggle stays disabled until this
    confirms one. The check is an O(N) vertex scan, so it runs only on click,
    not on every panel redraw. Run it again after editing the vertex group to
    update the cached state."""

    bl_idname = "object.refresh_full_pin_state"
    bl_label = "Refresh"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_RefreshFullPinState.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore
    # [feature] prop:OBJECT_OT_RefreshFullPinState.pin_index
    pin_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        from ...core.utils import pin_covers_all_vertices
        from ...core.uuid_registry import resolve_pin
        from ...models.groups import decode_vertex_group_identifier

        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_RefreshFullPinState.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}
        if not (0 <= self.pin_index < len(group.pin_vertex_groups)):
            # [feature] msg:OBJECT_OT_RefreshFullPinState.pin_index_out_of_range
            self.report({"ERROR"}, iface_("Pin index out of range"))
            return {"CANCELLED"}
        pin_item = group.pin_vertex_groups[self.pin_index]
        try:
            obj = resolve_pin(pin_item)
        except ValueError as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        _, vg_name = decode_vertex_group_identifier(pin_item.name)
        is_full = bool(
            obj is not None
            and obj.type == "MESH"
            and pin_covers_all_vertices(obj, vg_name)
        )
        pin_item.full_pin_checked = True
        pin_item.full_pin_cached = is_full
        redraw_all_areas(context)
        self.report(
            {"INFO"},
            iface_("Full pin: rest-pose tracking available")
            if is_full
            else iface_("Partial pin: rest-pose tracking unavailable"),
        )
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# "Re-capture all" support: enumerate every capturable pin across the active
# non-STATIC groups and drive the shared job from the coordinator in
# solver.py (which owns its own timer). The job machinery already processes
# a list of entries, so "all pins" is just a larger entry set.
# ---------------------------------------------------------------------------


def collect_capturable_pins(context, *, cheap: bool = False) -> list:
    """``(group_index, pin_index)`` for every pin in active non-STATIC,
    non-PDRD groups whose object can be captured.

    Mirrors the per-pin button gate: a mesh pin whose object has a deforming
    modifier stack, no TORQUE op, and (when ``cheap`` is False) no manual
    vertex-co fcurves. ``cheap=True`` skips the fcurve scan so the result is
    light enough for a panel poll; ``cheap=False`` is the accurate set used
    when actually starting the job.
    """
    from ...core.pin_follow import follows
    from ...core.uuid_registry import resolve_pin
    from ...models.groups import N_MAX_GROUPS, get_addon_data

    data = get_addon_data(context.scene)
    specs: list = []
    for gi in range(N_MAX_GROUPS):
        group = getattr(data, f"object_group_{gi}", None)
        if not group or not group.active or group.object_type in ("STATIC", "PDRD"):
            continue
        for pi, pin_item in enumerate(group.pin_vertex_groups):
            if follows(pin_item):
                continue
            try:
                obj = resolve_pin(pin_item)
            except ValueError:
                continue
            if obj is None or obj.type not in _CAPTURABLE_TYPES:
                continue
            if not pin_object_supports_capture(obj):
                continue
            if any(op.op_type == "TORQUE" for op in pin_item.operations):
                continue
            if not cheap and _pin_has_vertex_co_fcurves(pin_item):
                continue
            specs.append((gi, pi))
    return specs


def start_capture_for_pins(context, specs: list) -> tuple[bool, str]:
    """Build entries for each ``(group_index, pin_index)`` in *specs* and
    start the shared pin-capture job. Returns ``(ok, error_message)``."""
    errors: list = []
    entries = []
    for gi, pi in specs:
        entry = _build_entry(context.scene, gi, pi, errors)
        if entry is not None:
            entries.append(entry)
    if not entries:
        return False, (errors[0] if errors else iface_("No eligible pins to capture"))
    return _start_job(context, entries)


def advance_pin_capture(context) -> tuple[bool, bool, str]:
    """Tick the running pin capture once; returns ``(more, aborted, error)``."""
    if _capture_job.get("aborted"):
        return False, True, str(_capture_job.get("error", ""))
    more = _tick_job(context)
    if _capture_job.get("aborted"):
        return False, True, str(_capture_job.get("error", ""))
    return more, False, ""


def finalize_pin_capture(context) -> tuple[int, int]:
    """Write completed pin entries to PC2; returns ``(pins, frames)`` written."""
    return _finalize_job(context)


def cleanup_pin_capture(context) -> None:
    """Restore frame, resume suspended caches, and clear the job state."""
    _cleanup_after_job(context)


def scene_has_capturable_pin(context) -> bool:
    """Whether :func:`collect_capturable_pins` with ``cheap=True`` lists any.

    A poll asks on every redraw. Most pins are on objects nothing deforms, so
    each object is looked at before its pins are, and one pin is enough.
    """
    from ...core.pin_follow import follows
    from ...core.uuid_registry import get_object_by_uuid
    from ...models.groups import iterate_active_object_groups

    supports: dict = {}
    for group in iterate_active_object_groups(context.scene):
        if group.object_type in ("STATIC", "PDRD"):
            continue
        for pin_item in group.pin_vertex_groups:
            uid = pin_item.object_uuid
            if not uid:
                continue
            can = supports.get(uid)
            if can is None:
                can = supports[uid] = pin_object_supports_capture(get_object_by_uuid(uid))
            if can and not follows(pin_item) and all(
                    op.op_type != "TORQUE" for op in pin_item.operations):
                return True
    return False


def collect_pins_with_captured_anim(context) -> list:
    """``(group_index, pin_index)`` for every pin in active non-STATIC groups
    that currently holds a captured-deformation cache. Used by "Clear All
    Deformations" (and its poll)."""
    from ...models.groups import N_MAX_GROUPS, get_addon_data

    data = get_addon_data(context.scene)
    specs: list = []
    for gi in range(N_MAX_GROUPS):
        group = getattr(data, f"object_group_{gi}", None)
        if not group or not group.active or group.object_type == "STATIC":
            continue
        for pi, pin_item in enumerate(group.pin_vertex_groups):
            if pin_has_captured_anim(pin_item):
                specs.append((gi, pi))
    return specs


def drop_captured_flag(pin_item) -> None:
    """The flag side of clearing a pin's capture, for a pin whose file is
    already gone: the flag, and the embedded-move sentinel when the pin has
    no keyframes of its own."""
    from .pin_ops import _remove_embedded_move_ops

    pin_item.has_captured_anim = False
    if not _pin_has_vertex_co_fcurves(pin_item):
        _remove_embedded_move_ops(pin_item)


def clear_captured_pin(context, group_index: int, pin_index: int) -> bool:
    """Drop one pin's captured-deformation cache, clear its
    ``has_captured_anim`` flag, and (when the pin carries no manual vertex-co
    fcurves) remove the EMBEDDED_MOVE sentinel. Returns True if a pin was
    cleared. Mirrors ``OBJECT_OT_ClearPinDeformation.execute`` for the
    batch "Clear All Deformations" path. A cache file that cannot be deleted
    raises ``OSError`` with the pin left as it was."""
    from ...core.uuid_registry import resolve_pin
    from ...models.groups import decode_vertex_group_identifier
    from .pin_ops import _remove_embedded_move_ops

    group = get_group_from_index(context.scene, group_index)
    if group is None or not (0 <= pin_index < len(group.pin_vertex_groups)):
        return False
    pin_item = group.pin_vertex_groups[pin_index]
    try:
        obj = resolve_pin(pin_item)
    except ValueError:
        return False
    if obj is None or obj.type not in _CAPTURABLE_TYPES:
        return False
    _, vg_name = decode_vertex_group_identifier(pin_item.name)
    if not vg_name:
        return False
    if not pin_capture_held_elsewhere(pin_item):
        remove_pin_anim_pc2(obj, vg_name)
    pin_item.has_captured_anim = False
    if not _pin_has_vertex_co_fcurves(pin_item):
        _remove_embedded_move_ops(pin_item)
    return True


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


def write_pin_animation(group, pin_item, obj, vg_name: str, positions,
                        *, object_name: str) -> int:
    """Drive a pin through a per-frame sequence of mesh vertex positions.

    The cache Capture Deformation writes for a mesh that a deformer moves
    through ``positions``, written directly: no deformer is needed, and
    nothing waits on the event loop a capture advances on. Row ``k`` of
    ``positions`` is the pose ``k`` frames after the solve's starting frame,
    each holding EVERY vertex of the mesh in its own coordinates; the
    object's transform is applied as a capture applies it. The Python API's
    ``Pin.set_animation`` and the MCP tool ``set_pin_animation`` both write
    through here. Returns the number of frames written, and raises
    ``ValueError`` naming what refuses it.
    """
    from ...core.encoder.pin import _get_pin_indices
    from ...core.pc2 import write_pin_anim_pc2
    from ...models.groups import rigid_pin_refusal
    from .pin_ops import _ensure_embedded_move_op
    from .static_deform_ops import capture_clear_refusal

    # Writing a capture is the mirror of clearing one: a bake, a capture, an
    # encode, Render Animation and a Resolve run read the captures across
    # timer ticks, and a running capture of this pin writes its own cache over
    # this one when it ends, so the animation reported written would not be
    # the one the pin keeps.
    refusal = capture_clear_refusal()
    if refusal:
        raise ValueError(refusal)

    if obj is None or obj.type != "MESH":
        raise ValueError(
            f"Pin '{vg_name}': a captured animation drives a mesh, and "
            f"'{object_name}' is not one"
        )
    if group.object_type == "STATIC":
        raise ValueError(
            f"'{obj.name}' is in a STATIC group, whose motion is its own "
            "transform or a Capture Deformation of the whole object"
        )
    refusal = rigid_pin_refusal(group, iface_("captured animation"))
    if refusal is not None:
        raise ValueError(refusal)
    from ...core.pin_follow import other_motion_refusal

    refusal = other_motion_refusal(pin_item)
    if refusal:
        raise ValueError(refusal)
    if any(op.op_type == "TORQUE" for op in pin_item.operations):
        raise ValueError(
            f"Pin '{vg_name}' on '{obj.name}': torque cannot be combined "
            "with captured embedded animation"
        )
    if _pin_has_vertex_co_fcurves(pin_item):
        raise ValueError(
            f"Pin '{vg_name}' on '{obj.name}' has manual vertex keyframes; "
            "delete them first so one animation source drives the pin"
        )
    try:
        frames = np.asarray(positions, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"positions is not an array of numbers: {exc}") from None
    n_verts = len(obj.data.vertices)
    if frames.ndim != 3 or frames.shape[1:] != (n_verts, 3):
        raise ValueError(
            f"positions must be (n_frames, {n_verts}, 3) for '{obj.name}', "
            f"got {frames.shape}"
        )
    if frames.shape[0] < 2:
        raise ValueError("positions needs at least two frames to animate")
    if not np.all(np.isfinite(frames)):
        raise ValueError("positions contains a non-finite value")
    pinned = np.asarray(_get_pin_indices(obj, vg_name), dtype=np.int64)
    if pinned.size == 0:
        raise ValueError(f"Pin '{vg_name}' on '{obj.name}' holds no vertex")
    # The capture's own sampling (_sample_pin_frame_world): solver world
    # space, zup_to_yup @ matrix_world @ co.
    m = (np.array(zup_to_yup(), dtype=np.float64).reshape(4, 4)
         @ np.array(obj.matrix_world, dtype=np.float64).reshape(4, 4))
    world = frames[:, pinned, :] @ m[:3, :3].T + m[:3, 3]
    from ...core.pc2 import pin_anim_key_clash, pin_anim_name_refusal
    bad_name = pin_anim_name_refusal(vg_name)
    if bad_name:
        raise ValueError(f"Pin '{vg_name}' on '{obj.name}': {bad_name}")
    other = pin_anim_key_clash(obj, vg_name)
    if other:
        raise ValueError(
            f"Pin '{vg_name}' on '{obj.name}' would keep its animation in the "
            f"same file as pin '{other}'; rename one of them"
        )
    from ...core.pc2 import written_capture_record

    # Row 0 is the pose at the starting frame in force now, placed with the
    # transform the object has now; the record keeps both, and the encoder
    # refuses the animation once either changes.
    write_pin_anim_pc2(
        obj, vg_name, world.astype(np.float32), written_capture_record(obj),
    )
    pin_item.has_captured_anim = True
    _ensure_embedded_move_op(pin_item)
    return int(frames.shape[0])


classes = (
    OBJECT_OT_CapturePinDeformation,
    OBJECT_OT_ClearPinDeformation,
    OBJECT_OT_RefreshFullPinState,
    SOLVER_OT_PinCaptureAbort,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(classes)
