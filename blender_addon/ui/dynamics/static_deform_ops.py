# File: static_deform_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Capture Deformation: sample Blender's depsgraph for a STATIC mesh
# collider whose modifier stack deforms vertices (Armature, MeshDeform,
# Lattice, shape keys, ...), and store the per-frame absolute vertex
# positions in solver world space as a static-deform PC2 sidecar.
#
# Surfaced as a per-object button on STATIC group rows: deformation is
# only meaningful for STATIC colliders, so there's no top-level
# "Capture All" button: the per-group placement is the source of truth.
#
# The operator runs modally on a timer (matches the bake_ops modal
# pattern so Blender's main thread stays responsive across long
# captures, and the user can cancel mid-job). The capture writes the
# new PC2 namespace in core/pc2.py (``_staticdeform`` keys); the
# encoder picks it up on the next upload.

import time

import bpy  # pyright: ignore
import numpy as np

from bpy.types import Operator  # pyright: ignore
from ...i18n.text import iface_

from ...core import encode_progress, stepped
from ...core.pc2 import (
    CAPTURE_SAMPLED,
    capture_record_for,
    display_only_modifier_names,
    remove_static_deform_pc2,
    resume_mesh_cache_display,
    stage_static_deform,
    static_deform_pc2_key,
    suspend_mesh_cache_display,
)
from ...core.op_reports import told
from ...core.transform import zup_to_yup
from ...core.utils import (
    attach_modal,
    is_deforming_static_object,
    own_timer_event,
    redraw_all_areas,
)
from .utils import get_group_from_index, unregister_classes
from . import capture_end, job_scene
from .job_outcomes import (
    STATIC_CAPTURE,
    clear_outcome,
    record_canceled,
    report_outcome,
)
from ...core.availability import refuse_when_unavailable


# ---------------------------------------------------------------------------
# Job state (module-level singleton, mirrors the bake_ops pattern)
# ---------------------------------------------------------------------------

_capture_job: dict = {
    "active": False,
    "aborted": False,
    # Each entry: {"obj_uuid", "obj_name", "n_verts", "frame_start",
    # "frame_end", "range_source", "frames": ndarray, "frames_done"}.
    # Per-entry frame range so two objects with independent deformer
    # chains each capture only the frames their own animation covers.
    "objects": [],
    "object_cursor": 0,    # index of the entry read next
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
    # What follows the last frame, in steps (see capture_end).
    **capture_end.fresh(),
}


def _reset_job() -> None:
    _capture_job.update({
        "active": False,
        "aborted": False,
        "objects": [],
        "object_cursor": 0,
        "total_frames_processed": 0,
        "total_frames": 0,
        "saved_frame": 1,
        "saved_subframe": 0.0,
        "scene_uid": 0,
        "status": "",
        "error": "",
        "suspended_caches": {},
        **capture_end.fresh(),
    })


def interrupt_capture_for_undo() -> None:
    """An undo or redo rewinds the scene a running capture is reading (the
    frame, and the rows it records), so the job ends and writes nothing."""
    if _capture_job.get("active") and not _capture_job.get("aborted"):
        _capture_job["aborted"] = True
        _capture_job["error"] = iface_(
            "The capture was stopped by an undo or redo; nothing was written."
        )


def is_capture_running() -> bool:
    """True while a Capture Deformation job is in flight."""
    return bool(_capture_job.get("active"))


def capture_refusal(kind: str) -> str:
    """Why a job of *kind* ("STATIC" or "PIN" capture, "BAKE", or "OTHER"
    for anything else that must not start beside one, such as a mesh edit or
    Render Animation) cannot start because a job is running, or "" when no
    running job stands in its way. Only a job of the same kind is called
    "another" one.

    A static capture, a pin capture and a bake all step the scene's current
    frame and read the depsgraph, so a capture never starts beside any of
    them; Re-capture All runs through the same two capture jobs. A bake
    never starts beside a capture either: it deletes the deformers above
    each baked object's solver cache, and a capture still walking the
    timeline would record the undeformed mesh from then on. None of the
    three starts while a Transfer or a Run is encoding the scene across
    timer ticks, which would change it between the geometry and the
    parameters (the other direction is :func:`scene_job_refusal`). A
    capture does not start while a fetch or a running simulation brings
    frames, which would give an object it records a shown cache. The capture and
    bake buttons' polls and the start functions read this one function, so
    a button is greyed out exactly when pressing it would be refused.
    """
    from .bake_ops import is_bake_running
    from .pin_capture_ops import is_pin_capture_running

    static_running = is_capture_running()
    pin_running = is_pin_capture_running()
    if kind not in ("STATIC", "PIN", "BAKE", "OTHER"):
        raise ValueError(f"capture_refusal: unknown job kind {kind!r}")
    # An operator running in slices reads or writes the meshes between ticks.
    refusal = stepped.refusal()
    if refusal:
        return refusal
    if kind == "BAKE":
        if is_bake_running():
            return iface_("Another bake job is in progress")
    elif kind != "OTHER" and (static_running if kind == "STATIC" else pin_running):
        return iface_("Another Capture Deformation job is in progress")
    if pin_running:
        return iface_("Pin-deformation capture is in progress; wait for it to finish")
    if static_running:
        return iface_("Static-collider capture is in progress; wait for it to finish")
    if is_bake_running():
        return iface_("A bake is in progress; wait for it to finish")
    if encode_progress.is_active():
        return iface_("The scene is being encoded; wait for it to finish")
    # Render Animation steps the current frame too, and each of the jobs
    # above restores the frame it found when it ends.
    from ..debug_ops import is_render_anim_running

    if is_render_anim_running():
        return iface_("Render Animation is in progress; wait for it to finish")
    if kind in ("STATIC", "PIN"):
        # A capture hides each recorded object's solver cache so that it
        # records the deformers; a frame applied meanwhile to an object with
        # no cache yet gives it a shown one, recorded from then on. Run,
        # Resume and Fetch All refuse the other way round
        # (``frame_delivery_refusal``), as they do for a bake.
        from ..solver import frames_arriving_refusal

        refusal = frames_arriving_refusal()
        if refusal:
            return refusal
    return _resolve_refusal()


def capture_start_refusal(kind: str) -> str:
    """:func:`capture_refusal` for a capture asked for from outside, which
    the passes and a graph's run also refuse between their steps. A job's
    later phase asks :func:`capture_refusal` alone: the step that started it
    has been answered by then."""
    from ...nodes import passes

    return passes.step_refusal() or capture_refusal(kind)


def _resolve_refusal() -> str:
    """Why a job that reads the scene's meshes cannot start while Resolve
    Intersections or Resolve All moves them, or ""."""
    from ...mesh_ops.intersection_ops import get_busy

    if get_busy() is not None:
        return iface_("Resolving intersections is in progress; wait for it to finish")
    return ""


def scene_job_refusal() -> str:
    """Why the scene cannot be encoded for the server now, or "".

    A bake is turning each object's solve into keyframes and takes the object
    out of its group when it ends, and a capture is replacing the recorded
    deformations the payload carries, so what an encode reads mid-job is
    neither the scene before it nor the one after. Render Animation steps the
    frame the encode reads the poses at, between its stages. Transfer,
    Transfer without Build and Update Params read this, in their polls and in
    their MCP tools. So does another encode, which uploads in its place. An
    operator running in slices may be between two objects it rewrites.
    """
    from ...nodes import passes

    refusal = passes.step_refusal("transfer_data") or stepped.refusal() or _scene_readers_refusal()
    if refusal:
        return refusal
    if encode_progress.is_active():
        return iface_("The scene is being encoded; wait for it to finish")
    return ""


def _scene_readers_refusal() -> str:
    """Why the scene is not what it will be when a job that steps the frame
    or rewrites the poses ends, or "": a bake, a capture, Render Animation
    or a Resolve run."""
    from .bake_ops import is_bake_running
    from .pin_capture_ops import is_pin_capture_running
    from ..debug_ops import is_render_anim_running

    if is_bake_running():
        return iface_("A bake is in progress; wait for it to finish")
    if is_capture_running():
        return iface_("Static-collider capture is in progress; wait for it to finish")
    if is_pin_capture_running():
        return iface_("Pin-deformation capture is in progress; wait for it to finish")
    if is_render_anim_running():
        return iface_("Render Animation is in progress; wait for it to finish")
    return _resolve_refusal()


def capture_clear_refusal() -> str:
    """Why a recorded deformation cannot be deleted now, or "".

    A bake, a capture, an encode, Render Animation and a Resolve run read the
    captures across timer ticks (``capture_refusal("OTHER")``). A fetch, a
    simulation and a Run's start write the solver caches and the shapes, not
    the captures, so they do not stand in the way. Clear All Deformations and
    clearing one object's capture, as buttons and as MCP tools, read this.
    The passes and a graph's run refuse it between their steps.
    """
    from ...nodes import passes

    return passes.step_refusal() or capture_refusal("OTHER")


def poll_capture_clear(cls) -> bool:
    """The poll of a button that deletes a capture: false, with the reason as
    its poll message, while :func:`capture_clear_refusal` refuses."""
    refusal = capture_clear_refusal()
    if refusal:
        cls.poll_message_set(refusal)
        return False
    return True


def frame_walk_refusal() -> str:
    """Why a button that reads the timeline's current frame is refused, or "".

    A bake, a capture and Render Animation step the scene's current frame
    across timer ticks, so a keyframe, a checkpoint or a map sample made from
    "the current frame" meanwhile lands on a frame nobody chose. Add Keyframe
    on a dynamic parameter or an invisible collider, Add on a velocity
    keyframe or a save checkpoint, and Add Map Sample poll on this, as Make
    Keyframe on a pin does. The MCP tools of the same names take their frame
    as an argument and are not subject to it. A Resolve run and a Run the
    server has not yet taken up move or put back the shapes a pin's keyframe
    records.
    """
    from ..debug_ops import is_render_anim_running

    if is_render_anim_running():
        return iface_("Render Animation is stepping the frame; wait for it to finish")
    refusal = _scene_readers_refusal()
    if refusal:
        return refusal
    from ..solver import run_start_refusal

    return run_start_refusal()


def poll_timeline_idle(cls) -> bool:
    """The poll of an operator that reads the timeline's current frame."""
    refusal = frame_walk_refusal()
    if refusal:
        cls.poll_message_set(refusal)
        return False
    return True


def show_suspended_caches_for_save(shown: bool) -> None:
    """Show (*shown*) or hide again the ContactSolverCache modifiers a
    running capture has hidden.

    The panel stays live while a capture runs, so the file can be saved
    mid-job. The save brackets its write with ``True`` then ``False``: the
    file records each modifier as it was before the capture, and the job
    goes on sampling the deformers alone.
    """
    from ...core.uuid_registry import get_object_by_uuid
    from .pin_capture_ops import _capture_job as pin_job

    for job in (_capture_job, pin_job):
        for uid, prior in job.get("suspended_caches", {}).items():
            # None: the capture hid nothing on this object.
            if prior is None:
                continue
            obj = get_object_by_uuid(uid)
            if shown:
                resume_mesh_cache_display(obj, prior)
            else:
                suspend_mesh_cache_display(obj)


def show_caches_left_hidden() -> None:
    """Show the caches a capture hid that no running capture holds hidden.

    Run after an undo, a redo and a file load: an undo step recorded while a
    capture ran holds the hidden flag, and going back to it after the job
    ended would show the object without its solve.
    """
    from ...core.pc2 import HIDDEN_CACHE_MARK
    from ...core.uuid_registry import get_object_by_uuid
    from .pin_capture_ops import _capture_job as pin_job

    held = {
        get_object_by_uuid(uid)
        for job in (_capture_job, pin_job)
        for uid, prior in job.get("suspended_caches", {}).items()
        if prior
    }
    for obj in bpy.data.objects:
        if HIDDEN_CACHE_MARK in obj and obj not in held:
            resume_mesh_cache_display(obj, True)


def capture_progress_snapshot() -> tuple[int, int, str, int]:
    """(done_frames, total_frames, status_line, object_count) for the UI."""
    return (
        int(_capture_job.get("total_frames_processed", 0)),
        int(_capture_job.get("total_frames", 0)),
        str(_capture_job.get("status", "")),
        len(_capture_job.get("objects", [])),
    )


# ---------------------------------------------------------------------------
# Per-object capture: walk frame_start..frame_end on a timer
# ---------------------------------------------------------------------------


def _frame_to_world_solver(eval_obj, local: np.ndarray) -> np.ndarray:
    """Place one frame's object-local vertex positions in solver world space.

    Composes ``zup_to_yup * eval_obj.matrix_world * local[i]`` in one numpy
    matmul, so per-frame cost is O(n_verts) with no Python loop. Returns
    ``(n_verts, 3)`` float32 in solver coordinates.
    """
    co = np.asarray(local, dtype=np.float64)
    n = co.shape[0]
    mw = np.array(eval_obj.matrix_world, dtype=np.float64).reshape(4, 4)
    z2y = np.array(zup_to_yup(), dtype=np.float64).reshape(4, 4)
    m = z2y @ mw
    homog = np.concatenate([co, np.ones((n, 1), dtype=np.float64)], axis=1)
    world = (homog @ m.T)[:, :3]
    return world.astype(np.float32, copy=False)


def _max_keyframe_of(id_block) -> int | None:
    """Largest keyframe frame across the F-curves that animate *id_block*.

    Read from the slot *id_block* is assigned (``get_id_fcurves``): an action
    shared with another ID holds that ID's keys under its own slot, and they
    do not move this one. Returns ``None`` when it has no keyframes.
    """
    from ...core.utils import get_id_fcurves, keyframe_frames

    max_f = None
    for fc in get_id_fcurves(id_block):
        frames = keyframe_frames(fc)
        if len(frames):
            # Truncation never reorders, so the largest frame truncates to the
            # largest of the truncated frames.
            f = int(frames.max())
            if max_f is None or f > max_f:
                max_f = f
    return max_f


def _collect_influencing_ids(obj, _seen=None) -> list:
    """Every animated ID that can change *obj*'s depsgraph-evaluated mesh.

    Walks (1) the object's own animation_data, (2) its shape-keys
    animation_data, (3) every parent in the chain, (4) the surface a Hair
    Curves object is attached to, (5) every modifier's ``.object`` target
    recursively. Cycle-protected via ``_seen``
    (id-keyed). Covers the common deformers: Armature on a parent or
    self, MeshDeform / SurfaceDeform / Lattice / Hook with their own
    animated cages, shape keys driven by an action. Does NOT walk
    drivers, constraints, or geometry-nodes Scene-Time inputs; those
    contribute nothing and the capture falls back to the solver's global
    frame count (see ``_effective_frame_range``).
    """
    if _seen is None:
        _seen = set()
    out: list = []
    if obj is None or id(obj) in _seen:
        return out
    _seen.add(id(obj))
    ad = getattr(obj, "animation_data", None)
    if ad is not None and ad.action is not None:
        out.append(obj)
    data = getattr(obj, "data", None)
    if data is not None:
        sk = getattr(data, "shape_keys", None)
        if sk is not None:
            sk_ad = getattr(sk, "animation_data", None)
            if sk_ad is not None and sk_ad.action is not None:
                out.append(sk)
    parent = getattr(obj, "parent", None)
    if parent is not None:
        out.extend(_collect_influencing_ids(parent, _seen))
    # A Hair Curves object follows the surface it is attached to, which is
    # usually its parent as well but does not have to be.
    surface = getattr(data, "surface", None) if data is not None else None
    if surface is not None:
        out.extend(_collect_influencing_ids(surface, _seen))
    for mod in getattr(obj, "modifiers", []) or []:
        target = getattr(mod, "object", None)
        if target is not None:
            out.extend(_collect_influencing_ids(target, _seen))
    return out


def _sim_frame_count(scene) -> int | None:
    """The solver's global simulation frame count for *scene*.

    Reads ``state.frame_count`` (the "Frame Count" / "Number of frames
    for simulation" param). Returns ``None`` when the addon state isn't
    available yet (during register / fresh load_post), so callers can
    fall back.
    """
    from ...models.groups import get_addon_data, has_addon_data
    if not has_addon_data(scene):
        return None
    return int(get_addon_data(scene).state.frame_count)


def _effective_frame_range(scene, obj) -> tuple[int, int, str]:
    """Pick the [frame_start, frame_end] to capture for *obj*.

    Lower bound is always the solve's starting frame (see
    ``resolve_start_frame``), so cache index 0 aligns with solver time 0. The
    encoders rely on exactly that: ``static_deform_animation`` and the pin
    cache both time row ``k`` at ``k / fps``, which is only correct if the
    capture and the solve share one origin. The upper bound depends on how the
    motion is authored:

      - Keyframed deformers (Armature, Lattice, shape keys, animated
        Geometry Nodes inputs): the highest keyframe across every
        influencing ID's own action slot (another slot of a shared action
        animates another ID). The motion settles at its last key, so
        capturing past it would burn frames on a static pose, and the
        viewport timeline being shrunk doesn't truncate the cache.
      - Procedural motion with no detectable keyframes (Geometry Nodes
        driven by Scene Time, drivers, constraints): there's no settle
        point to read, so the capture is bounded by the solver's global
        frame count (``state.frame_count``), exactly the number of
        frames the simulation will consume from the cache. Only when
        the addon state is unavailable do we fall back to
        ``scene.frame_end``.
    """
    # Fall back to frame 1 when the state is not registered yet, matching
    # ``_sim_frame_count``'s guard below: this helper is reached from panel
    # draw paths that can run during register / fresh load_post.
    from ...core.encoder import resolve_start_frame_or_default
    frame_start = resolve_start_frame_or_default(scene)
    max_kf = None
    for animated in _collect_influencing_ids(obj):
        f = _max_keyframe_of(animated)
        if f is not None and (max_kf is None or f > max_kf):
            max_kf = f
    if max_kf is None:
        # No detectable keyframes: procedural motion (Geometry Nodes
        # on Scene Time, drivers, constraints). Bound the capture by the
        # solver's frame count, not the viewport timeline's frame_end.
        n_sim = _sim_frame_count(scene)
        if n_sim is not None and n_sim > 0:
            frame_end = frame_start + n_sim - 1
            return frame_start, frame_end, iface_("simulation frame count ({count})").format(count=n_sim)
        return frame_start, int(scene.frame_end), iface_("scene.frame_end (state unavailable)")
    frame_end = max(max_kf, frame_start)
    return frame_start, frame_end, iface_("last keyframe ({frame})").format(frame=max_kf)


def _build_entries(scene, objects: list, error_collector: list) -> list:
    """Validate each candidate and return job entries ready to capture.

    Each entry pre-allocates the (n_frames, n_verts, 3) buffer and
    records the bind topology vertex count for the per-frame stability
    check. Per-entry frame ranges so two objects with independent
    deformer chains each capture only the frames their own animation
    needs.
    """
    from ...core.uuid_registry import get_or_create_object_uuid

    entries = []
    for obj in objects:
        if obj is None or obj.type != "MESH":
            continue
        uuid = get_or_create_object_uuid(obj)
        if not uuid:
            error_collector.append(
                iface_("'{name}' has no UUID (library-linked?); skipped").format(name=obj.name)
            )
            continue
        n_verts = len(obj.data.vertices)
        if n_verts == 0:
            error_collector.append(iface_("'{name}' has no vertices; skipped").format(name=obj.name))
            continue
        frame_start, frame_end, range_source = _effective_frame_range(scene, obj)
        n_frames = frame_end - frame_start + 1
        if n_frames <= 0:
            error_collector.append(
                iface_("'{name}' frame range is empty (start={start}, end={end})").format(
                    name=obj.name, start=frame_start, end=frame_end
                )
            )
            continue
        too_big = capture_size_refusal(obj.name, n_frames, n_verts)
        if too_big:
            error_collector.append(too_big)
            continue
        entries.append({
            "obj_uuid": uuid,
            "obj_name": obj.name,
            "n_verts": n_verts,
            "frame_start": frame_start,
            "frame_end": frame_end,
            "range_source": range_source,
            "frames": np.empty((n_frames, n_verts, 3), dtype=np.float32),
            "frames_done": 0,
        })
    return entries


# What one capture may hold in memory: every frame of every captured vertex
# is kept until the job ends. A scene whose frame count was typed with too
# many digits asks for far more than the machine has, and the allocation
# below is made before the first frame is read.
MAX_CAPTURE_BYTES = 4 * 1024**3


def capture_size_refusal(name: str, n_frames: int, n_points: int) -> str:
    """Why a capture of *n_points* points over *n_frames* frames is too big
    to hold in memory, or ""."""
    size = n_frames * n_points * 3 * 4
    if size <= MAX_CAPTURE_BYTES:
        return ""
    return iface_(
        "'{name}': capturing {points} point(s) over {frames} frame(s) needs "
        "{size:.1f} GiB, and a capture may hold {cap:.0f} GiB. Shorten the "
        "frame range"
    ).format(name=name, points=n_points, frames=n_frames,
             size=size / 1024**3, cap=MAX_CAPTURE_BYTES / 1024**3)


def unevaluated_refusal(obj, depsgraph, frame: int) -> str:
    """Why *obj* cannot be sampled at *frame*, or "".

    Blender does not evaluate an object disabled in viewports: it reads as its
    unmodified mesh at every frame, so a capture of it recorded no motion and
    replaced the capture that was there. Asked per frame, since the switch can
    be keyframed.
    """
    if obj.evaluated_get(depsgraph).is_evaluated:
        return ""
    if obj.name not in depsgraph.view_layer.objects:
        return iface_(
            "'{name}' is not in this view layer (its collection is excluded), "
            "so its deformation cannot be read. Include the collection and "
            "capture again."
        ).format(name=obj.name)
    return iface_(
        "'{name}' is disabled in viewports at frame {frame}, so its "
        "deformation cannot be read. Enable it and capture again."
    ).format(name=obj.name, frame=frame)


def _process_one_frame(context, depsgraph, entry, frame: int, reader) -> tuple[bool, str]:
    """Capture one frame of one object's deformed mesh into ``entry``.

    *reader* is the slice's (``capture_end.slice_of_frames``).
    Returns ``(ok, reason)``. ``ok == False`` aborts the whole job: a
    topology mismatch mid-capture is unrecoverable (the PC2 reader
    assumes a fixed vertex count per file).
    """
    from ...core.uuid_registry import get_object_by_uuid

    obj = get_object_by_uuid(entry["obj_uuid"])
    if obj is None:
        return False, iface_("'{name}' disappeared during capture").format(name=entry['obj_name'])
    refusal = unevaluated_refusal(obj, depsgraph, frame)
    if refusal:
        return False, refusal
    # The SAME evaluation the encoder and the pin capture read (display-only
    # modifiers hidden, a count-changing stack cut where the output cache
    # sits), so an Armature or Lattice in front of a Subdivision is captured
    # on the base cage the solver builds the collider from, and the modifiers
    # after the cut run on top of the cache on display.
    local = reader.points(
        obj, entry["obj_uuid"], context, display_only_modifier_names(obj, "STATIC"), frame)
    if local is None:
        return False, (
            iface_(
                "'{name}': a modifier changes the vertex count at frame "
                "{frame} in front of the cache, where only a modifier the "
                "add-on does not count as topology-changing can sit (a Fluid "
                "domain, an Ocean in Generate mode, or a Mesh Sequence Cache "
                "of different topology), so the collider cannot be captured. "
                "Remove or disable it and capture again."
            ).format(name=entry['obj_name'], frame=frame)
        )
    eval_obj = obj.evaluated_get(depsgraph)
    if entry["frames_done"] == 0:
        # The transform row 0 is placed with, which the capture's record
        # keeps: the encoder refuses the capture once it changes.
        entry["start_matrix"] = [list(row) for row in eval_obj.matrix_world]
    world = _frame_to_world_solver(eval_obj, local)
    if world.shape[0] != entry["n_verts"]:
        return False, (
            iface_(
                "'{name}' vertex count changed at frame {frame}: {actual} "
                "vs {expected} when the capture started. Edit the mesh "
                "only between captures, then retry."
            ).format(
                name=entry['obj_name'],
                frame=frame,
                actual=world.shape[0],
                expected=entry['n_verts'],
            )
        )
    entry["frames"][entry["frames_done"]] = world
    entry["frames_done"] += 1
    return True, ""


def _start_job(context, entries: list) -> tuple[bool, str]:
    refusal = capture_refusal("STATIC")
    if refusal:
        return False, refusal
    if not entries:
        return False, iface_("No deforming STATIC objects to capture")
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
            suspended[uid] = suspend_mesh_cache_display(get_object_by_uuid(uid))
    except BaseException:
        # No job exists yet to resume the ones already hidden.
        for uid, prior in suspended.items():
            resume_mesh_cache_display(get_object_by_uuid(uid), prior)
        raise
    _capture_job.update({
        "active": True,
        "aborted": False,
        "objects": entries,
        "object_cursor": 0,
        "total_frames_processed": 0,
        "total_frames": total,
        "saved_frame": int(scene.frame_current),
        "saved_subframe": float(scene.frame_subframe),
        "scene_uid": scene.session_uid,
        "status": iface_("Capturing..."),
        "error": "",
        "suspended_caches": suspended,
        **capture_end.fresh(),
    })
    return True, ""


def _tick_job(context, *, budget_ms: int = 40) -> bool:
    """Capture frames, then write what was captured beside the caches, until
    the per-tick budget expires. Returns ``True`` if more of either remains,
    ``False`` once :func:`_finalize_job` can put it in place, or when
    aborted/failed."""
    deadline = time.perf_counter() + budget_ms / 1000.0
    if _capture_job["finish"] is None:
        if _tick_frames(context, budget_ms=budget_ms):
            return True
        if _capture_job["aborted"]:
            return False
        capture_end.begin(_capture_job, capture_end.steps(
            (_staged(entry) for entry in _capture_job["objects"]),
            lambda: _restore(context)))
    elif not _still_wanted(context):
        return False
    return capture_end.advance(_capture_job, deadline)


def _still_wanted(context) -> bool:
    """False, with the job stopped for it, once the scene or a group is no
    longer the one the capture was started on."""
    # The scene change first: the group check below reads the active scene.
    reason = job_scene.changed(
        _capture_job["scene_uid"],
        iface_(
            "The active scene changed while the capture ran, so it was "
            "stopped; run it again on the scene it was started on"
        ),
    ) or left_group_refusal(context.scene, _capture_job["objects"])
    if reason:
        _capture_job["error"] = reason
        _capture_job["aborted"] = True
    return not _capture_job["aborted"]


def _tick_frames(context, *, budget_ms: int) -> bool:
    """Capture frames until the per-tick budget expires. Returns ``True``
    if more frames remain, ``False`` when complete or aborted/failed."""
    deadline = time.perf_counter() + budget_ms / 1000.0
    objects = _capture_job["objects"]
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
            entry = objects[_capture_job["object_cursor"]]
            _capture_job["object_cursor"] = (_capture_job["object_cursor"] + 1) % len(objects)
            if entry["frames_done"] >= entry["frames"].shape[0]:
                continue
            frame = entry["frame_start"] + entry["frames_done"]
            if frame != shown:
                scene.frame_set(frame)
                shown = frame
            depsgraph = context.evaluated_depsgraph_get()
            ok, reason = _process_one_frame(context, depsgraph, entry, frame, reader)
            if not ok:
                _capture_job["error"] = reason
                _capture_job["aborted"] = True
                return False
            _capture_job["total_frames_processed"] += 1
            _capture_job["status"] = (
                iface_("Capturing {name} [{done}/{total}] ({source})").format(
                    name=entry['obj_name'],
                    done=entry['frames_done'],
                    total=entry['frames'].shape[0],
                    source=entry['range_source'],
                )
            )
    return _capture_job["total_frames_processed"] < _capture_job["total_frames"]


def left_group_refusal(scene, entries: list) -> str:
    """Why a running capture must stop because an object left its group, or "".

    The panel and the MCP tools stay live while a capture runs, so an object
    can be removed from its group, its group deleted or turned into another
    type, or the group switched off. The recording would then land as a
    collider cache on an object that is no longer a collider, which nothing
    lists and the encoder does not read. The job ends instead, with this
    reason, and writes nothing.
    """
    from ...models.groups import iterate_active_object_groups

    held = {
        a.uuid
        for group in iterate_active_object_groups(scene)
        if group.object_type == "STATIC"
        for a in group.assigned_objects
    }
    for entry in entries:
        if entry["obj_uuid"] not in held:
            return iface_(
                "'{name}' is no longer in an active STATIC group, so its "
                "capture was stopped and nothing was written."
            ).format(name=entry["obj_name"])
    return ""


def _staged(entry):
    """The staged cache of *entry*, or None for one whose object is gone or
    whose frames are not all in: Capture Deformation is atomic per object."""
    from ...core.uuid_registry import get_object_by_uuid

    obj = get_object_by_uuid(entry["obj_uuid"])
    if obj is None or entry["frames_done"] < entry["frames"].shape[0]:
        return None
    return capture_end.staged(
        _capture_job, static_deform_pc2_key(obj),
        lambda: stage_static_deform(
            obj, entry["frames"],
            capture_record_for(
                entry["start_matrix"], entry["frame_start"], CAPTURE_SAMPLED,
            ),
        ))


def _finalize_job(context) -> tuple[int, int]:
    """Put the completed entries in the place of their caches.

    Returns ``(objects_written, total_frames_written)``.
    """
    objects_written = 0
    frames_written = 0
    for entry in _capture_job["objects"]:
        capture = _staged(entry)
        if capture is None:
            continue
        capture.commit()
        objects_written += 1
        frames_written += entry["frames"].shape[0]
    return objects_written, frames_written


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
    place, and reset the job singleton.

    The non-timer half of the modal teardown, factored out so the
    all-objects coordinator (which owns its own timer) can clean up the
    job after each phase without an operator instance.
    """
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
# Modal base (mirrors _ModalBakeBase, simpler because capture has no
# undo path: a captured PC2 is either fully written or never written)
# ---------------------------------------------------------------------------


class _ModalCaptureBase:
    """Shared modal loop for both per-object and all-object capture."""

    def _build_entries_for(self, context) -> list:
        raise NotImplementedError

    def execute(self, context):
        errors: list = []
        entries = self._build_entries_for(context)
        scene_entries = _build_entries(context.scene, entries, errors)
        if not scene_entries:
            msg = errors[0] if errors else iface_("No deforming STATIC objects to capture")
            told(self).report({"WARNING"}, msg)
            return {"CANCELLED"}
        ok, err = _start_job(context, scene_entries)
        if not ok:
            told(self).report({"WARNING"}, err)
            return {"CANCELLED"}
        clear_outcome(STATIC_CAPTURE)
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
                    report_outcome(self, STATIC_CAPTURE, "ERROR", err)
                else:
                    report_outcome(self, STATIC_CAPTURE, "INFO", iface_("Capture aborted"))
                return {"CANCELLED"}
            more = _tick_job(context)
            redraw_all_areas(context)
            if not more and not _capture_job["aborted"]:
                n_objs, n_frames = _finalize_job(context)
                self._teardown(context)
                from .overlay import apply_object_overlays
                apply_object_overlays()
                redraw_all_areas(context)
                report_outcome(
                    self, STATIC_CAPTURE, "INFO",
                    iface_("Captured {frames} frame(s) for {objects} object(s)").format(
                        frames=n_frames, objects=n_objs
                    ),
                )
                return {"FINISHED"}
            return {"RUNNING_MODAL"}
        except Exception as exc:  # noqa: BLE001 - must restore state
            # The teardown can raise too (its frame restore fails where the
            # tick did): the outcome is recorded all the same, and the
            # teardown's own error then propagates.
            try:
                self._teardown(context)
            finally:
                redraw_all_areas(context)
                report_outcome(self, STATIC_CAPTURE, "ERROR", iface_("Capture failed: {error}").format(error=exc))
            return {"CANCELLED"}

    def cancel(self, context):
        record_canceled(STATIC_CAPTURE)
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
# Per-object operator
# ---------------------------------------------------------------------------


# Credit: Animated character colliders were requested by poomnatt and
# carlosedubarreto, who supplied a test animation (GitHub discussion #15).
# [node] action.capture_static_deformation
# [feature] op:object.capture_static_deformation
@refuse_when_unavailable
class OBJECT_OT_CaptureStaticDeformation(_ModalCaptureBase, Operator):
    """Sample this object's depsgraph-evaluated mesh per frame and
    store it as a static-deform cache the solver consumes as kinematic
    collider geometry"""

    bl_idname = "object.capture_static_deformation"
    bl_label = "Capture Deformation"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_CaptureStaticDeformation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        refusal = capture_start_refusal("STATIC")
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return True

    def _build_entries_for(self, context) -> list:
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None or group.object_type != "STATIC":
            return []
        idx = group.assigned_objects_index
        if not (0 <= idx < len(group.assigned_objects)):
            return []
        from ...core.uuid_registry import resolve_assigned
        assigned = group.assigned_objects[idx]
        obj = resolve_assigned(assigned)
        if obj is None or obj.type != "MESH":
            return []
        if not is_deforming_static_object(obj, context):
            return []
        return [obj]


# ---------------------------------------------------------------------------
# Cache-clear operator (drops one object's static-deform PC2 + memory)
# ---------------------------------------------------------------------------


# [node] action.clear_static_deformation
# [feature] op:object.clear_static_deformation
@refuse_when_unavailable
class OBJECT_OT_ClearStaticDeformation(Operator):
    """Delete this object's static-deform cache (PC2 file + in-memory copy)"""

    bl_idname = "object.clear_static_deformation"
    bl_label = "Clear Deformation Cache"
    bl_options = {"UNDO"}

    # [feature] prop:OBJECT_OT_ClearStaticDeformation.group_index
    group_index: bpy.props.IntProperty(options={'HIDDEN'})  # pyright: ignore

    @classmethod
    def poll(cls, context):
        # The encoder reads the captures across timer ticks, and the other
        # jobs that do read their files hold them: a capture deleted under
        # one is gone from what it already started on.
        return poll_capture_clear(cls)

    def execute(self, context):
        from ...core.uuid_registry import resolve_assigned
        scene = context.scene
        group = get_group_from_index(scene, self.group_index)
        if group is None:
            # [feature] msg:OBJECT_OT_ClearStaticDeformation.group_not_found
            self.report({"ERROR"}, iface_("Group not found"))
            return {"CANCELLED"}
        idx = group.assigned_objects_index
        if not (0 <= idx < len(group.assigned_objects)):
            # [feature] msg:OBJECT_OT_ClearStaticDeformation.no_object_selected
            self.report({"ERROR"}, iface_("No object selected"))
            return {"CANCELLED"}
        assigned = group.assigned_objects[idx]
        obj = resolve_assigned(assigned)
        if obj is None or obj.type != "MESH":
            # [feature] msg:OBJECT_OT_ClearStaticDeformation.object_not_found
            self.report({"ERROR"}, iface_("Object not found"))
            return {"CANCELLED"}
        try:
            remove_static_deform_pc2(obj)
        except OSError as exc:
            # [feature] msg:OBJECT_OT_ClearStaticDeformation.the_deformation_cache_of_could_not
            self.report({"ERROR"}, iface_(
                "The deformation cache of '{name}' could not be deleted and is "
                "still used: {error}"
            ).format(name=obj.name, error=exc))
            return {"CANCELLED"}
        from .overlay import apply_object_overlays
        apply_object_overlays()
        redraw_all_areas(context)
        # [feature] msg:OBJECT_OT_ClearStaticDeformation.cleared_deformation_cache_for
        self.report({"INFO"}, iface_("Cleared deformation cache for '{name}'").format(name=obj.name))
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Abort button (matches the bake_ops pattern: flips the job flag and the
# modal loop notices on its next tick)
# ---------------------------------------------------------------------------


# [node] action.abort_static_deformation_capture
# [feature] op:solver.capture_abort
@refuse_when_unavailable
class SOLVER_OT_CaptureAbort(Operator):
    """Abort the running Capture Deformation job"""

    bl_idname = "solver.capture_abort"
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
# UI poll helpers (used by panels.py to gate the per-object button)
# ---------------------------------------------------------------------------


def object_needs_deformation_capture(obj, context) -> bool:
    """Public predicate the UI uses to decide whether to show the button.

    Called from panel ``draw()``, so it must stay cheap and write-free: it
    runs the declarative tiers of ``is_deforming_static_object``
    (``allow_eval=False``, no depsgraph sampling / no scene mutation) plus
    cheap checks for a non-fcurve motion source and for animated mesh data, so
    the button stays reachable for parent/constraint/driver/NLA-driven statics
    and for a mesh only evaluating the timeline shows to deform, without
    stepping the scene on every redraw. The encoder runs the full
    depsgraph-backed gate at Transfer.
    """
    # Nothing on the object could move or reshape it, as on nearly every
    # collider: a panel redraw asks this of every one.
    if (obj is not None and obj.animation_data is None and obj.parent is None
            and not len(obj.constraints) and not len(obj.modifiers)):
        mesh = obj.data if obj.type == "MESH" else None
        if mesh is None or (mesh.animation_data is None and mesh.shape_keys is None):
            return False
    from ...core.utils import _has_nonfcurve_motion_source, has_animated_mesh_data
    return (
        is_deforming_static_object(obj, context, allow_eval=False)
        or _has_nonfcurve_motion_source(obj)
        or has_animated_mesh_data(obj)
    )


def static_capture_hint(obj, context) -> str | None:
    """The line the STATIC panel shows under Capture Deformation, or None.

    Draw-safe (declarative checks only). A mesh that changes SHAPE needs a
    capture to encode; motion from a parent, constraint, driver or NLA strip
    ships as sampled world transforms, so a capture of it is optional; the
    object's own transform keyframes ship the same way and capture does not
    apply to them. An object with a cache shows the cache instead, so this is
    asked only without one.
    """
    from ...core.utils import (
        has_animated_mesh_data,
        has_transform_fcurves,
        static_mesh_deforms,
    )

    if obj is None:
        return None
    if static_mesh_deforms(obj, context, allow_eval=False):
        return "Deforming modifier detected; capture to encode"
    if has_animated_mesh_data(obj):
        return "Animated mesh data detected; capture if it moves the mesh"
    if object_needs_deformation_capture(obj, context):
        return (
            "Parent or constraint motion transfers automatically; capture is "
            "optional"
        )
    if has_transform_fcurves(obj):
        return "Keyframe animation transfers automatically; capture is for deformers"
    return None


def object_has_deformation_cache(obj) -> bool:
    """True if *obj* already has a static-deform PC2 on disk or in memory."""
    if obj is None:
        return False
    from ...core.pc2 import has_static_deform_animation
    return has_static_deform_animation(obj)


def object_deformation_frame_count(obj) -> int:
    """Number of frames currently in *obj*'s static-deform cache (0 if absent)."""
    if obj is None:
        return 0
    from ...core.pc2 import get_static_deform_cache
    cache = get_static_deform_cache(obj)
    if cache is None:
        return 0
    return int(cache.shape[0])


# ---------------------------------------------------------------------------
# "Re-capture all" support: enumerate every deforming STATIC object across
# the active groups, and drive the shared job from a coordinator that owns
# its own timer (see SOLVER_OT_RecaptureAllDeformations in solver.py). The
# capture machinery already processes a list of entries, so "all" is just a
# different entry set fed through the same _build_entries / _start_job /
# _tick_job / _finalize_job path.
# ---------------------------------------------------------------------------


def collect_capturable_static_objects(context, *, allow_eval: bool = False) -> list:
    """Every deforming STATIC-group object that needs a deformation capture,
    deduplicated, in group/assignment order.

    ``allow_eval=False`` (default) uses the cheap, draw-safe predicate
    (:func:`object_needs_deformation_capture`, no depsgraph sampling), so it
    is callable from a panel poll. ``allow_eval=True`` uses the full
    depsgraph-backed gate (:func:`is_deforming_static_object`), matching the
    per-object Capture button, for the execute path.
    """
    from ...core.uuid_registry import resolve_assigned
    from ...models.groups import iterate_active_object_groups

    out: list = []
    seen: set = set()
    for group in iterate_active_object_groups(context.scene):
        if group.object_type != "STATIC":
            continue
        for assigned in group.assigned_objects:
            try:
                obj = resolve_assigned(assigned)
            except ValueError:
                continue
            if obj is None or obj.type != "MESH" or id(obj) in seen:
                continue
            needs = (
                is_deforming_static_object(obj, context)
                if allow_eval
                else object_needs_deformation_capture(obj, context)
            )
            if needs:
                seen.add(id(obj))
                out.append(obj)
    return out


def scene_has_capturable_static(context) -> bool:
    """The answer of :func:`_scene_has_capturable_static`, asked once per
    ``object_index`` block.

    A panel draw and an MCP status read ask every operator's poll, and the
    Re-capture All poll walks every object (22 ms for 2400); the same read
    asked it twice. Inside the block no object, modifier, animation or group
    is edited, so the answer holds until the block closes.
    """
    from ...core.uuid_registry import index_memo

    return index_memo(
        ("capturable_static", context.scene.as_pointer()),
        lambda: _scene_has_capturable_static(context),
    )


def _scene_has_capturable_static(context) -> bool:
    """Fast, stateless poll signal for "Re-capture All Deformations": True as
    soon as one active STATIC-group MESH object needs a deformation capture.

    Resolving every assigned STATIC object by UUID per redraw was the cost
    (~0.03ms each). So this scans ``bpy.data.objects``, passes over what is in
    no STATIC group (a UUID-set lookup) and asks the declarative "is this
    deforming" predicate of the rest. Equivalent result to
    :func:`collect_capturable_static_objects` (``allow_eval=False``); the
    full list builder used by ``execute`` still resolves per assignment.
    """
    import bpy
    from ...core.uuid_registry import get_object_uuid
    from ...models.groups import iterate_active_object_groups

    static_uuids = {
        getattr(assigned, "uuid", "")
        for group in iterate_active_object_groups(context.scene)
        if group.object_type == "STATIC"
        for assigned in group.assigned_objects
        if getattr(assigned, "uuid", "")
    }
    if not static_uuids:
        return False
    for obj in bpy.data.objects:
        if get_object_uuid(obj) not in static_uuids or obj.type != "MESH":
            continue
        if object_needs_deformation_capture(obj, context):
            return True
    return False


def start_capture_for_objects(context, objects: list) -> tuple[bool, str]:
    """Build entries for *objects* and start the shared capture job.

    Public entry point for the "Re-capture All Deformations" coordinator;
    returns ``(ok, error_message)`` like :func:`_start_job`.
    """
    errors: list = []
    entries = _build_entries(context.scene, objects, errors)
    if not entries:
        return False, (
            errors[0] if errors else iface_("No deforming STATIC objects to capture")
        )
    return _start_job(context, entries)


def advance_capture(context) -> tuple[bool, bool, str]:
    """Tick the running capture once.

    Returns ``(more_remaining, aborted, error)``. The coordinator calls this
    each timer tick and stops the whole run when ``aborted`` is True (e.g.
    the user hit the Abort button, which sets the job's aborted flag).
    """
    if _capture_job.get("aborted"):
        return False, True, str(_capture_job.get("error", ""))
    more = _tick_job(context)
    if _capture_job.get("aborted"):
        return False, True, str(_capture_job.get("error", ""))
    return more, False, ""


def finalize_capture(context) -> tuple[int, int]:
    """Write completed entries to PC2; returns ``(objects, frames)`` written."""
    return _finalize_job(context)


def cleanup_capture(context) -> None:
    """Restore frame, resume suspended caches, and clear the job state."""
    _cleanup_after_job(context)


def collect_objects_with_deform_cache(context) -> list:
    """Every STATIC-group object that currently holds a static-deform cache,
    deduplicated. Used by "Clear All Deformations" (and its poll). Draw-safe:
    only checks for an existing cache, no depsgraph sampling."""
    from ...core.uuid_registry import resolve_assigned
    from ...models.groups import iterate_active_object_groups

    out: list = []
    seen: set = set()
    for group in iterate_active_object_groups(context.scene):
        if group.object_type != "STATIC":
            continue
        for assigned in group.assigned_objects:
            try:
                obj = resolve_assigned(assigned)
            except ValueError:
                continue
            if obj is None or obj.type != "MESH" or id(obj) in seen:
                continue
            if object_has_deformation_cache(obj):
                seen.add(id(obj))
                out.append(obj)
    return out


# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------


classes = (
    OBJECT_OT_CaptureStaticDeformation,
    OBJECT_OT_ClearStaticDeformation,
    SOLVER_OT_CaptureAbort,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)


def unregister():
    unregister_classes(classes)
