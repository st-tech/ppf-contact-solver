# File: encoder/capture_refusal.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One encode-time check that a captured deformation still lines up with the
# solve it is shipped into.
#
# A STATIC collider's capture and a pin's capture are played by row: the
# encoder ships row k as the pose k frames after the solve's starting frame,
# in solver world space. Nothing in the rows themselves says which frame row
# 0 was, which frames the capture walked or which transform placed it, so
# moving the Starting Frame, lengthening the solve of a procedural collider or
# moving the object after a capture used to replay the old rows out of time,
# or in the old place, without a word. Each capture now carries the record of
# what it was made against (``core.pc2.CaptureRecord``), and every encode that
# ships or relies on one refuses it here once any of them changed, naming the
# capture and how to make it again. A capture an earlier version wrote has no
# record and is refused the same way: whether it lines up cannot be told.
#
# Frame rate and Time Scale need no check: a capture holds one row per Blender
# frame and the solver plays one output frame per Blender frame, so the rows
# stay on their frames whatever the rate. The frame step is not read by a
# capture or by the solve.
#
# Called inside the starting-frame block (``evaluate_at_start_frame``), where
# the evaluated transform is the one a capture records for its row 0.

import time
from contextlib import contextmanager

import bpy  # pyright: ignore
import numpy as np

from .. import stepped
from ..pc2 import CAPTURE_SAMPLED, CaptureRecord
from ...i18n.text import iface_

# A transform recorded at a capture and evaluated again at the same frame is
# the same float32 matrix; this only absorbs the float64 round trip.
_MATRIX_TOLERANCE = 1e-6

# Translated when a refusal is written, not when this module loads, so they
# follow the interface language of that moment.
def _recapture():
    return iface_(
        "Capture it again (Capture Deformation, or Re-capture All Deformations)"
    )


def _rewrite():
    return iface_("Write it again (set_pin_animation, or Pin.set_animation)")


def capture_refusal(label: str, record, n_frames: int, obj, scene, depsgraph,
                    start_frame: int) -> str:
    """Why the capture *record* of *obj* with *n_frames* rows cannot be
    shipped into a solve starting at *start_frame*, or "".

    *label* names the capture in the reason ("The captured deformation of
    'Cube'"). *record* is what ``core.pc2.capture_record`` holds for it: a
    ``CaptureRecord``, ``None`` (no record) or the reason it cannot be read.
    """
    if isinstance(record, str):
        return (
            iface_("{label} cannot be read: {record}. {recapture}.").format(
                label=label,
                record=record,
                recapture=_recapture(),
            )
        )
    if not isinstance(record, CaptureRecord):
        return (
            iface_(
                "{label} was made by an earlier version of the add-on, which did "
                "not record the frame it starts on, so whether it lines up with "
                "the solve cannot be told. {recapture}."
            ).format(label=label, recapture=_recapture())
        )
    redo = _recapture() if record.kind == CAPTURE_SAMPLED else _rewrite()
    if record.start != start_frame:
        return (
            iface_(
                "{label} starts at frame {record_start}, and the solve now starts "
                "at frame {start_frame}, so it would play {offset} frame(s) out of "
                "time. {redo}, or set the Starting Frame back to {record_start}."
            ).format(
                label=label,
                record_start=record.start,
                start_frame=start_frame,
                offset=abs(start_frame - record.start),
                redo=redo,
            )
        )
    if record.kind == CAPTURE_SAMPLED:
        from ...ui.dynamics.static_deform_ops import _effective_frame_range

        first, last, source = _effective_frame_range(scene, obj)
        end = record.start + n_frames - 1
        if (first, last) != (record.start, end):
            return (
                iface_(
                    "{label} holds frames {record_start}-{end}, and a capture now "
                    "records frames {first}-{last} ({source}). {redo}."
                ).format(
                    label=label,
                    record_start=record.start,
                    end=end,
                    first=first,
                    last=last,
                    source=source,
                    redo=redo,
                )
            )
    now = np.array(obj.evaluated_get(depsgraph).matrix_world, dtype=np.float64)
    then = np.array(record.matrix, dtype=np.float64).reshape(4, 4)
    if not np.allclose(now, then, rtol=_MATRIX_TOLERANCE, atol=_MATRIX_TOLERANCE):
        return (
            iface_(
                "{label} was placed with the transform '{object}' had at frame "
                "{record_start}, and the object has been moved, rotated or scaled "
                "since. {redo}."
            ).format(
                label=label,
                object=obj.name,
                record_start=record.start,
                redo=redo,
            )
        )
    return ""


# How far, in meters per meter of size, a point may be off before the shape
# counts as changed. The same evaluation gives the same numbers; this absorbs
# what a matrix product leaves.
_SHAPE_TOLERANCE = 1e-5


def _differs(now, then) -> bool:
    then = np.asarray(then, dtype=np.float64)
    if now is None or len(now) != len(then):
        return True
    return bool(len(then)) and bool(
        np.abs(now - then).max() > _SHAPE_TOLERANCE * max(1.0, float(np.abs(then).max())))


def _influences(obj) -> list:
    """What the shape and place of *obj* come from: itself, what it hangs on
    and is deformed by, and the data, shape keys and node trees of each."""
    out, seen, left = [], set(), [obj]
    while left:
        one = left.pop()
        if one is None or one.as_pointer() in seen:
            continue
        seen.add(one.as_pointer())
        out.append(one)
        if isinstance(one, bpy.types.NodeTree):
            left.extend(getattr(node, "node_tree", None) for node in one.nodes)
            continue
        if not isinstance(one, bpy.types.Object):
            left.append(getattr(one, "shape_keys", None))
            continue
        left += [one.data, one.parent]
        bones = one.pose.bones if one.pose else ()
        for held in (one.modifiers, one.constraints, *(bone.constraints for bone in bones)):
            for item in held:
                left += [getattr(item, name, None) for name in ("object", "target", "node_group")]
    return out


# Modifiers whose shape follows from the frames Blender simulated before. They
# come out otherwise when the frames are stepped again elsewhere.
_SIMULATED = {"CLOTH", "SOFT_BODY", "FLUID", "DYNAMIC_PAINT", "PARTICLE_SYSTEM", "PARTICLE_INSTANCE", "EXPLODE"}


def _is_simulated(ids) -> bool:
    for one in ids:
        if isinstance(one, bpy.types.NodeTree):
            if any(node.bl_idname == "GeometryNodeSimulationInput" for node in one.nodes):
                return True
        elif isinstance(one, bpy.types.Object) and (
                one.rigid_body is not None or any(m.type in _SIMULATED for m in one.modifiers)):
            return True
    return False


def _asks_the_scene(ids) -> bool:
    """Whether a driver reads the scene it is evaluated in."""
    return any(variable.type == "CONTEXT_PROP"
               for one in ids if getattr(one, "animation_data", None)
               for curve in one.animation_data.drivers for variable in curve.driver.variables)


@contextmanager
def _alone(obj, scene, cut):
    """A scene with the clock of *scene* and nothing but *obj*. Blender
    evaluates what *obj* depends on and no more, so a frame of it takes a
    millisecond where one of a dressed scene takes a third of a second.

    *cut* are the modifiers a capture is made without. They are hidden before
    the scene is made: hidden in between, a scene read for the first time still
    showed them."""
    for modifier in cut:
        modifier.show_viewport = False
    small = bpy.data.scenes.new("Capture")
    try:
        for name in ("fps", "fps_base", "frame_map_old", "frame_map_new"):
            setattr(small.render, name, getattr(scene.render, name))
        small.frame_start, small.frame_end, small.camera = scene.frame_start, scene.frame_end, scene.camera
        small.collection.objects.link(obj)
        yield small
    finally:
        bpy.data.scenes.remove(small)
        for modifier in cut:
            modifier.show_viewport = True


def _shape_now(obj, context, cut=None):
    """The points of *obj* in solver space at the frame *context* shows, read
    as Capture Deformation reads them. *cut*: ``eval_deform_local_positions``."""
    from ...ui.dynamics.static_deform_ops import _frame_to_world_solver
    from ..pc2 import display_only_modifier_names
    from ..utils import eval_deform_local_positions

    local = eval_deform_local_positions(
        obj, context, exclude_modifier_names=display_only_modifier_names(obj, "STATIC"), cut=cut)
    if local is None:
        return None
    return _frame_to_world_solver(obj.evaluated_get(context.evaluated_depsgraph_get()), local)


@contextmanager
def _at_frames_of(scene, start_frame: int):
    """*scene* itself to walk, back at *start_frame* afterwards."""
    try:
        yield scene
    finally:
        scene.frame_set(start_frame)


@contextmanager
def _at_frames_alone(obj, scene, cut):
    """The scene of :func:`_alone` to walk, as the one the context shows."""
    with _alone(obj, scene, cut) as small, bpy.context.temp_override(scene=small, view_layer=small.view_layers[0]):
        yield small


def _changed_frame_steps(obj, scene, cache, start_frame: int, cut):
    """The first frame after *start_frame* where *obj* is no longer as the
    rows of *cache* have it, or None. *cut* as in :func:`_alone`. A body Blender simulates is not asked.

    In steps: 100 frames of 200,000 vertices took 1.2 s. The scene walked and
    the hidden modifiers are there only while a step runs, so what the
    interface shows, saves or undoes in between is the artist's scene."""
    ids = _influences(obj)
    if len(cache) < 2 or _is_simulated(ids):
        return None

    on_scene, k = _asks_the_scene(ids), 1
    while True:
        until = time.monotonic() + stepped.BUDGET
        with _at_frames_of(scene, start_frame) if on_scene else _at_frames_alone(obj, scene, cut) as where:
            while k < len(cache):
                where.frame_set(start_frame + k)
                if _differs(_shape_now(obj, bpy.context), cache[k]):
                    return start_frame + k
                k += 1
                if time.monotonic() >= until:
                    break
        if k >= len(cache):
            return None
        yield


def static_capture_refusal_steps(obj, scene, depsgraph, start_frame: int):
    """:func:`capture_refusal` of the capture of the collider *obj*, and the
    refusal of one whose rows are no longer the shape *obj* has at their
    frames, or "". The caller stands at the starting frame."""
    from ..pc2 import get_static_deform_cache, get_static_deform_record, mark_static_capture

    cache, record = get_static_deform_cache(obj), get_static_deform_record(obj)
    label = static_capture_label(obj)
    why = capture_refusal(label, record, int(cache.shape[0]), obj, scene, depsgraph, start_frame)
    if why or record.kind != CAPTURE_SAMPLED:
        return why
    cut: list = []
    frame = start_frame if _differs(_shape_now(obj, bpy.context, cut), cache[0]) \
        else (yield from _changed_frame_steps(obj, scene, cache, start_frame, cut))
    mark_static_capture(obj, frame is not None)
    if frame is None:
        return ""
    if frame != start_frame:
        return iface_("{label} is older than its motion: '{object}' was changed after it, at frame {frame}. {redo}.").format(
            label=label, object=obj.name, frame=frame, redo=_recapture())
    return iface_("{label} is older than its shape: '{object}' was changed after it. {redo}.").format(
        label=label, object=obj.name, redo=_recapture())


def static_capture_label(obj) -> str:
    return iface_("The captured deformation of '{object}'").format(object=obj.name)


def pin_capture_label(obj, vg_name: str) -> str:
    return iface_("The captured deformation of pin '{vg_name}' on '{object}'").format(vg_name=vg_name, object=obj.name)


def static_captures_refusal_steps(context, groups, start_frame: int):
    """:func:`static_capture_refusal_steps` over the capture of every collider in the
    active STATIC *groups*, the first reason found or "".

    Update Params ships no geometry, yet the solve it changes replays the
    colliders' captures the last Transfer uploaded against the new starting
    frame, so the parameter encode asks this too.
    """
    from ..pc2 import get_static_deform_cache
    from ..uuid_registry import get_object_by_uuid, resolve_assigned

    # Listed first: a group's rows are not walked while the interface turns.
    captured = []
    for group in groups:
        if group.object_type != "STATIC":
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.type != "MESH":
                continue
            if get_static_deform_cache(obj) is not None:
                captured.append(assigned.uuid)
    for uuid in captured:
        obj = get_object_by_uuid(uuid)
        if obj is None or get_static_deform_cache(obj) is None:
            continue
        why = yield from static_capture_refusal_steps(
            obj, context.scene, context.evaluated_depsgraph_get(), start_frame)
        if why:
            return why
        yield
    return ""
