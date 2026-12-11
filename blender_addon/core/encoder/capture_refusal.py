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

import numpy as np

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


def static_capture_label(obj) -> str:
    return iface_("The captured deformation of '{object}'").format(object=obj.name)


def pin_capture_label(obj, vg_name: str) -> str:
    return iface_("The captured deformation of pin '{vg_name}' on '{object}'").format(vg_name=vg_name, object=obj.name)


def static_captures_refusal(context, groups, start_frame: int) -> str:
    """:func:`capture_refusal` over the capture of every collider in the
    active STATIC *groups*, the first reason found or "".

    Update Params ships no geometry, yet the solve it changes replays the
    colliders' captures the last Transfer uploaded against the new starting
    frame, so the parameter encode asks this too.
    """
    from ..pc2 import get_static_deform_cache, get_static_deform_record
    from ..uuid_registry import resolve_assigned

    scene = context.scene
    depsgraph = context.evaluated_depsgraph_get()
    for group in groups:
        if group.object_type != "STATIC":
            continue
        for assigned in group.assigned_objects:
            if not assigned.included:
                continue
            obj = resolve_assigned(assigned)
            if obj is None or obj.type != "MESH":
                continue
            cache = get_static_deform_cache(obj)
            if cache is None:
                continue
            why = capture_refusal(
                static_capture_label(obj), get_static_deform_record(obj),
                int(cache.shape[0]), obj, scene, depsgraph, start_frame,
            )
            if why:
                return why
    return ""
