# File: capture_now.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later

"""Re-capture All Deformations in one call, for scripts."""

from ...i18n.text import iface_


def recapture_all_now(context) -> tuple[int, int]:
    """Re-capture every deforming STATIC collider and animated pin before
    returning, with no event loop: the steps of
    :class:`~..solver.SOLVER_OT_RecaptureAllDeformations` in one go. It serves a script
    that hands over a finished scene (an example's ``build()``), in
    ``--background`` Blender too.

    Returns ``(colliders, pins)`` captured. Raises ``ValueError`` when a job
    is in the way, there is nothing to capture, or a capture does not finish;
    a capture that stopped wrote nothing.
    """
    from ...core.utils import redraw_all_areas
    from . import pin_capture_ops as pc
    from . import static_deform_ops as sd

    refusal = sd.capture_start_refusal("STATIC")
    if refusal:
        raise ValueError(refusal)
    statics = sd.collect_capturable_static_objects(context, allow_eval=True)
    if not statics and not pc.collect_capturable_pins(context):
        raise ValueError(iface_("No deformations to capture"))
    counts = [0, 0]
    phases = (
        (sd.start_capture_for_objects, lambda: statics, sd.advance_capture,
         sd.finalize_capture, sd.cleanup_capture),
        (pc.start_capture_for_pins, lambda: pc.collect_capturable_pins(context),
         pc.advance_pin_capture, pc.finalize_pin_capture, pc.cleanup_pin_capture),
    )
    for i, (start, targets, advance, finalize, cleanup) in enumerate(phases):
        found = targets()
        if not found:
            continue
        ok, why = start(context, found)
        if not ok:
            raise ValueError(why)
        try:
            more = True
            while more:
                more, aborted, why = advance(context)
                if aborted:
                    raise ValueError(why or iface_("Capture aborted"))
            counts[i] = finalize(context)[0]
        finally:
            cleanup(context)
    redraw_all_areas(context)
    return counts[0], counts[1]
