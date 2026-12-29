# File: core/finished_hold.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The finished view of sewn pieces rests while Fetch All writes frames.
#
# Every frame moves the timeline, and Blender would make the smooth garment anew
# each time, though the pieces already show the progress. The view is switched
# off in the viewport for that time and shows the last frame at the end.
#
# How it was is kept on the view itself, so that no way out of a fetch leaves it
# off: the last frame and a failure put it back at once, and the frame pump does
# after a cancel, an undo, or opening a file that was saved during a fetch.

import bpy  # pyright: ignore

from .utils import FINISHED_VIEW_MARK

HELD = "ppf_finished_held"

# Whether a view may be held: spares the frame pump the search on every tick.
_held = False
# Whether frames came in since the wear of the views was measured.
_fresh = False


def brought() -> None:
    """A frame was applied: the wear is measured again when the last one is there."""
    global _fresh
    _fresh = True


def hold(scene) -> None:
    """Rest the finished view of *scene*."""
    global _held
    from ..mesh_ops import fasten_ops, finished_ops

    for obj in scene.objects:
        if FINISHED_VIEW_MARK in obj and HELD not in obj:
            obj[HELD] = obj.hide_viewport
            obj.hide_viewport = True
            _held = True
            fasten_ops.follow_view(scene, rest=True)
            finished_ops.draw_pieces(scene)


def release() -> None:
    """Show every held view as it was."""
    global _held
    from ..mesh_ops import fasten_ops, finished_ops

    _held = False
    for scene in bpy.data.scenes:
        for obj in scene.objects:
            if HELD in obj:
                obj.hide_viewport = obj[HELD]
                del obj[HELD]
                fasten_ops.follow_view(scene)
                finished_ops.draw_pieces(scene)


def settle(look: bool) -> None:
    """Show held views again once no Fetch All is under way. *look*: search
    also when none was held since the add-on started, as after opening a file.
    After the last frame of a fetch or a run, measure the wear of the views."""
    global _fresh
    from .facade import engine
    from .state import Activity

    if (_held or look) and engine.state.activity not in (Activity.FETCHING, Activity.APPLYING):
        release()
    if _fresh and engine.state.activity == Activity.IDLE:
        from ..mesh_ops import seam_ops, wear_ops

        if not seam_ops.write_refusal(bpy.context.scene):         # else a solve still brings frames
            _fresh = False
            wear_ops.renew_all()
