# File: __init__.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore

from . import (
    angle_map_ops,
    cleaning_ops,
    arrange_ops,
    fasten_ops,
    geometry_ref_ops,
    hold_ops,
    intersection_ops,
    merge_ops,
    finished_ops,
    fold_ops,
    refine_ops,
    seam_ops,
    stitch_ops,
    tack_ops,
    turn_edge_ops,
    shell_intersection_ops,
    snap_ops,
    stitch_line_ops,
    utility_ops,
)


@persistent
def _clear_resolve_reports_on_load(*_args):
    """load_post hook: forget the Resolve Intersections reports.

    Each report describes a run over the objects of the file that was open,
    and the panel shows it until the next run; under a file just opened it
    would name objects and moves that file never had.
    """
    intersection_ops.clear_last_report()
    shell_intersection_ops.clear_last_report()


@persistent
def _drop_resolve_reports_after_step(*_args):
    """undo_post / redo_post hook: forget the Resolve Intersections reports of
    a run a step took back (or brought back: the report was dropped by then).

    A report says where objects were moved and that no overlap is left; after
    an undo across the run the objects stand where they did before it.
    """
    if intersection_ops.outcome_was_undone():
        intersection_ops.clear_last_report()
        shell_intersection_ops.clear_last_report()


_STEP_HANDLERS = (bpy.app.handlers.undo_post, bpy.app.handlers.redo_post)


def register():
    for handlers in _STEP_HANDLERS:
        if not any(
            getattr(h, "__name__", "") == _drop_resolve_reports_after_step.__name__
            for h in handlers
        ):
            handlers.append(_drop_resolve_reports_after_step)
    if not any(
        getattr(h, "__name__", "") == _clear_resolve_reports_on_load.__name__
        for h in bpy.app.handlers.load_post
    ):
        bpy.app.handlers.load_post.append(_clear_resolve_reports_on_load)
    snap_ops.register()
    merge_ops.register()
    seam_ops.register()
    finished_ops.register()
    fold_ops.register()
    fasten_ops.register()
    stitch_ops.register()
    tack_ops.register()
    hold_ops.register()
    turn_edge_ops.register()
    arrange_ops.register()
    geometry_ref_ops.register()
    utility_ops.register()
    cleaning_ops.register()
    intersection_ops.register()
    shell_intersection_ops.register()
    stitch_line_ops.register()
    angle_map_ops.register()
    refine_ops.register()


def unregister():
    for handlers in _STEP_HANDLERS:
        for h in list(handlers):
            if getattr(h, "__name__", "") == _drop_resolve_reports_after_step.__name__:
                handlers.remove(h)
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == _clear_resolve_reports_on_load.__name__:
            bpy.app.handlers.load_post.remove(h)
    refine_ops.unregister()
    angle_map_ops.unregister()
    stitch_line_ops.unregister()
    shell_intersection_ops.unregister()
    intersection_ops.unregister()
    cleaning_ops.unregister()
    utility_ops.unregister()
    geometry_ref_ops.unregister()
    arrange_ops.unregister()
    turn_edge_ops.unregister()
    hold_ops.unregister()
    tack_ops.unregister()
    stitch_ops.unregister()
    fold_ops.unregister()
    fasten_ops.unregister()
    finished_ops.unregister()
    seam_ops.unregister()
    merge_ops.unregister()
    snap_ops.unregister()
