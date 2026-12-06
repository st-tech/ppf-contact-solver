# File: __init__.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore

from . import (
    cleaning_ops,
    geometry_ref_ops,
    intersection_ops,
    merge_ops,
    shell_intersection_ops,
    snap_ops,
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


def register():
    if not any(
        getattr(h, "__name__", "") == _clear_resolve_reports_on_load.__name__
        for h in bpy.app.handlers.load_post
    ):
        bpy.app.handlers.load_post.append(_clear_resolve_reports_on_load)
    snap_ops.register()
    merge_ops.register()
    geometry_ref_ops.register()
    utility_ops.register()
    cleaning_ops.register()
    intersection_ops.register()
    shell_intersection_ops.register()


def unregister():
    for h in list(bpy.app.handlers.load_post):
        if getattr(h, "__name__", "") == _clear_resolve_reports_on_load.__name__:
            bpy.app.handlers.load_post.remove(h)
    shell_intersection_ops.unregister()
    intersection_ops.unregister()
    cleaning_ops.unregister()
    utility_ops.unregister()
    geometry_ref_ops.unregister()
    merge_ops.unregister()
    snap_ops.unregister()
