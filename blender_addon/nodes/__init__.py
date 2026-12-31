# File: nodes/__init__.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The node interface: a graph of nodes that describes the whole setup, and
# Apply, which writes it into the data the panels edit.

import bpy  # pyright: ignore
from bpy.app.handlers import persistent  # pyright: ignore


@persistent
def _forget_file_on_load(_scene=None, _depsgraph=None):
    """What was checked, and the actions under way, are of the file that closed."""
    from . import actions, collider_view, editor, key_rows, map_view, passes, tree

    map_view.hide()
    collider_view.hide()
    key_rows.read_all()
    tree.forget_reports()
    editor.forget_checks()
    actions.forget_run()
    passes.forget_run()


@persistent
def _show_map_after_undo(_scene=None, _depsgraph=None):
    """An undo changes a graph or a mesh with no edit to say so."""
    from . import map_view

    if map_view.shown:
        seen = map_view.shown_tree()
        if seen is None:
            map_view.hide()
        else:
            map_view.refresh(seen)


def _hooks():
    from . import pickers

    handlers = bpy.app.handlers
    return ((handlers.load_post, pickers.load), (handlers.depsgraph_update_post, pickers.follow),
            (handlers.load_post, _forget_file_on_load), (handlers.undo_post, _show_map_after_undo),
            (handlers.redo_post, _show_map_after_undo))


def register():
    from . import editor, tooltips, tree, widgets

    tree.register()
    editor.register()
    widgets.register()
    for rows, hook in _hooks():
        rows.append(hook)
    tooltips.register()


def unregister():
    from . import actions, collider_view, editor, map_view, passes, tooltips, tree, widgets

    tooltips.unregister()
    map_view.hide()
    collider_view.hide()
    widgets.unregister()
    for rows, hook in _hooks():
        # By module too: other add-ons have handlers named load or follow.
        for handler in [h for h in rows if (h.__module__, h.__name__) == (hook.__module__, hook.__name__)]:
            rows.remove(handler)
    actions.unregister()
    passes.unregister()
    editor.unregister()
    tree.unregister()
