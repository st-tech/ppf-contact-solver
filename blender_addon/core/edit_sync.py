# File: edit_sync.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Reading a mesh that is in Edit Mode needs ``update_from_editmode``, and that
# call tags the mesh as changed: Blender evaluates it again and redraws, with
# everything that reads it (the finished view above all). A draw that syncs on
# every call therefore redraws itself for ever while the user does nothing.
#
# So a draw syncs a mesh only when an edit was reported since it last did, and
# the update its own sync causes is evaluated at once and not counted as one.
# Operators, scripts and timers are not draws and sync on every call.

from contextlib import contextmanager

# Edits reported so far, the syncs made for a draw at which count, whether a
# draw runs, and whether the update being evaluated is that of its sync.
_edits = [0]
_synced: dict[int, int] = {}
_drawing = [0]
_own = [False]


def note_edit() -> None:
    """An object was moved or reshaped, or an undo, a redo or a file load
    replaced the data."""
    _edits[0] += 1


def own_update() -> bool:
    """Whether the depsgraph update being handled is that of a draw's sync."""
    return _own[0]


@contextmanager
def drawing():
    """A draw callback runs inside this."""
    _drawing[0] += 1
    try:
        yield
    finally:
        _drawing[0] -= 1


def sync(obj) -> None:
    """Write the Edit Mode state of *obj* to its mesh, if it is in Edit Mode."""
    if obj.mode != "EDIT":
        return
    if not _drawing[0]:
        obj.update_from_editmode()
        return
    import bpy  # pyright: ignore

    # An edit not evaluated yet is evaluated, and counted, first.
    bpy.context.evaluated_depsgraph_get()
    key = obj.session_uid
    if _synced.get(key) == _edits[0]:
        return
    obj.update_from_editmode()
    _own[0] = True
    try:
        bpy.context.evaluated_depsgraph_get()
    finally:
        _own[0] = False
    _synced[key] = _edits[0]


def forget() -> None:
    _synced.clear()
