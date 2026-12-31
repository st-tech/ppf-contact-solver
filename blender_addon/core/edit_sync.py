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
#
# A change of what is selected in Edit Mode is reported as an update of the mesh
# too, though not as one of its geometry: `touches` counts those with the edits.

from contextlib import contextmanager

# Edits reported so far, the syncs made for a draw at which count, whether a
# draw runs, and whether the update being evaluated is that of its sync.
_edits = [0]
# Updates reported of any mesh, a change of its selection included.
_touches = [0]
_synced: dict[int, int] = {}
_drawing = [0]
_own = [False]
# The meshes synced since the outermost :func:`once`, or None outside one.
_done: list = [None]


def note_edit() -> None:
    """An object was moved or reshaped, or an undo, a redo or a file load
    replaced the data."""
    _edits[0] += 1
    _touches[0] += 1


def note_touch() -> None:
    """A mesh was updated in some way: in Edit Mode, what is selected may differ."""
    _touches[0] += 1


def touches() -> int:
    """A number that stays while no object moved, no mesh changed and nothing else
    was selected in Edit Mode."""
    return _touches[0]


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


@contextmanager
def once():
    """Each mesh is synced once inside this. Work that changes one in Edit Mode says so
    (:func:`changed`)."""
    before = _done[0]
    if before is None:
        _done[0] = set()
    try:
        yield
    finally:
        _done[0] = before


def changed(obj) -> None:
    """The mesh of *obj* was changed in Edit Mode: inside :func:`once` it is synced again."""
    if _done[0] is not None:
        _done[0].discard(obj.session_uid)


def sync(obj) -> None:
    """Write the Edit Mode state of *obj* to its mesh, if it is in Edit Mode."""
    if obj.mode != "EDIT":
        return
    if _done[0] is not None:
        if obj.session_uid in _done[0]:
            return
        _done[0].add(obj.session_uid)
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


@contextmanager
def edited_mesh(obj):
    """The mesh of *obj*, which :func:`sync` has just written, with every layer
    readable. In Edit Mode its own mesh shows no attribute and no UV value, so
    this gives a copy that lasts only inside the block and shares its arrays
    with the mesh."""
    if obj.mode != "EDIT":
        yield obj.data
        return
    mesh = obj.to_mesh()
    try:
        yield mesh
    finally:
        obj.to_mesh_clear()


def forget() -> None:
    _synced.clear()
