# File: core/edit_modes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Leaving a mode for a moment and coming back, for everything that shares it.


from .selection import set_mode


def objects_sharing_mode(obj) -> list:
    """*obj* first, then every other object of the shown view layer in the same
    mode and of the same type.

    ``mode_set`` leaves a mode for every object that is in it (Edit Mode is
    shared by the selected objects of one type, which Blender edits together),
    and enters it again only for the active object and the SELECTED ones of its
    type. A tool that takes *obj* out of its mode for a moment has to put all
    of these back, or an object it never named is left out of the mode it was
    found in.
    """
    import bpy  # pyright: ignore

    mode = obj.mode
    peers = [
        other for other in bpy.context.view_layer.objects
        if other is not obj and other.mode == mode and other.type == obj.type
    ]
    return [obj, *peers]


def reenter_mode(objects: list, mode: str) -> None:
    """Put *objects* (the first one active) back into *mode*, and nothing else.

    The selection and the active object are as they were afterwards. Raises
    what ``mode_set`` raises; leaving the selection and the active object as
    they were is done on every way out.
    """
    import contextlib

    import bpy  # pyright: ignore

    view_layer = bpy.context.view_layer
    # A repair can leave an object's datablock intact and its pointer stale.
    alive = []
    for other in objects:
        try:
            other.name  # noqa: B018 - raises ReferenceError for a stale pointer
        except ReferenceError:
            continue
        alive.append(other)
    objects = alive
    if not objects:
        return
    saved_active = view_layer.objects.active
    saved = []
    for other in view_layer.objects:
        with contextlib.suppress(RuntimeError, ReferenceError):
            saved.append((other, other.select_get()))
    try:
        for other, _ in saved:
            with contextlib.suppress(RuntimeError, ReferenceError):
                other.select_set(False)
        for other in objects:
            with contextlib.suppress(RuntimeError, ReferenceError):
                other.select_set(True)
        view_layer.objects.active = objects[0]
        set_mode(mode=mode)
    finally:
        for other, was_selected in saved:
            with contextlib.suppress(RuntimeError, ReferenceError):
                other.select_set(was_selected)
        with contextlib.suppress(RuntimeError, ReferenceError):
            view_layer.objects.active = saved_active


def keep_mode():
    """Context manager: whatever mode the active object is in when the block
    starts, every object that shared it is back in it when the block ends.

    For a body that leaves the mode itself (``mode_set`` to Object Mode so a
    mesh datablock can be rewritten) and must not leave the artist's Edit Mode
    session behind on every way out, a refusal included. It is the same
    restore the MCP tools of those repairs make.
    """
    import contextlib

    @contextlib.contextmanager
    def held():
        import bpy  # pyright: ignore

        active = bpy.context.view_layer.objects.active
        mode = active.mode if active is not None else "OBJECT"
        sharing = objects_sharing_mode(active) if mode != "OBJECT" else []
        try:
            yield
        finally:
            if mode != "OBJECT":
                with contextlib.suppress(RuntimeError, ReferenceError):
                    reenter_mode(sharing, mode)

    return held()
