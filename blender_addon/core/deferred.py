# File: deferred.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One-shot timers of the add-on's own interface, ended with the add-on.
#
# A dialog, a cleanup or a report is put off to the next tick of the event
# loop, where Blender allows what its caller may not do. The tick can be
# after the add-on was disabled or reloaded in the same turn (a script that
# edits the scene and then reloads): the callback then reaches for operators
# and properties that are gone and raises in the console. the add-on's unregister
# calls ``cancel_all``, so such a tick is never run.
#
# A file load drops these timers too (they are not persistent): what each one
# was for belongs to the file that was open. ``cancel_all`` skips the ones
# Blender already dropped.

_pending: list = []


def once(callback, first_interval: float = 0.0):
    """Run ``callback()`` once on a later tick, unless the add-on ends first.

    The callback's own return value is ignored: it never repeats.
    """
    import bpy  # pyright: ignore

    def run():
        if run in _pending:
            _pending.remove(run)
        callback()
        return None

    # What a load dropped never ran, so it would stay listed for good.
    _pending[:] = [p for p in _pending if bpy.app.timers.is_registered(p)]
    _pending.append(run)
    bpy.app.timers.register(run, first_interval=first_interval)
    return run


def is_pending(handle) -> bool:
    """Whether the timer *once* returned has not run, or been cancelled."""
    import bpy  # pyright: ignore

    return handle in _pending and bpy.app.timers.is_registered(handle)


def cancel_all() -> None:
    """Take away every one-shot timer that has not run."""
    import bpy  # pyright: ignore

    for handle in _pending:
        if bpy.app.timers.is_registered(handle):
            bpy.app.timers.unregister(handle)
    _pending.clear()
