# File: linked_data.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Object data that belongs to another .blend."""

from bpy.app.translations import pgettext_iface as iface_  # pyright: ignore


def linked_data_refusal(objects) -> str:
    """Why the data of *objects* cannot be written, or "" if it can.

    A local object, or a library override of one, can hold a mesh or curve
    linked from another .blend. Blender takes a write into it (vertex
    positions, vertex groups, shape keys, vertex keyframes, attributes) and
    drops it when the file is saved, so a tool that wrote there would report
    work that is gone on the next open, and a bake would have deleted the
    solve cache it came from.
    """
    held = [
        obj.name for obj in objects
        if obj.data is not None and (
            obj.data.library is not None
            or obj.data.override_library is not None
        )
    ]
    if not held:
        return ""
    return iface_(
        "The object data of {objects} is linked from another .blend, so this "
        "change would be lost when the file is reopened. Make it local first "
        "(Object > Relations > Make Local > Selected Objects and Data)."
    ).format(objects=", ".join(held))
