# File: linked_data.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Object data that belongs to another .blend."""

from ..i18n.text import iface_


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


def linked_action_refusal(objects) -> str:
    """Why keyframes cannot be written for the *objects* a bake keys, or "".

    A mesh's baked keys go into the action of its shape keys, a curve's into
    the action of its data.
    """
    return _linked_actions(
        (obj, obj.data.shape_keys if obj.type == "MESH" else obj.data)
        for obj in objects
    )


def linked_data_action_refusal(obj) -> str:
    """Why the keyframes of *obj*'s data (a mesh's vertex keys) cannot be
    written or removed, or ""."""
    return _linked_actions([(obj, obj.data)])


def _linked_actions(owners) -> str:
    """The refusal for every ``(object, owner of the keys)`` whose action
    belongs to another .blend: Blender either skips a key there or takes the
    change and drops it at save."""
    held = []
    for obj, owner in owners:
        animation = None if owner is None else owner.animation_data
        action = None if animation is None else animation.action
        if action is not None and not action.is_editable:
            held.append(f"{obj.name} ({action.name})")
    if not held:
        return ""
    return iface_(
        "The keyframes of {objects} go into an action linked from another "
        ".blend (in brackets), so they would be lost. Make the action local "
        "first, or unlink it."
    ).format(objects=", ".join(held))


def linked_object_action_refusal(objects) -> str:
    """Why the keyframes of *objects* themselves (the action on the object, not
    on its data) cannot be written, or ""."""
    return _linked_actions((obj, obj) for obj in objects)


def linked_key_removal_refusal(entries) -> str:
    """Why keyframes cannot be removed, or "".

    *entries* are ``(name, owner, doomed)``: the F-curves of *owner* for which
    ``doomed(fcurve)`` is true are about to go. Out of an action linked from
    another .blend they go only until the next load.
    """
    from .utils import get_id_fcurves

    held = []
    for name, owner, doomed in entries:
        animation = owner.animation_data
        action = None if animation is None else animation.action
        if (action is not None and not action.is_editable
                and any(doomed(fc) for fc in get_id_fcurves(owner))):
            held.append(f"{name} ({action.name})")
    if not held:
        return ""
    return iface_(
        "The keyframes of {objects} are in an action linked from another "
        ".blend (in brackets), so removing them would be undone when the file "
        "is reopened. Make the action local first, or unlink it."
    ).format(objects=", ".join(held))


def shared_data_refusal(objects) -> str:
    """Why the data of *objects* cannot be written, or "" if it can.

    An object whose mesh another object shares (a Linked Duplicate made, or a
    mesh data-block relinked, after the object was assigned) takes a write
    into that data on its siblings as well: a bake would lay its shape key
    over them, and a single-frame bake would move their vertices, with
    objects that belong to no group of the run.
    """
    from .utils import find_linked_duplicate_siblings

    held = []
    for obj in objects:
        siblings = find_linked_duplicate_siblings(obj)
        if siblings:
            held.append(f"{obj.name} ({', '.join(siblings[:3])})")
    if not held:
        return ""
    return iface_(
        "The mesh of {objects} is shared with the object named in brackets, "
        "so this change would be made on that object too. Make it "
        "single-user first (Object > Relations > Make Single User > Object "
        "& Data)."
    ).format(objects=", ".join(held))
