# File: _press.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Pressing a button that acts on the active object."""

import bpy  # pyright: ignore

from ..decorators import MCPError


def activate(obj) -> None:
    """Make *obj* the only selected and the active object, as a click does."""
    view_layer = bpy.context.view_layer
    active = view_layer.objects.active
    if active is not None and active != obj and active.mode != "OBJECT":
        raise MCPError(f"'{active.name}' is in {active.mode} mode; leave it first")
    if view_layer.objects.get(obj.name) is None or not obj.visible_get(view_layer=view_layer):
        raise MCPError(f"'{obj.name}' is hidden or not in the view layer")
    for other in view_layer.objects:
        if other.select_get(view_layer=view_layer) and other != obj:
            other.select_set(False, view_layer=view_layer)
    obj.select_set(True, view_layer=view_layer)
    view_layer.objects.active = obj


def press(operator, said, refusal: str, **arguments) -> None:
    """Run *operator*, and refuse with what it said when it did nothing."""
    try:
        result = operator(**arguments)
    except RuntimeError as exc:
        raise MCPError(str(exc).removeprefix("Error: ").strip()) from None
    if "FINISHED" not in result:
        raise MCPError(said.refusal(refusal))


def press_on(obj, operator, said, refusal: str, **arguments) -> None:
    """:func:`press` a button that acts on *obj* as the active object. A refusal
    puts the selection and the active object back."""
    view_layer = bpy.context.view_layer
    active = view_layer.objects.active
    selected = [o for o in view_layer.objects if o.select_get(view_layer=view_layer)]
    activate(obj)
    try:
        press(operator, said, refusal, **arguments)
    except MCPError:
        for other in view_layer.objects:
            if other.visible_get(view_layer=view_layer):
                other.select_set(other in selected, view_layer=view_layer)
        view_layer.objects.active = active
        raise
