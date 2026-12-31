# File: removed_pins.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The note on pins that left a group with their object. A member that leaves
# the scene (deleted, or joined into another object) takes its pins with it,
# and nothing the artist clicked names them. The note is kept on the scene, so
# Undo takes it back together with the object.

import json

import bpy  # pyright: ignore

from bpy.types import Operator

from ...models.groups import decode_vertex_group_identifier

_KEY = "ppf_removed_pins"


def _entries(scene) -> list:
    return json.loads(scene.get(_KEY, "[]"))


def note_removed_pins(scene, group, members: dict) -> None:
    """Record the pins *group* holds for *members* (UUID to object name),
    which are about to leave the group with them."""
    pins = {}
    for pin in group.pin_vertex_groups:
        if pin.object_uuid in members:
            name = decode_vertex_group_identifier(pin.name)[1] or pin.name
            pins.setdefault(members[pin.object_uuid], []).append(name)
    if pins:
        scene[_KEY] = json.dumps(_entries(scene) + [
            {"group": group.uuid, "object": obj, "pins": names}
            for obj, names in pins.items()
        ])


def removed_pin_notes(scene, group_uuid: str = "") -> list:
    """``(icon, message, values)`` per removed member of *group_uuid*, or of
    every group when it is empty."""
    return [
        ("ERROR", "Pins removed with '{name}': {pins}",
         {"name": entry["object"], "pins": ", ".join(entry["pins"])})
        for entry in _entries(scene)
        if not group_uuid or entry["group"] == group_uuid
    ]


def draw_removed_pins(layout, context, group_uuid: str = "", line=None) -> None:
    """The notes and the button that dismisses them, or nothing. *line* draws
    one note where the panel's wrapping does not fit, as in a node."""
    from .status_notes import draw_note

    notes = removed_pin_notes(context.scene, group_uuid)
    if not notes:
        return
    box = layout.box()
    for note in notes:
        (line or draw_note)(box, note)
    op = box.operator(OBJECT_OT_DismissRemovedPins.bl_idname, icon="X")
    op.group_uuid = group_uuid


# [node] action.dismiss_removed_pins_note
# [feature] op:object.dismiss_removed_pins_note
class OBJECT_OT_DismissRemovedPins(Operator):
    """Dismiss the note on pins removed with their object"""

    bl_idname = "object.dismiss_removed_pins_note"
    bl_label = "Dismiss Note"
    bl_options = {"REGISTER", "UNDO"}

    # [feature] prop:OBJECT_OT_DismissRemovedPins.group_uuid
    group_uuid: bpy.props.StringProperty(options={'HIDDEN'})  # pyright: ignore

    def execute(self, context):
        scene = context.scene
        kept = [e for e in _entries(scene) if self.group_uuid and e["group"] != self.group_uuid]
        if kept:
            scene[_KEY] = json.dumps(kept)
        elif _KEY in scene:
            del scene[_KEY]
        return {"FINISHED"}


classes = (OBJECT_OT_DismissRemovedPins,)
