# File: profile_selection.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The four profile dropdowns (scene, material, pin, connection) apply the
# entry picked in them. An update callback cannot refuse: Blender has stored
# the choice before it runs, and an exception there is printed and dropped.
# So the choice is judged in the dropdown's setter (models/enum_props.py
# kept_by_name, its ``gate``), with core/profile_gate.py, before the choice is
# stored or anything is written. A refused choice is not stored, so the
# dropdown keeps showing the entry that is applied; the refusal is drawn
# under the row and reported to the Info log, in the words MCP load_profile
# refuses the same entry with. An accepted choice hands the entry it judged
# to the update callback, which applies exactly that entry.

from __future__ import annotations

import bpy  # pyright: ignore
from bpy.props import StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore

from ..core.deferred import once
from ..core.profile_gate import selection_refusal

# Selection property -> (profile kind, the owner's file path property).
SELECTIONS = {
    "scene_profile_selection": ("SCENE", "scene_profile_path"),
    "material_profile_selection": ("MATERIAL", "material_profile_path"),
    "pin_profile_selection": ("PIN", "pin_profile_path"),
    "profile_selection": ("CONNECTION", "profile_path"),
}

# (owner pointer, selection property) -> the entry the setter accepted, for
# the update callback that runs right after it. Taken by that callback, so a
# record never outlives the assignment that made it.
_accepted: dict[tuple[int, str], dict] = {}

# (owner pointer, selection property) -> (bound path, refusal, entry name)
# of the last refused choice, drawn under the row while the row is bound to
# that path, and the entry Reload tries again.
_refused: dict[tuple[int, str], tuple[str, str, str]] = {}

# Depth of ``reported_by_caller``: an operator or a tool that sets a
# selection reports a refusal itself, so the setter does not report it again.
_quiet = [0]


def _key(owner, prop: str) -> tuple[int, str]:
    return owner.as_pointer(), prop


def gate(prop: str):
    """The ``gate`` of the dropdown *prop* (models/enum_props.kept_by_name):
    whether the choice *name* may be stored, judged before anything is
    written."""
    kind, path_prop = SELECTIONS[prop]

    def check(owner, name: str) -> bool:
        key = _key(owner, prop)
        _accepted.pop(key, None)
        _refused.pop(key, None)
        if name == "NONE":
            return True
        path = getattr(owner, path_prop)
        absolute = bpy.path.abspath(path)
        entry, refusal = selection_refusal(
            kind, owner, absolute, name, owner.id_data)
        if refusal is not None:
            _refused[key] = (path, refusal, name)
            if not _quiet[0]:
                report_refusal(refusal)
            return False
        _accepted[key] = entry
        return True

    return check


def take_accepted(owner, prop: str):
    """The entry the setter just accepted for *owner*'s *prop*, or None when
    the assignment was refused or chose NONE."""
    return _accepted.pop(_key(owner, prop), None)


def row_refusal(owner, prop: str) -> str | None:
    """Why the last choice in *owner*'s *prop* was refused, while the row is
    still bound to the file it was refused from, else None."""
    held = _refused.get(_key(owner, prop))
    if held is None or held[0] != getattr(owner, SELECTIONS[prop][1]):
        return None
    return held[1]


def choose(op, owner, prop: str, name: str) -> None:
    """Choose *name* in *owner*'s dropdown *prop* for the operator *op* (Open,
    Save), which reports a refusal itself, as a warning: the file it bound or
    wrote stays. A refused choice leaves the dropdown on NONE rather than on
    a name that may also be an entry of the new file, so the row never names
    an entry that was not applied."""
    from ..core.selected_row import name_key
    from ..i18n.text import iface_

    with reported_by_caller():
        setattr(owner, prop, name)
    refusal = row_refusal(owner, prop)
    if refusal is not None:
        owner[name_key(prop)] = "NONE"
        # [feature] msg:choose.was_not_applied
        op.report({"WARNING"}, iface_("'{name}' was not applied: {reason}").format(
            name=name, reason=refusal))


def bind_saved(owner, prop: str, path: str, name: str) -> None:
    """Bind *owner*'s row to the file *path* and the entry *name* just saved
    into it, without applying the entry.

    The entry was read off the settings it now names, so applying it back
    writes nothing they lack, and takes away what an entry does not carry: a
    scene entry rebuilds the colliders, a pin entry the operations, from what
    the file holds.
    """
    from ..core.selected_row import name_key

    setattr(owner, SELECTIONS[prop][1], path)
    owner[name_key(prop)] = name
    forget_refusal(owner, prop)


def reload_selected(op, context, owner, prop: str, pin_item=None) -> set:
    """The Reload button of *owner*'s dropdown *prop*: apply the selected
    entry again, judged as the dropdown judges a choice. Refused with the
    reason, writing nothing."""
    from ..core.profile_gate import apply_entry
    from ..core.utils import redraw_all_areas
    from ..models.groups import invalidate_overlays

    from ..core.selected_row import name_key

    kind, path_prop = SELECTIONS[prop]
    name = getattr(owner, prop)
    path = getattr(owner, path_prop)
    held = _refused.get(_key(owner, prop))
    if name == "NONE" and path and held is not None and held[0] == path:
        # Nothing is applied and the row shows why the last choice was
        # refused: Reload reads the file again and tries that entry, which
        # may have been fixed on disk since.
        name = held[2]
    if not path or name == "NONE":
        return {"CANCELLED"}
    entry, refusal = selection_refusal(
        kind, owner, bpy.path.abspath(path), name, owner.id_data)
    if refusal is not None:
        _refused[_key(owner, prop)] = (path, refusal, name)
        op.report({"ERROR"}, refusal)
        return {"CANCELLED"}
    forget_refusal(owner, prop)
    owner[name_key(prop)] = name
    group = owner if kind in ("MATERIAL", "PIN") else None
    if kind == "PIN":
        pin_item = owner.pin_vertex_groups[owner.pin_vertex_groups_index]
    apply_entry(kind, entry, owner, group, pin_item)
    if kind != "CONNECTION":
        invalidate_overlays()
    redraw_all_areas(context)
    return {"FINISHED"}


@bpy.app.handlers.persistent
def forget_selection_records(*_args):
    """load_post, undo_post and redo_post hook: the records are keyed by the
    owner's address, which a file load, an undo or a redo frees and hands out
    again to another owner. A refusal kept
    across the load was drawn under, and re-tried by Reload for, the row of
    the file just opened that sat at the same address and named the same
    path."""
    _accepted.clear()
    _refused.clear()


def forget_refusal(owner, prop: str) -> None:
    """Drop the refusal drawn under *owner*'s *prop* row."""
    _refused.pop(_key(owner, prop), None)


class reported_by_caller:
    """While open, a refused choice is recorded but not reported to the Info
    log: the operator or tool setting it reports the refusal itself."""

    def __enter__(self):
        _quiet[0] += 1
        return self

    def __exit__(self, *_exc):
        _quiet[0] -= 1
        return False


def draw_refusal(layout, owner, prop: str) -> None:
    """The refusal of *owner*'s *prop* row, under it, one line per sentence."""
    refusal = row_refusal(owner, prop)
    if refusal is None:
        return
    col = layout.column(align=True)
    col.alert = True
    for i, line in enumerate(_lines(refusal)):
        col.label(text=line, icon="ERROR" if i == 0 else "BLANK1")


def _lines(text: str, width: int = 60) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        if current and len(current) + 1 + len(word) > width:
            lines.append(current)
            current = word
        else:
            current = f"{current} {word}" if current else word
    if current:
        lines.append(current)
    return lines


def report_refusal(message: str) -> None:
    """Report *message* to the Info log and the status bar.

    The setter has no operator to report through, and an operator Python
    calls reports only to the console. A report made from a running modal
    operator reaches the window manager's log, so one is started on the next
    tick. Without a window (``--background``) the console is all there is.
    """
    print(f"ZOZO's Contact Solver: {message}")
    if bpy.app.background:
        return

    def start():
        wm = bpy.context.window_manager
        if wm is None or not wm.windows:
            return None
        with bpy.context.temp_override(window=wm.windows[0]):
            bpy.ops.ppf.report_refusal("INVOKE_DEFAULT", message=message)
        return None

    once(start)


# [node] none: no button; it carries a refusal to the Info log
# [feature] op:ppf.report_refusal
class PPF_OT_ReportRefusal(Operator):
    """Report a refusal to the Info log (internal)."""

    bl_idname = "ppf.report_refusal"
    bl_label = "Report Refusal (internal)"
    bl_options = {"INTERNAL"}

    # [feature] prop:PPF_OT_ReportRefusal.message
    message: StringProperty(options={"SKIP_SAVE"})  # pyright: ignore

    _timer = None

    def invoke(self, context, event):
        from ..core.utils import attach_modal

        self._timer = attach_modal(self, context, 0.0)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        self.report({"ERROR"}, self.message)
        return {"CANCELLED"}

    def modal(self, context, event):
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        context.window_manager.event_timer_remove(self._timer)
        self.report({"ERROR"}, self.message)
        return {"FINISHED"}

