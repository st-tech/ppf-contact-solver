# File: _timers_survive_load_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A file load removes every timer that is not persistent, without a word.
#
# Whatever the timer was to do, and any flag set when it was registered, stays
# as it was: a server not restarted, a pump left stopped, a panel that never
# fills in again. A timer is therefore persistent, unless it is listed here
# with the reason losing it is right.

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

DROPPED_BY_A_LOAD = {
    # The one-tick dialogs, reports and cleanups (``core.deferred.once``), each
    # about the file that was open: a dialog about it, Resume's checkpoint
    # dialog, the Info log report of a profile refusal that was already printed
    # and drawn under its row, the cleanup whose pending flag the load_post
    # handler resets. The add-on's unregister takes them away.
    ("core/deferred.py", "run"),
    # The load_post handler ends the Debug Render this advances.
    ("ui/debug_ops.py", "_render_anim_tick"),
    # The load_post handler forgets the reads it was making; the next draw
    # registers it again.
    ("ui/dynamics/overlay_geometry/pins.py", "_read_members_tick"),
    # Auto Apply of an edit in the file that was open. The next edit registers
    # it again.
    ("nodes/editor.py", "_auto_apply"),
    # Reads the map on screen again after a mesh edit. A load takes the map off.
    ("nodes/map_view.py", "_reread"),
}


def test_every_timer_survives_a_file_load_or_says_why_not():
    dropped = set()
    for path in ADDON.rglob("*.py"):
        relative = path.relative_to(ADDON)
        if relative.parts[0] in ("debug", "lib", "tests"):
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call)
                    and ast.unparse(node.func) == "bpy.app.timers.register"):
                continue
            persistent = any(
                keyword.arg == "persistent"
                and ast.unparse(keyword.value) == "True"
                for keyword in node.keywords
            )
            if not persistent:
                dropped.add((relative.as_posix(), ast.unparse(node.args[0])))
    assert dropped == DROPPED_BY_A_LOAD


def test_every_timer_the_load_drops_is_also_taken_away_by_an_unregister():
    """A timer that is not persistent outlives a disable or a reload of the
    add-on (Blender removes only the ones a file load drops): it then reaches
    for operators and properties that are gone. Each is either one-shot through
    ``core.deferred.once``, which the add-on's unregister cancels, or
    unregistered by its own module."""
    for path in ADDON.rglob("*.py"):
        relative = path.relative_to(ADDON)
        if relative.parts[0] in ("debug", "lib", "tests"):
            continue
        if relative.as_posix() == "core/deferred.py":
            continue
        text = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(text)):
            if not (isinstance(node, ast.Call)
                    and ast.unparse(node.func) == "bpy.app.timers.register"):
                continue
            if any(keyword.arg == "persistent"
                   and ast.unparse(keyword.value) == "True"
                   for keyword in node.keywords):
                continue
            callback = ast.unparse(node.args[0])
            assert f"bpy.app.timers.unregister({callback})" in text, (
                f"{relative}: {callback} is a timer a disable or reload leaves "
                "behind; use core.deferred.once, or unregister it in the "
                "module's own unregister")


def test_the_addons_unregister_cancels_the_deferred_timers():
    text = (ADDON / "__init__.py").read_text(encoding="utf-8")
    assert "cancel_deferred()" in text
