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
    # A dialog about the file that was open.
    ("ui/geometry_cleanup_ops.py", "_open"),
    ("core/pc2.py", "_popup"),
    # Resume's checkpoint dialog, about the file that was open.
    ("ui/solver.py", "_open"),
    # The Info log report of a profile refusal about the file that was open;
    # the refusal was already printed and drawn under its row.
    ("ui/profile_selection.py", "start"),
    # The load_post handler resets the flag that says one is waiting.
    ("ui/dynamics/group_ops.py", "_apply_cleanup"),
    # The load_post handler ends the Debug Render this advances.
    ("ui/debug_ops.py", "_render_anim_tick"),
    # The load_post handler forgets the reads it was making; the next draw
    # registers it again.
    ("ui/dynamics/overlay_geometry/pins.py", "_read_members_tick"),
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
