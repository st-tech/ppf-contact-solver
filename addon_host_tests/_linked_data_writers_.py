# File: addon_host_tests/_linked_data_writers_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every module that writes into object data says what it does about data
# linked from another .blend.
#
# Blender takes such a write and drops it on save, so a writer without a
# refusal reports work that is gone on the next open. A new module that calls
# one of these writers has to refuse such data (or be listed here with the
# reason it cannot meet any).

from __future__ import annotations

import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

WRITERS = re.compile(
    r"\.to_mesh\((?:me|obj\.data)\)"
    r"|\.shape_key_add\("
    r"|\.vertices\[[^\]]*\]\.(?:co\b\s*=[^=]|keyframe_insert)"
    r"|vertex_groups\.new\("
    r"|attributes\.new\("
)

GUARDS = ("linked_data_refusal", "edit_mode_refusal", "library")

# Module -> why it needs no guard of its own.
ELSEWHERE = {
    "core/numpy_mesh_utils.py": "write_solved_folds is called by Start From "
                                "This Frame, which refuses linked data first",
    "core/pin_keys.py": "its stamp is written by Make Keyframe, which "
                        "refuses linked data first",
    "core/utils.py": "triangulate_degenerate_faces runs behind the "
                     "edit_mode_refusal of the operator calling it",
    "mesh_ops/finished_ops.py": "it writes only into the mesh it has just "
                                "made for the view, never into a piece's",
}


def test_data_writers_refuse_linked_data():
    unguarded = []
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "tests/", "wheels/")):
            continue
        source = path.read_text(encoding="utf-8")
        if not WRITERS.search(source) or name in ELSEWHERE:
            continue
        if not any(guard in source for guard in GUARDS):
            unguarded.append(name)
    assert not unguarded, (
        f"{unguarded} write into object data without refusing data linked "
        "from another .blend; see core/linked_data.py"
    )


def test_listed_exceptions_still_write():
    for name in ELSEWHERE:
        assert WRITERS.search((ADDON / name).read_text(encoding="utf-8")), name
