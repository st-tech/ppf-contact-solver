# File: addon_host_tests/_modal_operators_hold_no_id_pointer_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A modal operator lives across timer ticks, and an undo frees every ID struct
# it holds a reference to: Fetch All kept ``self._scene = context.scene`` and,
# after an undo while its frames were applied, ended in "StructRNA of type
# Scene has been removed" with every frame applied. The scene is kept by its
# session uid (``self._scene_uid``) and looked up when it is needed.
#
# The check reads blender_addon/ui and core: no ``self.<name> = <...>.scene``
# of the context or of bpy.data (the scene itself, not its uid), except the
# scene watch of a staged encode, which an undo ends first
# (core/async_op.py _history_moves).
#
#   python -m pytest addon_host_tests/_modal_operators_hold_no_id_pointer_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "blender_addon"

# file -> why a held scene is safe there
EXEMPT = {
    "core/sliced_run.py": "the staged encode ends on an undo before it reads it",
}


def _held_scenes(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if not isinstance(node, ast.Assign):
            continue
        value = node.value
        if not (isinstance(value, ast.Attribute) and value.attr == "scene"):
            continue
        for target in node.targets:
            if (isinstance(target, ast.Attribute)
                    and isinstance(target.value, ast.Name)
                    and target.value.id == "self"):
                yield node.lineno, target.attr


def test_no_operator_holds_a_scene_across_ticks():
    found = []
    for folder in ("ui", "core"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            rel = path.relative_to(ROOT).as_posix()
            if rel in EXEMPT:
                continue
            found += [f"{rel}:{line} self.{name}" for line, name
                      in _held_scenes(path)]
    assert not found, (
        "an undo frees the scene a held reference points at; keep "
        "scene.session_uid instead: " + ", ".join(found))


if __name__ == "__main__":
    test_no_operator_holds_a_scene_across_ticks()
    print("ok")
