# File: addon_host_tests/_mcp_keyframe_results_read_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every keyframe_insert and keyframe_delete in the MCP tools reads what it
# returns.
#
# Blender inserts no key into, and deletes none from, a locked or sampled
# F-curve: it prints a warning and returns False. set_group_material_keyframe
# and set_scene_keyframe called keyframe_insert as a statement, so they
# reported "Keyframed" for a key that was never written, and the removals a
# key removed that was still there. A call whose result is thrown away is
# what this finds.
#
#   python -m pytest addon_host_tests/_mcp_keyframe_results_read_.py

from __future__ import annotations

import ast

from conftest import ADDON_ROOT

_CALLS = {"keyframe_insert", "keyframe_delete"}


def _discarded(tree):
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Expr)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and node.value.func.attr in _CALLS
        ):
            yield node.lineno, node.value.func.attr


def test_mcp_keyframe_calls_read_their_result():
    found = []
    for path in sorted((ADDON_ROOT / "mcp").rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found += [f"{path.relative_to(ADDON_ROOT)}:{line} {name}"
                  for line, name in _discarded(tree)]
    assert not found, (
        "keyframe calls whose False (no key written) is never read:\n  "
        + "\n  ".join(found))


def test_the_check_sees_a_discarded_result():
    tree = ast.parse(
        "g.keyframe_insert(data_path='a', frame=1)\n"
        "if not g.keyframe_delete(data_path='a', frame=1):\n    pass\n")
    assert [name for _line, name in _discarded(tree)] == ["keyframe_insert"]
