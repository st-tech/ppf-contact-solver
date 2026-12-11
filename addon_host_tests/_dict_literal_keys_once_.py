# File: addon_host_tests/_dict_literal_keys_once_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# No dict literal in the add-on names one key twice.
#
# Python keeps the last value of a repeated key and says nothing. The MCP
# argument bounds table held "set_velocity_keyframe" twice, once for its
# angular_axis and once for its index, so the tool's schema lost the axis's
# bounds and enum while add_velocity_keyframe kept them. Every literal key
# (a string, a number, a name, a dotted name) is compared within its dict.
#
#   python -m pytest addon_host_tests/_dict_literal_keys_once_.py

from __future__ import annotations

import ast

from conftest import ADDON_ROOT


def _key(node):
    if isinstance(node, ast.Constant):
        return ("constant", repr(node.value))
    if isinstance(node, (ast.Name, ast.Attribute)):
        return ("name", ast.unparse(node))
    return None


def _repeated(tree):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Dict):
            continue
        seen = set()
        for key in node.keys:
            if key is None:  # a ** expansion
                continue
            spelled = _key(key)
            if spelled is None:
                continue
            if spelled in seen:
                yield key.lineno, spelled[1]
            seen.add(spelled)


def test_no_dict_literal_repeats_a_key():
    found = []
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue  # compiled copies, not source
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found += [f"{path.relative_to(ADDON_ROOT)}:{line} {key}"
                  for line, key in _repeated(tree)]
    assert not found, "dict literals that repeat a key:\n  " + "\n  ".join(found)


def test_the_check_sees_a_repeat():
    tree = ast.parse('X = {"a": 1, "b": 2, "a": 3, K: 4, K: 5}')
    assert [key for _line, key in _repeated(tree)] == ["'a'", "K"]
