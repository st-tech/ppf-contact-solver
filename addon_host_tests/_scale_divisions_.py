# File: addon_host_tests/_scale_divisions_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Nothing in the add-on divides by the raw interface scale.
#
# Blender reads it as 0 with no window drawn (background mode on Windows), and a
# panel that wraps its text by it then stops with a ZeroDivisionError. A width
# is divided by `core.utils.ui_scale`, which reads that 0 as 1.
#
#   python -m pytest addon_host_tests/_scale_divisions_.py

from __future__ import annotations

import ast

from conftest import ADDON_ROOT


def _divides_by_it(tree):
    for node in ast.walk(tree):
        if not (isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv))):
            continue
        if any(isinstance(part, ast.Attribute) and part.attr == "ui_scale"
               for part in ast.walk(node.right)):
            yield node.lineno


def test_no_division_by_the_raw_interface_scale():
    found = []
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        if "wheels" in path.parts or "debug" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found += [f"{path.relative_to(ADDON_ROOT)}:{line}" for line in _divides_by_it(tree)]
    assert not found, found
