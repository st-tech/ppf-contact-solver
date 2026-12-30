# File: _modal_text_is_cancelled_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A modal operator that writes a header or status text has a `cancel`, which
# Blender calls when it ends the operator itself; without one the text stays.

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"


def _lacking():
    for path in ADDON.rglob("*.py"):
        if "debug" in path.relative_to(ADDON).parts:
            continue
        source = path.read_text(encoding="utf-8")
        for node in ast.walk(ast.parse(source)):
            if not isinstance(node, ast.ClassDef):
                continue
            names = {f.name for f in node.body if isinstance(f, ast.FunctionDef)}
            body = ast.get_source_segment(source, node)
            writes = "header_text_set(" in body or "status_text_set(" in body
            if "modal" in names and writes and "cancel" not in names:
                yield f"{path.relative_to(ADDON).as_posix()}:{node.name}"


def test_modal_text_is_cleared_when_blender_cancels():
    assert sorted(_lacking()) == []
