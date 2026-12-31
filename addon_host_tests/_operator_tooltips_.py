# File: addon_host_tests/_operator_tooltips_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Blender shows an operator's docstring as the button's tooltip, so one written
# for a developer reaches the user as it stands: the Transfer button's read
# "overwriting data.pickle and param.pickle ... Use ``Delete Remote Data``".

from __future__ import annotations

import ast
import re
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
MARKUP = re.compile(r"``|:(?:func|class|meth|mod|data):`|\.pickle\b")


def _tooltips():
    """``(file, class, text)`` of every operator whose docstring is its tooltip."""
    for path in sorted(ADDON.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.ClassDef):
                continue
            assigned = {t.id for s in node.body if isinstance(s, ast.Assign)
                        for t in s.targets if isinstance(t, ast.Name)}
            defines = {s.name for s in node.body if isinstance(s, ast.FunctionDef)}
            if ("bl_idname" not in assigned or "bl_description" in assigned
                    or "description" in defines):
                continue
            doc = ast.get_docstring(node)
            if doc:
                yield path.relative_to(ADDON), node.name, doc


def test_no_tooltip_shows_developer_markup():
    found = list(_tooltips())
    assert len(found) > 100, "the operators were not found"
    bad = [f"{path} {name}: {MARKUP.search(doc).group(0)}"
           for path, name, doc in found if MARKUP.search(doc)]
    assert not bad, "\n".join(bad)
