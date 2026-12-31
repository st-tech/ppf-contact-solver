# File: _material_captions_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two material fields must stay tellable apart at the default sidebar width.
# "Bending Stiffness (Warp)" and "(Weft)" were both cut to "Bending
# Stiffness (...", and Shrink X and Shrink Y shared one row too narrow for any
# caption, so the panel showed two bare numbers.
# Run: python -m pytest addon_host_tests/_material_captions_.py

from __future__ import annotations

import ast
import pathlib

PANELS = pathlib.Path(__file__).resolve().parents[1] / "blender_addon" / "ui" / "dynamics" / "panels.py"
DIRECTIONAL = {"bend_warp", "bend_weft", "warp_scale", "weft_scale"}


def _tree():
    return ast.parse(PANELS.read_text("utf-8"))


def _material_calls(node):
    for n in ast.walk(node):
        if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_material_prop":
            yield n


def test_no_material_field_shares_a_row():
    functions = [n for n in ast.walk(_tree()) if isinstance(n, ast.FunctionDef)]
    for fn in functions:
        rows = {t.id for a in ast.walk(fn) if isinstance(a, ast.Assign)
                and isinstance(a.value, ast.Call) and getattr(a.value.func, "attr", "") == "row"
                for t in a.targets if isinstance(t, ast.Name)}
        shared = [c.lineno for c in _material_calls(fn)
                  if isinstance(c.args[0], ast.Name) and c.args[0].id in rows]
        assert not shared, f"{fn.name}: material fields in a row, lines {shared}"


def test_warp_and_weft_are_drawn_under_a_heading():
    for call in _material_calls(_tree()):
        name = call.args[2]
        assert not (isinstance(name, ast.Constant) and name.value in DIRECTIONAL), (
            f"line {call.lineno}: draw {name.value} with _draw_warp_weft, "
            "its own name is cut to the same text as its pair's")
