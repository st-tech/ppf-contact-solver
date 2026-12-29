# File: _key_interpolation_is_bulk_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Setting the interpolation of every key of a curve goes through
# ``core.utils.set_linear_keys``, one bulk write a curve. A Python loop over
# the keyframe points froze the window for 22 s at the end of a rod bake of
# 40 million keys. The loops listed below each run over a handful of keys.
#
#   python -m pytest addon_host_tests/_key_interpolation_is_bulk_.py

from __future__ import annotations

import ast

from conftest import ADDON_ROOT

# (file, function): why its curves are short.
SHORT = {
    ("core/pc2.py", "sync_cache_visibility_keys"): "two keys a curve",
    ("ui/dynamics/bake_ops.py", "_process_one_frame_mesh"): "three keys a curve",
}


def loops_setting_interpolation(tree):
    """``(function name, line)`` of every loop over ``keyframe_points`` that
    assigns every point's interpolation unconditionally."""
    found = []
    for function in ast.walk(tree):
        if not isinstance(function, ast.FunctionDef):
            continue
        for loop in ast.walk(function):
            if not (isinstance(loop, ast.For)
                    and isinstance(loop.iter, ast.Attribute)
                    and loop.iter.attr == "keyframe_points"
                    and isinstance(loop.target, ast.Name)):
                continue
            for statement in loop.body:
                if isinstance(statement, ast.Assign) and any(
                        isinstance(t, ast.Attribute) and t.attr == "interpolation"
                        and isinstance(t.value, ast.Name)
                        and t.value.id == loop.target.id
                        for t in statement.targets):
                    found.append((function.name, loop.lineno))
    return found


def test_the_check_sees_a_per_key_loop():
    sample = ast.parse(
        "def f(fc):\n"
        "    for kp in fc.keyframe_points:\n"
        "        kp.interpolation = 'LINEAR'\n")
    assert loops_setting_interpolation(sample) == [("f", 2)]


def test_no_long_curve_is_written_key_by_key():
    found = {}
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        rel = path.relative_to(ADDON_ROOT).as_posix()
        if rel.startswith("debug/"):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for name, line in loops_setting_interpolation(tree):
            found[(rel, name)] = line
    # A loop listed and gone is taken off the list; a new one calls
    # set_linear_keys.
    assert sorted(found) == sorted(SHORT), found
