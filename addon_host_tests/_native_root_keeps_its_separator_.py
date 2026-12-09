# File: addon_host_tests/_native_root_keeps_its_separator_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A native solver path trimmed of its trailing separator keeps the separator
# where it IS the path: `D:\` trimmed to `D:` names the current directory on
# drive D, and `/` trimmed to nothing joins onto the current directory.

from __future__ import annotations

import ast
import os

import pytest

from conftest import load_addon_module

_ADDON = os.path.join(os.path.dirname(__file__), "..", "blender_addon")


@pytest.mark.parametrize("path, separators, want", [
    ("D:\\", "/\\", "D:\\"),
    ("D:/", "/\\", "D:/"),
    ("D:\\ppf\\", "/\\", "D:\\ppf"),
    ("D:\\ppf\\\\", "/\\", "D:\\ppf"),
    ("\\\\srv\\share\\", "/\\", "\\\\srv\\share"),
    ("/", "/", "/"),
    ("//", "/", "/"),
    ("/opt/ppf/", "/", "/opt/ppf"),
    ("/opt/ppf", "/", "/opt/ppf"),
    ("", "/", ""),
])
def test_trim_root(path, separators, want):
    assert load_addon_module("core.connection").trim_root(path, separators) == want


def test_no_native_root_is_trimmed_by_hand():
    """Every trailing-separator trim of a native root goes through trim_root."""
    hits = []
    for rel in ("core/connection.py", "mcp/handlers/connection.py", "ui/main_panel.py"):
        tree = ast.parse(open(os.path.join(_ADDON, rel)).read())
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "rstrip" and node.args
                    and isinstance(node.args[0], ast.Constant)
                    and node.args[0].value in ("/", "/\\")
                    and not _in_trim_root(tree, node)):
                hits.append(f"{rel}:{node.lineno}")
    assert hits == []


def _in_trim_root(tree, target) -> bool:
    for fn in ast.walk(tree):
        if isinstance(fn, ast.FunctionDef) and fn.name == "trim_root":
            return any(n is target for n in ast.walk(fn))
    return False
