# File: _long_labels_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A label renders one line and Blender cuts the middle of what does not fit, so
# "Needs two or more objects in SOLID or PDRD groups" read "Needs two or
# mo... or PDRD groups" in the Mesh Repair panel. A sentence drawn in the
# sidebar goes through draw_hint / draw_wrapped, which wrap to its width.
# A popup dialog sets its own width and is left to it.
# Run: python -m pytest addon_host_tests/_long_labels_.py

from __future__ import annotations

import ast
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"
LIMIT = 40
# A list row is a table cell of data and cannot wrap, and bake_ops draws its
# long lines from a helper of its 420 px bake dialogs.
EXEMPT = {"ui/dynamics/ui_lists.py", "ui/dynamics/bake_ops.py"}
POPUPS = ("invoke_props_dialog", "invoke_popup", "invoke_confirm")


def _template(node) -> str:
    """The fixed text a label argument starts from, or "" when it is data."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Call):
        name = getattr(node.func, "id", getattr(node.func, "attr", ""))
        if name == "iface_" and node.args:
            return _template(node.args[0])
        if name == "format":
            return _template(node.func.value)
    if isinstance(node, ast.IfExp):
        return max(_template(node.body), _template(node.orelse), key=len)
    return ""


def _popup_nodes(tree) -> set:
    """Every node of a class that opens a popup, which sets its own width."""
    inside = set()
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and any(
                isinstance(n, ast.Attribute) and n.attr in POPUPS for n in ast.walk(cls)):
            inside.update(ast.walk(cls))
    return inside


def long_labels():
    for folder in ("ui", "mesh_ops"):
        for path in sorted((ADDON / folder).rglob("*.py")):
            name = path.relative_to(ADDON).as_posix()
            if name in EXEMPT:
                continue
            tree = ast.parse(path.read_text("utf-8"))
            popup = _popup_nodes(tree)
            for node in ast.walk(tree):
                if node in popup or not (isinstance(node, ast.Call)
                                         and getattr(node.func, "attr", "") == "label"):
                    continue
                for keyword in node.keywords:
                    if keyword.arg == "text" and len(_template(keyword.value)) >= LIMIT:
                        yield f"{name}:{node.lineno}: {_template(keyword.value)}"


def test_no_long_sentence_in_one_label():
    found = list(long_labels())
    assert not found, "draw these with draw_hint / draw_wrapped:\n" + "\n".join(found)


# A popup is invoke_props_dialog's width wide (300 px when none is given), and
# a character of its text takes about 6 px.
_DIALOG_WIDTH, _CHAR_PX = 300, 6


def _narrow_dialog_labels():
    for path in sorted((ADDON / "ui").rglob("*.py")):
        tree = ast.parse(path.read_text("utf-8"))
        for cls in ast.walk(tree):
            if not isinstance(cls, ast.ClassDef):
                continue
            widths = [
                next((k.value.value for k in n.keywords if k.arg == "width"), _DIALOG_WIDTH)
                for n in ast.walk(cls)
                if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "invoke_props_dialog"
            ]
            if not widths:
                continue
            for node in ast.walk(cls):
                if not (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "label"):
                    continue
                for keyword in node.keywords:
                    text = _template(keyword.value) if keyword.arg == "text" else ""
                    if len(text) * _CHAR_PX > min(widths):
                        yield f"{path.name}:{node.lineno}: {min(widths)} px: {text}"


def test_dialog_is_wide_enough_for_its_lines():
    found = list(_narrow_dialog_labels())
    assert not found, "widen the dialog:\n" + "\n".join(found)
