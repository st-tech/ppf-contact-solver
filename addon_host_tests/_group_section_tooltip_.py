# File: _group_section_tooltip_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The fold arrow of a group's pin section heads a "Transform" section on a
# Static group, and one property tooltip serves both, so it has to name both.
# It said "Toggle visibility of pinned vertex group" over "Transform".
# Run: python -m pytest addon_host_tests/_group_section_tooltip_.py

from __future__ import annotations

import ast
import json
import pathlib

ADDON = pathlib.Path(__file__).resolve().parents[1] / "blender_addon"


def _show_pin_description() -> str:
    tree = ast.parse((ADDON / "ui" / "object_group.py").read_text("utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "show_pin":
            for keyword in node.annotation.keywords:
                if keyword.arg == "description":
                    return ast.literal_eval(keyword.value)
    raise AssertionError("ObjectGroup.show_pin has no description")


def test_tooltip_names_both_sections():
    text = _show_pin_description().lower()
    assert "pin" in text and "transform" in text, text


def test_tooltip_is_in_every_catalog():
    text = _show_pin_description()
    for catalog in sorted((ADDON / "i18n").glob("*.json")):
        assert text in json.loads(catalog.read_text("utf-8")), catalog.name
