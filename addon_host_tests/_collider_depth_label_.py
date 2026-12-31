# File: _collider_depth_label_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An invisible wall or sphere's `thickness` is how deep a vertex may be inside
# it and still be pushed out. Labeled "Thickness" it read as a physical size:
# a solid sphere collider "Thickness 1 m". The stored name stays.
# Run: python -m pytest addon_host_tests/_collider_depth_label_.py

from __future__ import annotations

import ast
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
LABEL = "Max Penetration Depth"


def _label_of(prop: str) -> str:
    tree = ast.parse((ROOT / "blender_addon/ui/state_types.py").read_text("utf-8"))
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and cls.name == "InvisibleColliderItem":
            for node in cls.body:
                if isinstance(node, ast.AnnAssign) and node.target.id == prop:
                    return next(k.value.value for k in node.annotation.keywords if k.arg == "name")
    raise AssertionError(f"InvisibleColliderItem has no property {prop}")


def test_the_label_says_what_the_number_is():
    assert _label_of("thickness") == LABEL


def test_every_language_names_it():
    for catalog in sorted((ROOT / "blender_addon/i18n").glob("*.json")):
        assert json.loads(catalog.read_text("utf-8")).get(LABEL), catalog.name


def test_docs_use_the_label():
    docs = ROOT / "docs/blender_addon"
    for name in ("workflow/constraints/colliders.md", "workflow/node_reference.md",
                 "integrations/python_api.md"):
        for line in (docs / name).read_text("utf-8").splitlines():
            if name.endswith("colliders.md") or "Invisible " in line or "`thickness` " in line:
                assert "**Thickness**" not in line, f"{name}: {line}"
