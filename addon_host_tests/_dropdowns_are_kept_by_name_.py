# File: _dropdowns_are_kept_by_name_.py
# License: Apache v2.0
#
# Every dynamic dropdown whose choice is stored keeps it by name
# (models/enum_props.kept_by_name): stored by position, a list that gained or
# lost an item selected another one.

from __future__ import annotations

import ast
import os

_ADDON = os.path.join(os.path.dirname(__file__), "..", "blender_addon")

# Dropdowns whose position cannot go stale, and why.
_ELSEWHERE = {
    "solver_gpu": "numbered by the device it names",
    "material_preset_selection": "read from the group's values, never stored",
    "items": "example list: an operator's own argument",
    "example": "an operator's own argument",
    "object_uuid": "an operator's own argument",
    "group": "an operator's own argument",
    "param_type": "static items",
    "channel": "an operator's own argument",
}


def test_every_stored_dynamic_dropdown_is_kept_by_name():
    found = []
    for folder in ("ui", "models", "core", "mcp"):
        for root, _, files in os.walk(os.path.join(_ADDON, folder)):
            for name in files:
                if not name.endswith(".py"):
                    continue
                path = os.path.join(root, name)
                with open(path, encoding="utf-8") as f:
                    tree = ast.parse(f.read())
                for cls in ast.walk(tree):
                    if not isinstance(cls, ast.ClassDef):
                        continue
                    for node in cls.body:
                        if not (isinstance(node, ast.AnnAssign)
                                and isinstance(node.annotation, ast.Call)
                                and getattr(node.annotation.func, "id", "") == "EnumProperty"):
                            continue
                        items = [k.value for k in node.annotation.keywords if k.arg == "items"]
                        # A name that is not a constant is a callback.
                        if (items and isinstance(items[0], ast.Name)
                                and not items[0].id.isupper()
                                and node.target.id not in _ELSEWHERE):
                            found.append(f"{os.path.relpath(path, _ADDON)}: {node.target.id}")
    assert not found, "dropdowns stored by position: " + ", ".join(found)
