# File: addon_host_tests/_group_data_paths_from_slots_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The add-on asks Blender for a data path (``path_from_id``) in three places
# only. Blender searches every collection of the add-on's state for the
# struct, so a call costs 70 to 200 ms with thousands of objects or merge pairs
# assigned. A group's path comes from its slot (``group_data_path``) and the
# state's is a constant (``state_data_path``): Delete Group, Duplicate Group and
# every other group reset made the call once, 200 ms with 3000 objects.

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parent.parent / "blender_addon"

# (file, function): one call for a whole reply or for one keyframe tool call.
ALLOWED = {
    ("mcp/handlers/presets.py", "_keyframed"),
    ("mcp/handlers/material_keyframes.py", "_refuse_unkeyable"),
    ("mcp/handlers/material_keyframes.py", "_set_key_interpolation"),
}


def _calls():
    for path in sorted(ADDON.rglob("*.py")):
        rel = path.relative_to(ADDON).as_posix()
        if rel.startswith(("debug/", "tests/")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for n in ast.walk(fn):
                if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                        and n.func.attr == "path_from_id"):
                    yield rel, fn.name


def test_path_from_id_is_asked_only_where_one_path_serves_a_report():
    unknown = {pair for pair in _calls()} - ALLOWED
    assert not unknown, (
        "path_from_id searches every collection of the add-on's state: use "
        "group_data_path / state_data_path, or build the path from the slot: "
        f"{sorted(unknown)}"
    )
