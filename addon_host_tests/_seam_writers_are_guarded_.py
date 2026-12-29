# File: addon_host_tests/_seam_writers_are_guarded_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The buttons, the MCP tools and Tailor mode change seams through a few
# functions of mesh_ops/seam_ops.py, and those refuse during a job and on a
# linked scene. A new function that stores seams or moves a piece without that
# check, or a new module that stores seams itself, is reported here.
#
#   python -m pytest addon_host_tests/_seam_writers_are_guarded_.py

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
SEAM_OPS = ADDON / "mesh_ops" / "seam_ops.py"

# The calls that store seams or move a sewn piece.
_WRITES = {"write_seams", "_apply_world_translation"}
# Restores what a refused call had before it.
_MAY_STORE = {"mesh_ops/seam_ops.py", "mesh_ops/refine_ops.py", "mcp/handlers/seam.py"}


def _calls(node) -> set:
    return {
        call.func.attr if isinstance(call.func, ast.Attribute) else getattr(call.func, "id", "")
        for call in ast.walk(node)
        if isinstance(call, ast.Call)
    }


def test_every_seam_writer_checks_it_may_write():
    tree = ast.parse(SEAM_OPS.read_text(encoding="utf-8"))
    writers = {
        node.name: _calls(node)
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name != "write_seams"
        and _calls(node) & _WRITES
    }
    assert {"add_seam", "remove_seam", "update_seam", "bring_steps"} <= set(writers)
    unchecked = sorted(n for n, calls in writers.items() if "_require_writable" not in calls)
    assert not unchecked, f"these write seams without _require_writable: {unchecked}"


def test_only_the_seam_functions_store_seams():
    found = []
    for path in ADDON.rglob("*.py"):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith("debug/") or name in _MAY_STORE:
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and node.attr == "seams_json" and isinstance(node.ctx, ast.Store):
                found.append(f"{name}:{node.lineno}")
    assert not found, f"seams_json is stored outside the seam functions: {found}"
