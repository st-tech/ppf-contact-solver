# File: addon_host_tests/_mcp_bulk_reads_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Reads that run on Blender's main thread stay linear in bulk reads: no Python
# loop over a mesh's vertices or edges in the two mesh readers, and no
# path_from_id per property (Blender's path_from_id searches every collection
# of the add-on's state, 70 ms a call with 2000 merge pairs).

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parent.parent / "blender_addon"


def _def_node(path: str, name: str) -> ast.FunctionDef:
    tree = ast.parse((ADDON / path).read_text(encoding="utf-8"))
    return next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == name)


def _loops_over(node: ast.AST, attributes: set[str]) -> list[str]:
    found = []
    for n in ast.walk(node):
        iterables = []
        if isinstance(n, ast.For):
            iterables.append(n.iter)
        elif isinstance(n, ast.comprehension):
            iterables.append(n.iter)
        for it in iterables:
            for part in ast.walk(it):
                if isinstance(part, ast.Attribute) and part.attr in attributes:
                    found.append(part.attr)
    return found


def test_get_object_vertices_reads_the_mesh_in_bulk():
    for name in ("_point_positions", "get_object_vertices"):
        fn = _def_node("mcp/handlers/group.py", name)
        assert _loops_over(fn, {"vertices", "verts"}) == []


def test_get_average_edge_length_reads_edges_in_bulk():
    fn = _def_node("mcp/blender_handlers.py", "get_average_edge_length")
    assert _loops_over(fn, {"edges", "vertices"}) == []


def test_material_report_builds_paths_without_path_from_id():
    for path, name in (("mcp/handlers/group.py", "_material_fcurve"),
                       ("mcp/handlers/presets.py", "_keyframed")):
        fn = _def_node(path, name)
        calls = [n for n in ast.walk(fn) if isinstance(n, ast.Call)
                 and isinstance(n.func, ast.Attribute)
                 and n.func.attr == "path_from_id"]
        assert all(not c.args for c in calls), (path, name)
