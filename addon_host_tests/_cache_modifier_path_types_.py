# File: addon_host_tests/_cache_modifier_path_types_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A function that reads the file path of a ContactSolverCache modifier checks
# that the object is a mesh.
#
# Only a mesh's ContactSolverCache is a Mesh Cache modifier with a file path. A
# Hair Curves object carries a Geometry Nodes modifier of the same name, which
# has none, so an unguarded read raises on the first hair object of a scene
# (it did, in the undo and redo step handler, and the objects behind it were
# never reconciled).

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

GETS = ('modifiers.get(MODIFIER_NAME)', 'modifiers.get("ContactSolverCache")')
# Functions that make the modifier themselves, as a Mesh Cache.
MAKES_IT = {"core/pc2.py:setup_mesh_cache_modifier"}
GUARDS = ('"MESH"', "_FILE_BOUND_TYPES")


def _functions(tree):
    return [n for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]


def test_modifier_path_reads_check_the_object_type():
    bare = []
    for path in sorted(ADDON.rglob("*.py")):
        name = path.relative_to(ADDON).as_posix()
        if name.startswith(("debug/", "tests/", "wheels/")):
            continue
        source = path.read_text(encoding="utf-8")
        if not any(get in source for get in GETS):
            continue
        for fn in _functions(ast.parse(source)):
            text = ast.get_source_segment(source, fn) or ""
            if not any(get in text for get in GETS):
                continue
            reads = any(
                isinstance(n, ast.Attribute) and n.attr == "filepath"
                and isinstance(n.value, ast.Name)
                and n.value.id in ("mod", "modifier")
                for n in ast.walk(fn)
            )
            where = f"{name}:{fn.name}"
            if (reads and where not in MAKES_IT
                    and not any(guard in text for guard in GUARDS)):
                bare.append(where)
    assert not bare, (
        f"{bare} read the filepath of a ContactSolverCache modifier without "
        "checking the object is a MESH: a Hair Curves object's is a Geometry "
        "Nodes modifier with no file path"
    )
