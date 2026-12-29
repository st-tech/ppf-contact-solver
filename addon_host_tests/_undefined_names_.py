# File: _undefined_names_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# No module of the add-on reads a global name that nothing gives it. Such a
# line raises NameError only when it runs, and a cancel or an error path may
# run in no test: a canceled sliced MCP tool raised one instead of its reply.

import ast
import builtins
import symtable
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"

_GIVEN = set(dir(builtins)) | {"__builtins__", "__file__", "__path__", "__class__", "__module__", "__qualname__", "__annotations__"}


def undefined_names(source: str, path: str) -> set:
    """The global names *source* reads and never binds."""
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names)
           for n in ast.walk(ast.parse(source))):
        return set()
    top = symtable.symtable(source, path, "exec")
    bound, read = set(), set()

    def walk(table):
        for symbol in table.get_symbols():
            name = symbol.get_name()
            if table is top and (symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace()):
                bound.add(name)
            elif symbol.is_declared_global() and symbol.is_assigned():
                bound.add(name)
            if symbol.is_referenced() and (table is top or symbol.is_global()):
                read.add(name)
        for child in table.get_children():
            walk(child)

    walk(top)
    return read - bound - _GIVEN


def test_it_sees_a_name_nothing_gives():
    assert undefined_names("def f():\n    def g():\n        raise Missing()\n    return g\n", "x") == {"Missing"}
    assert undefined_names("import os\nA = 1\ndef f():\n    global B\n    B = 2\n    return os, A, B, len\n", "x") == set()


def test_no_module_reads_an_undefined_name():
    found = {}
    for path in sorted(ADDON.rglob("*.py")):
        if "__pycache__" in path.parts or "wheels" in path.parts:
            continue
        names = undefined_names(path.read_text(encoding="utf-8"), str(path))
        if names:
            found[str(path.relative_to(ADDON))] = sorted(names)
    assert not found, f"undefined names: {found}"
