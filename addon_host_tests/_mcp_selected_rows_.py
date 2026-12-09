# File: addon_host_tests/_mcp_selected_rows_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool that selects a list row or a pulldown choice for a panel operator puts
# it back when the call is refused or fails: it goes through selected_row, and
# no handler that runs an operator assigns a selection on its own.
#
#   python addon_host_tests/_mcp_selected_rows_.py

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

ADDON = Path(__file__).resolve().parents[1] / "blender_addon"
MCP = ADDON / "mcp"
# The writes a tool reaches: its handlers and the gate they share with the
# scripting API.
SOURCES = [*sorted(MCP.rglob("*.py")), ADDON / "core" / "mutation.py"]

_SELECTION = ("_index", "_selection", "snap_object_a", "snap_object_b")


def _selected_row():
    spec = importlib.util.spec_from_file_location(
        "selected_row", ADDON / "core" / "selected_row.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.selected_row


def _written(node) -> list[str]:
    """Attribute names *node* assigns, by statement or by setattr."""
    if isinstance(node, ast.Call):
        if getattr(node.func, "id", "") != "setattr" or len(node.args) < 2:
            return []
        name = node.args[1]
        return [name.value] if isinstance(name, ast.Constant) else []
    if isinstance(node, ast.Assign):
        targets = node.targets
    elif isinstance(node, (ast.AugAssign, ast.AnnAssign)):
        targets = [node.target]
    else:
        return []
    return [
        part.attr
        for target in targets
        for part in ast.walk(target)
        if isinstance(part, ast.Attribute) and isinstance(part.ctx, ast.Store)
    ]


def _runs_an_operator(function) -> bool:
    return any(
        (isinstance(node, ast.Attribute) and ast.unparse(node).startswith("bpy.ops."))
        or (isinstance(node, ast.Name) and node.id == "_run_operator")
        for node in ast.walk(function)
    )


def _offenders(tree) -> list[str]:
    found = []
    for function in ast.walk(tree):
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        operator = _runs_an_operator(function)
        for node in ast.walk(function):
            for name in _written(node):
                # A pulldown choice is written for an operator or a draw to
                # read, so it is held to the rule wherever it is written.
                if name.endswith("_selection") or (
                    operator and name.endswith(_SELECTION)
                ):
                    found.append(f"{function.name}:{node.lineno} {name}")
    return found


def test_no_handler_assigns_a_selection_past_selected_row():
    offenders = [
        f"{path.name} {where}"
        for path in SOURCES
        for where in _offenders(ast.parse(path.read_text(encoding="utf-8")))
    ]
    assert offenders == []


def test_the_reader_finds_an_assignment():
    source = (
        "def a(group):\n"
        "    group.pin_vertex_groups_index = 1\n"
        "    bpy.ops.object.move()\n"
        "def b(group):\n"
        "    setattr(group, 'velocity_object_selection', 'x')\n"
    )
    assert len(_offenders(ast.parse(source))) == 2
    snap = "def c(s):\n    s.snap_object_a = 'x'\n    bpy.ops.object.snap()\n"
    assert len(_offenders(ast.parse(snap))) == 1


class _Owner:
    def __init__(self, value):
        self.row = value
        self.unset = False

    def property_unset(self, _prop):
        self.unset = True


def test_selected_row_restores_on_failure_only_unless_not_kept():
    selected_row = _selected_row()
    owner = _Owner(0)
    with selected_row(owner, "row", 3):
        assert owner.row == 3
    assert owner.row == 3
    try:
        with selected_row(owner, "row", 5):
            raise RuntimeError("refused")
    except RuntimeError:
        pass
    assert owner.row == 3
    with selected_row(owner, "row", 7, keep=False):
        assert owner.row == 7
    assert owner.row == 3
    blank = _Owner("")
    try:
        with selected_row(blank, "row", "x"):
            raise RuntimeError("refused")
    except RuntimeError:
        pass
    assert blank.unset
