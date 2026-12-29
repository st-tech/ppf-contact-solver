# File: _sliced_tools_defer_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""A tool that presses a sliced operator lets the interface turn.

``bpy.ops.x.y(...)`` called by a handler runs every slice of the operator
inside the call, so the interface stands still for the whole of it. A handler
yields a ``deferred.Press`` instead. The sites that still call one directly are
listed here with why.

And an operator's steps report an ERROR through ``told(...)``: once the run is
modal, ``bpy.ops`` no longer raises the report to the tool, which hears it
only there.
"""

import ast

from conftest import ADDON_ROOT

# The handler's own work, not the operator's, is what takes long there, or the
# operator reads a context override that does not outlive the call.
ALLOWED = {
    "object.add_objects_to_group":
        "reads a temp_override selection; under 100 ms at 200k vertices",
    "ssh.remove_isolated_vertices": "the tool deletes without pressing it",
}

CALLERS = ["mcp/handlers", "core/mutation.py"]


def _trees(paths):
    for name in paths:
        path = ADDON_ROOT / name
        for file in ([path] if path.is_file() else sorted(path.rglob("*.py"))):
            yield file, ast.parse(file.read_text(encoding="utf-8"))


def _stepped_classes():
    for file, tree in _trees(["mesh_ops", "ui", "ops"]):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(
                    isinstance(base, ast.Name)
                    and base.id in ("SteppedOperator", "_RepairBase")
                    for base in node.bases):
                yield file, tree, node


def _idnames():
    names = set()
    for _file, _tree, node in _stepped_classes():
        for item in node.body:
            if (isinstance(item, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == "bl_idname"
                            for t in item.targets)):
                names.add(item.value.value)
    return names


def _pressed():
    """The operators a tool yields a Press of."""
    names = set()
    for _file, tree in _trees(CALLERS):
        for node in ast.walk(tree):
            if (isinstance(node, ast.Call) and node.args
                    and ast.unparse(node.func) == "Press"):
                chain = ast.unparse(node.args[0])
                # ``_apply`` presses the repair it is handed.
                names.add(chain.removeprefix("bpy.ops."))
            elif (isinstance(node, ast.Call) and node.args
                    and ast.unparse(node.func).startswith("_apply")):
                names.add(ast.unparse(node.args[0]).removeprefix("bpy.ops."))
    return names


def test_no_tool_runs_a_sliced_operator_inside_the_call():
    idnames = _idnames()
    assert {"object.scan_mesh_defects", "object.snap_to_vertices",
            "object.make_pin_keyframe"} <= idnames
    found = []
    for file, tree in _trees(CALLERS):
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            chain = ast.unparse(node.func)
            if chain.startswith("bpy.ops.") and chain[8:] in idnames - set(ALLOWED):
                found.append(f"{file.name}:{node.lineno} {chain}")
    assert not found, found


def test_sliced_steps_report_errors_where_a_tool_hears_them():
    pressed = _pressed()
    assert {"object.scan_mesh_defects", "object.merge_by_distance",
            "object.make_pin_keyframe"} <= pressed
    found = []
    files = {
        file: tree for file, tree, node in _stepped_classes()
        if any(isinstance(item, ast.Assign) and ast.unparse(item.targets[0]) == "bl_idname"
               and item.value.value in pressed for item in node.body)
    }
    for file, tree in files.items():
        for function in ast.walk(tree):
            if not isinstance(function, ast.FunctionDef) or not any(
                    isinstance(n, (ast.Yield, ast.YieldFrom))
                    for n in ast.walk(function)):
                continue
            for call in ast.walk(function):
                if (isinstance(call, ast.Call)
                        and isinstance(call.func, ast.Attribute)
                        and call.func.attr == "report"
                        and call.args and "'ERROR'" in ast.dump(call.args[0])
                        and isinstance(call.func.value, ast.Name)):
                    found.append(f"{file.name}:{call.lineno}")
    assert not found, found
