# File: addon_host_tests/_mcp_encodes_are_staged_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A handler that calls an operator which encodes the scene runs every encode
# inside the one call the task pump made, so the interface stands still for
# the whole of it. The handlers hand such an operator to `_press_staged`,
# which presses it as the panel does (mcp/deferred.py).

from __future__ import annotations

import ast
from pathlib import Path

ADDON = Path(__file__).resolve().parent.parent / "blender_addon"

# Fetch All encodes nothing, but its topology check reads every pinned vertex.
ENCODING = {"transfer", "run", "resume", "resume_from", "update_params",
            "fetch_remote_data"}


def _is_solver_op(node) -> bool:
    return (isinstance(node, ast.Attribute) and node.attr in ENCODING
            and ast.unparse(node.value) == "bpy.ops.solver")


def _called_and_staged():
    called, staged = [], set()
    for path in sorted((ADDON / "mcp").rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not isinstance(node, ast.Call):
                continue
            if _is_solver_op(node.func):
                called.append((path.name, node.lineno, node.func.attr))
            if ast.unparse(node.func) == "_press_staged" and node.args \
                    and _is_solver_op(node.args[0]):
                staged.add(node.args[0].attr)
    return called, staged


def test_no_handler_calls_an_encoding_operator_itself():
    called, staged = _called_and_staged()
    assert called == []
    assert staged == ENCODING


def test_no_handler_checks_the_topology_beside_its_operator():
    """The operator pressed runs the check in its stages, and the reply carries
    what it said (``ui.solver.topology_said``). A handler that asked as well
    read every pinned vertex a second time, inside one call."""
    asking = [
        path.name for path in sorted((ADDON / "mcp").rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, (ast.Name, ast.Attribute, ast.alias))
        and {getattr(node, key, "") for key in ("id", "attr", "name")}
        & {"mesh_topology_stale_message", "validate_mesh_hash", "compute_mesh_hash"}]
    assert asking == []
