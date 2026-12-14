# File: addon_host_tests/_api_reads_values_like_tools_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A script's call and an MCP call that do one job read their values by one
# rule. Two ways the scripting API (blender_addon/ops/api) could slip past it
# are closed here, so a new API function cannot reopen them:
#
#   1. A tool body is called through _handler_result, which reads the
#      arguments as the tool's wrapper does (mcp.decorators.api_arguments:
#      types, finite numbers, enum spelling). Calling ``_original_func``
#      anywhere else in ops/api hands the body raw arguments, as the API did
#      before pass 47, when a NaN reached a property.
#   2. A proxy that assigns what a script gives it to a setting (``__setattr__``
#      of the scene, group and collider parameter proxies) reads the value with
#      mcp.decorators.api_value first, which refuses a NaN, an infinity and a
#      number past single precision.
#
#   python -m pytest addon_host_tests/_api_reads_values_like_tools_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "blender_addon" / "ops" / "api"


def _modules():
    for path in sorted(API.glob("*.py")):
        yield path, ast.parse(path.read_text(encoding="utf-8"))


def _names_in(node) -> set[str]:
    names = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute):
            names.add(sub.attr)
        elif isinstance(sub, ast.Name):
            names.add(sub.id)
    return names


def test_a_tool_body_is_called_only_through_handler_result():
    offenders = []
    for path, tree in _modules():
        for func in [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)]:
            if func.name == "_handler_result":
                continue
            for node in ast.walk(func):
                if isinstance(node, ast.Attribute) and node.attr == "_original_func":
                    offenders.append(f"{path.name}:{node.lineno} {func.name}")
    assert not offenders, (
        "ops/api calls a tool body without _handler_result, so its arguments "
        "are not read as the tool reads them:\n  " + "\n  ".join(offenders))


def test_handler_result_reads_the_arguments_like_the_wrapper():
    tree = ast.parse((API / "solver.py").read_text(encoding="utf-8"))
    func = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "_handler_result")
    assert {"api_arguments", "settle_shared_uuids"} <= _names_in(func)


def test_every_parameter_proxy_reads_a_value_before_storing_it():
    offenders = []
    seen = 0
    for path, tree in _modules():
        for cls in [n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)]:
            for func in cls.body:
                if isinstance(func, ast.FunctionDef) and func.name == "__setattr__":
                    seen += 1
                    if "api_value" not in _names_in(func):
                        offenders.append(f"{path.name}:{func.lineno} {cls.name}")
    assert seen >= 3, "the scene, group and collider proxies each define __setattr__"
    assert not offenders, (
        "a proxy stores a script's value without mcp.decorators.api_value:\n  "
        + "\n  ".join(offenders))
