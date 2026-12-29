# File: addon_host_tests/_mcp_optional_text_is_tested_for_none_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An optional text argument of a tool is "given" or "left out" (null reads as
# left out), never "given empty means left out": `if path:` made an empty
# `path` the bound file (save_profile wrote it), an empty `group_uuid` on a
# SCENE profile no group at all, and an empty `element_name` every element.
# A handler tests such an argument with `is None` / `is not None`, so an
# empty text reaches its own refusal (a name that matches nothing, a path
# that is empty) and is never read as an omission.
#
# This reads every tool handler function (@mcp_handler and the
# group, debug, simulation, connection and remote variants) in mcp/ and refuses a bare truth
# test (`if x`, `not x`, `x or y`) of a parameter annotated `str | None`.
# The arguments for which an empty text IS the documented "none" (no container,
# no jump host, no lining) are named below with the reason.

from __future__ import annotations

import ast
from pathlib import Path

MCP = Path(__file__).resolve().parent.parent / "blender_addon" / "mcp"

# (function, parameter): empty text is the argument's documented none.
EMPTY_IS_NONE = {
    ("connect_ssh", "container"): "no container means plain SSH",
    ("connect_ssh", "proxy_jump"): "no jump host: the ~/.ssh/config entry applies",
    ("add_finished_view", "lining"): "no lining: the same cloth on both sides",
    ("add_finished_view", "edge"): "no material of its own: the cut edge shows the cloth",
    ("add_finished_view", "facing"): "no facing: the lining covers all of the inside",
}


def _is_optional_text(annotation) -> bool:
    if annotation is None:
        return False
    return ast.unparse(annotation) in ("str | None", "None | str", "Optional[str]")


def _is_handler(fn) -> bool:
    return any("_handler" in ast.unparse(d) for d in fn.decorator_list)


def _truth_tests(fn, names):
    for node in ast.walk(fn):
        tests = []
        if isinstance(node, (ast.If, ast.IfExp, ast.While)):
            tests.append(node.test)
        if isinstance(node, ast.BoolOp):
            tests.extend(node.values)
        for test in tests:
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                test = test.operand
            if isinstance(test, ast.Name) and test.id in names:
                yield node.lineno, test.id


def test_no_handler_reads_empty_text_as_left_out():
    found = []
    handlers = 0
    for path in sorted(MCP.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef) or not _is_handler(fn):
                continue
            handlers += 1
            names = {
                a.arg for a in fn.args.args + fn.args.kwonlyargs
                if _is_optional_text(a.annotation)
            }
            for line, name in _truth_tests(fn, names):
                if (fn.name, name) not in EMPTY_IS_NONE:
                    found.append(f"{path.name}:{line}: {fn.name}({name})")
    assert handlers > 200, "the scan found too few handlers to mean anything"
    assert not found, (
        "an optional text argument is tested for truth, so an empty text is "
        "read as left out; test it with `is None`: " + "; ".join(found))


def test_the_profile_helpers_do_not_read_empty_text_as_left_out():
    # The profile handlers pass their optional text on to helpers, which are
    # where an empty group_uuid, vertex_group_identifier or path was dropped.
    path = MCP / "handlers" / "presets.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = []
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.FunctionDef) or fn.name not in (
                "_resolve_owner", "_resolve_pin_argument", "_resolve_path"):
            continue
        names = {
            a.arg for a in fn.args.args if _is_optional_text(a.annotation)
        }
        assert names, fn.name
        found += [f"{fn.name}({name}) line {line}"
                  for line, name in _truth_tests(fn, names)]
    assert not found, "; ".join(found)
