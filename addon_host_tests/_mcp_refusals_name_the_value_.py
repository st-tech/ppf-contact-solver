# File: addon_host_tests/_mcp_refusals_name_the_value_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tool that refuses a number it was given says which number it got. The
# refusal of a bound ("frame must be >= 1") with no value leaves the caller to
# find which of several arguments, or which entry of a list, was the one.
# Read from the sources: an ``if`` that compares an argument of the tool with
# a number and raises a message that is one plain string names no value.
#
#   python -m pytest addon_host_tests/_mcp_refusals_name_the_value_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MCP = ROOT / "blender_addon" / "mcp"


def _files() -> list[Path]:
    return sorted((MCP / "handlers").glob("*.py")) + [MCP / "blender_handlers.py"]


def _names(node) -> set[str]:
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _is_number(node) -> bool:
    return (isinstance(node, ast.Constant) and not isinstance(node.value, bool)
            and isinstance(node.value, (int, float)))


def _bare_numeric_refusals(sources=None) -> list[str]:
    """``file:line tool: message`` of each bound refused without its value.

    *sources* is ``{name: text}``; the handler files by default.
    """
    if sources is None:
        sources = {p.name: p.read_text(encoding="utf-8") for p in _files()}
    found = []
    for name, text in sources.items():
        functions = [n for n in ast.walk(ast.parse(text))
                     if isinstance(n, ast.FunctionDef)]
        for fn in functions:
            params = {a.arg for a in fn.args.args}
            for node in ast.walk(fn):
                if not isinstance(node, ast.If) or len(node.body) != 1:
                    continue
                # An argument itself set against a number; a count of
                # something (sum, len) is not the number the caller gave.
                numeric = any(
                    isinstance(c, ast.Compare)
                    and any(_is_number(x) for x in [c.left, *c.comparators])
                    and any(isinstance(x, ast.Name) and x.id in params
                            for x in [c.left, *c.comparators])
                    for c in ast.walk(node.test)
                )
                raised = node.body[0]
                call = raised.exc if isinstance(raised, ast.Raise) else None
                if (numeric and isinstance(call, ast.Call) and call.args
                        and isinstance(call.args[0], ast.Constant)
                        and isinstance(call.args[0].value, str)):
                    found.append(f"{name}:{node.lineno} {fn.name}: "
                                 f"{call.args[0].value!r}")
    return found


def test_a_refused_number_is_named_in_the_refusal():
    assert _bare_numeric_refusals() == []


def test_the_reader_sees_a_bare_numeric_refusal_and_passes_a_named_one():
    # The reader has to be able to fail: a refusal written the old way is
    # found, and the same refusal naming the value is not.
    bare = (
        "def tool(frame: int):\n"
        "    if frame < 1:\n"
        "        raise ValidationError('frame must be >= 1')\n"
    )
    named = bare.replace("'frame must be >= 1'", "f'frame must be >= 1, got {frame}'")
    assert len(_bare_numeric_refusals({"x.py": bare})) == 1
    assert _bare_numeric_refusals({"x.py": named}) == []
