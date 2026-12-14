# File: addon_host_tests/_console_lines_and_series_are_bounded_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Two bounds on what one MCP call or one console message can cost Blender's
# main thread, held by reading the source (bpy is not importable here):
#
#   1. Blender's Text.write is quadratic in the length of the line written
#      (a 5 MB line took 264 s), so the console cuts every line it queues:
#      Console.write passes each line through limit_line on both of its
#      paths, and nothing but models/console.py writes into the console's
#      text block or its message queue.
#   2. Every statistics series read pages: get_object_statistics_series takes
#      offset and limit, refuses a limit past MAX_SAMPLE_ROWS and the schema
#      states that maximum.
#
#   python -m pytest addon_host_tests/_console_lines_and_series_are_bounded_.py

from __future__ import annotations

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ADDON = ROOT / "blender_addon"


def _def_node(tree, owner, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == owner:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == name:
                    return item
        if owner is None and isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{owner}.{name} is gone")


def test_console_write_cuts_every_line_on_both_paths():
    source = (ADDON / "models" / "console.py").read_text(encoding="utf-8")
    write = _def_node(ast.parse(source), "Console", "write")
    appends = [
        node for node in ast.walk(write)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
        and node.func.attr == "append"
    ]
    assert len(appends) == 2, "Console.write has two ways to queue a line"
    for call in appends:
        used = [n.func.id for n in ast.walk(call)
                if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)]
        assert "limit_line" in used, ast.unparse(call)


def test_nothing_else_feeds_the_console_text_or_queue():
    offenders = []
    for path in ADDON.rglob("*.py"):
        relative = path.relative_to(ADDON).as_posix()
        if relative == "models/console.py" or relative.startswith("debug/"):
            continue
        text = path.read_text(encoding="utf-8")
        for needle in ("console.messages", "console.get_or_create()",
                       "console.console_name"):
            if needle in text and relative != "mcp/handlers/console.py":
                offenders.append((relative, needle))
    assert not offenders, offenders


def test_statistics_series_pages_and_states_its_cap():
    handler = (ADDON / "mcp/handlers/statistics.py").read_text(encoding="utf-8")
    series = _def_node(ast.parse(handler), None, "get_object_statistics_series")
    arguments = [a.arg for a in series.args.args]
    assert "offset" in arguments and "limit" in arguments
    assert "MAX_SAMPLE_ROWS" in ast.unparse(series)
    bindings = (ADDON / "mcp/rna_bindings.py").read_text(encoding="utf-8")
    assert '"limit": {"minimum": 0, "maximum": MAX_SAMPLE_ROWS}' in bindings
