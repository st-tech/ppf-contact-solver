# File: addon_host_tests/_repeating_timers_report_failures_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A repeating Blender timer reports what it raises and carries on.
#
# Blender drops a timer function that raises and never calls it again. The
# console timer, which runs every MCP tool call, flushed the console outside
# its try: one exception there ended every tool call for the session, with a
# single traceback on stderr. A timer that returns a delay (so it repeats)
# must run its steps under core.timer_failures.report_timer_failure, which
# prints the traceback, writes it to the console and keeps the timer alive,
# unless it is listed here with the reason its own handling is enough. A
# one-shot timer (it returns None) ends anyway and is not held to this.
#
#   python -m pytest addon_host_tests/_repeating_timers_report_failures_.py

from __future__ import annotations

import ast

from conftest import ADDON_ROOT

# Timers that repeat and do their own reporting.
OWN_HANDLING = {
    ("core/facade.py", "_persistent_tick"):
        "its whole body is one try whose handler logs the error each tick",
    ("ui/debug_ops.py", "_render_anim_tick"):
        "a step that raised ends the run, reports it and cleans up; the "
        "timer is meant to end there",
    ("core/reload_server.py", "_wrapper"):
        "a one-shot: it runs a reload phase once and returns its result",
}


def _returns_a_delay(fn: ast.FunctionDef) -> bool:
    for node in ast.walk(fn):
        if isinstance(node, ast.Return) and node.value is not None:
            if not (isinstance(node.value, ast.Constant) and node.value.value is None):
                return True
    return False


def _calls_report(fn: ast.FunctionDef) -> bool:
    return any(isinstance(n, ast.Call)
               and isinstance(n.func, ast.Name)
               and n.func.id == "report_timer_failure"
               or isinstance(n, ast.Call)
               and isinstance(n.func, ast.Attribute)
               and n.func.attr == "report_timer_failure"
               for n in ast.walk(fn))


def _repeating_timers(tree):
    defs = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    for node in ast.walk(tree):
        if (isinstance(node, ast.Call)
                and ast.unparse(node.func).endswith("timers.register")
                and node.args and isinstance(node.args[0], ast.Name)):
            fn = defs.get(node.args[0].id)
            if fn is not None and _returns_a_delay(fn):
                yield fn


def test_repeating_timers_report_what_they_raise():
    found = []
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        rel = path.relative_to(ADDON_ROOT).as_posix()
        if "__pycache__" in path.parts or rel.startswith(("debug/", "tests/")):
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for fn in _repeating_timers(tree):
            if (rel, fn.name) not in OWN_HANDLING and not _calls_report(fn):
                found.append(f"{rel}:{fn.lineno} {fn.name}")
    assert not found, (
        "repeating timers that do not call report_timer_failure (a raise "
        "ends them for good):\n  " + "\n  ".join(found))


def test_the_listed_timers_still_exist():
    seen = set()
    for path in sorted(ADDON_ROOT.rglob("*.py")):
        rel = path.relative_to(ADDON_ROOT).as_posix()
        if "__pycache__" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        seen |= {(rel, n.name) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert set(OWN_HANDLING) <= seen, set(OWN_HANDLING) - seen


def test_the_check_sees_an_unguarded_timer():
    tree = ast.parse(
        "import bpy\n"
        "def tick():\n    work()\n    return 0.5\n"
        "def good():\n    try:\n        work()\n    except Exception as e:\n"
        "        report_timer_failure('x', e)\n    return 0.5\n"
        "def once():\n    work()\n    return None\n"
        "bpy.app.timers.register(tick)\nbpy.app.timers.register(good)\n"
        "bpy.app.timers.register(once)\n")
    assert [fn.name for fn in _repeating_timers(tree)
            if not _calls_report(fn)] == ["tick"]
