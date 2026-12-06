# File: addon_host_tests/_no_fallback_lint_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The no-fallback lint (.github/workflows/scripts/private/check-no-fallback.py)
# finds the shapes a fallback takes, accepts none that its allowlist does not
# list, and passes on the tree as committed.

from __future__ import annotations

import ast
import importlib.util
import re
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / ".github/workflows/scripts/private/check-no-fallback.py"


@pytest.fixture(scope="module")
def lint():
    if not SCRIPT.exists():
        pytest.skip("the lint ships only in the private tree")
    spec = importlib.util.spec_from_file_location("check_no_fallback", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def found(lint, source, rel="blender_addon/core/client.py"):
    sc = lint.Scanner(rel, source.splitlines())
    sc.visit(ast.parse(source))
    return [p for p, _, _ in sc.found]


def test_a_silent_handler_is_found(lint):
    assert found(lint, "def f():\n    try:\n        g()\n    except OSError:\n        pass\n") == ["PY-SWALLOW"]
    assert found(lint, "def f():\n    try:\n        g()\n    except Exception:\n        return {}\n") == ["PY-SWALLOW"]


def test_a_log_and_continue_handler_is_found(lint):
    assert found(lint, "def f():\n    try:\n        g()\n    except Exception as e:\n        print(e)\n") == ["PY-LOGONLY"]


def test_a_handler_that_refuses_or_reports_is_not_a_finding(lint):
    assert found(lint, "def f():\n    try:\n        g()\n    except OSError as e:\n        raise RuntimeError('x') from e\n") == []
    assert found(lint, "def f(op):\n    try:\n        g()\n    except OSError as e:\n        op.report({'ERROR'}, str(e))\n") == []
    assert found(lint, "def f():\n    try:\n        g()\n    except OSError as e:\n        return str(e)\n") == []


def test_a_default_on_a_wire_field_is_found_only_in_reader_files(lint):
    src = "def f(r):\n    return r.get('frame', 0), getattr(r, 'x', None), (r.y or {})\n"
    assert found(lint, src) == ["PY-GET"] * 3
    assert found(lint, src, rel="blender_addon/ui/panels.py") == []


def test_a_wait_that_reads_a_clock_is_found(lint):
    src = "import time\ndef f():\n    while not done():\n        time.sleep(0.1)\n        if time.monotonic() > d:\n            break\n"
    assert found(lint, src) == ["PY-WAIT"]


def test_rust_shapes_are_found(lint):
    def hits(line):
        return {n for n, rx in lint.RS_PATTERNS if rx.search(line)}

    assert hits("    let _ = remove_file(p);") == {"RS-LET-DISCARD"}
    assert hits("    let n = s.parse::<i32>().ok();") == {"RS-OK"}
    assert hits("    let v = read(p).unwrap_or_default();") == {"RS-UNWRAP-OR"}
    assert hits("    if let Ok(f) = open(p) {") == {"RS-IFLET-OK"}
    assert hits('    log::warn!("x");') == {"RS-WARN"}
    assert hits("    tokio::time::timeout(d, t).await") == {"RS-WAIT"}
    assert lint.RS_USE_ONLY.match("    let _ = &fault;")


def test_the_committed_tree_has_every_finding_listed(lint, capsys):
    assert lint.main() == 0, capsys.readouterr().out
