# File: addon_host_tests/_stack_dump_at_deadline_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The rig's Blender prints its thread stacks when a wait runs out and at no
# other time: a dump reads the stacks of running threads and can crash a
# healthy Blender.
#
#   python -m pytest addon_host_tests/_stack_dump_at_deadline_.py

from __future__ import annotations

import ast
import sys
import time
from pathlib import Path

DEBUG = Path(__file__).resolve().parents[1] / "blender_addon" / "debug"
sys.path.insert(0, str(DEBUG))

import blender_harness as bh  # noqa: E402


class _Faulthandler:
    """faulthandler as Windows has it (no ``register``), recording the arms."""

    def __init__(self):
        self.armed = []

    def dump_traceback_later(self, timeout, **kwargs):
        self.armed.append((timeout, kwargs))


def _spec(tmp_path):
    return bh.BlenderSpec(blender_bin="blender", workspace=str(tmp_path),
                          probe_dir=str(tmp_path), blend_file="", driver_source="",
                          result_path=str(tmp_path / "result.json"))


def _arm(spec, handler):
    """Run the bootstrap's own ``_arm_deadline_dump`` against *handler*."""
    tree = ast.parse(bh._bootstrap_source(spec))
    keep = [n for n in tree.body
            if (isinstance(n, ast.FunctionDef) and n.name == "_arm_deadline_dump")
            or (isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == "DEADLINE_PATH")]
    assert len(keep) == 2
    scope = {"faulthandler": handler, "sys": sys}
    exec(compile(ast.Module(keep, []), "<bootstrap>", "exec"), scope)
    scope["_arm_deadline_dump"]()


def test_nothing_dumps_on_a_timer_of_its_own(tmp_path):
    source = bh._bootstrap_source(_spec(tmp_path))
    tree = ast.parse(source)
    calls = [n for n in ast.walk(tree)
             if isinstance(n, ast.Call) and getattr(n.func, "attr", "") == "dump_traceback_later"]
    assert len(calls) == 1, "one dump, armed from the deadline"
    assert not calls[0].keywords, "it does not repeat"
    functions = [n for n in tree.body
                 if isinstance(n, ast.FunctionDef) and n.name == "_arm_deadline_dump"]
    assert calls[0] in list(ast.walk(functions[0]))


class _Exited:
    returncode = 1

    def poll(self):
        return self.returncode


def test_the_dump_is_armed_just_before_the_harness_gives_up(tmp_path):
    spec = _spec(tmp_path)
    bh.wait_for_result(spec, _Exited(), timeout=500.0)
    handler = _Faulthandler()
    _arm(spec, handler)
    [(after, kwargs)] = handler.armed
    assert 500.0 - bh.DUMP_LEAD_S - 30 < after <= 500.0 - bh.DUMP_LEAD_S
    assert not kwargs
    assert time.time() + after < time.time() + 500.0


def test_no_deadline_arms_nothing_and_says_so(tmp_path, capsys):
    handler = _Faulthandler()
    _arm(_spec(tmp_path), handler)
    assert handler.armed == []
    assert "no result deadline" in capsys.readouterr().err


def test_a_signallable_blender_arms_nothing(tmp_path):
    spec = _spec(tmp_path)
    bh.wait_for_result(spec, _Exited(), timeout=500.0)
    handler = _Faulthandler()
    handler.register = lambda *a, **k: None
    _arm(spec, handler)
    assert handler.armed == []
