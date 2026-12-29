# File: addon_host_tests/_staged_press_without_stages_ends_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A staged operator a tool pressed that returns without starting its stages
# has ended: the call must be answered then, or every later call waits behind
# it.

import contextlib
import sys
import types

import pytest

from conftest import load_addon_module


@pytest.fixture
def deferred():
    import conftest
    conftest._install_stub_bpy()
    bpy = sys.modules["bpy"]
    if "bpy.types" not in sys.modules:
        mod = types.ModuleType("bpy.types")
        mod.Operator = object
        bpy.types = mod
        sys.modules["bpy.types"] = mod
    return load_addon_module("mcp.deferred")


def _press(deferred, status):
    answers = []
    call = deferred.press_staged(
        lambda: status,
        lambda: {"status": "success"},
        lambda level, text, own: {"status": "error", "message": str(text)},
        contextlib.nullcontext)
    call.then(answers.append)
    return answers


def test_a_cancel_without_stages_is_answered_as_an_error(deferred):
    (answer,) = _press(deferred, {"CANCELLED"})
    assert answer["status"] == "error"


def test_a_finish_without_stages_is_answered(deferred):
    assert _press(deferred, {"FINISHED"}) == [{"status": "success"}]
