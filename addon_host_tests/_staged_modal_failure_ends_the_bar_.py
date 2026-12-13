# File: addon_host_tests/_staged_modal_failure_ends_the_bar_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A staged operator whose modal cannot attach (no window to run it in) leaves
# no cancel() call behind it, so the encode bar it began must be ended by the
# start itself; and the wait for the answer is timed from the last stage, not
# from the encode before it.

import sys
import types

import pytest

from conftest import load_addon_module


@pytest.fixture
def async_op():
    import conftest
    conftest._install_stub_bpy()
    bpy = sys.modules["bpy"]
    if "bpy.types" not in sys.modules:
        mod = types.ModuleType("bpy.types")
        mod.Operator = object
        bpy.types = mod
        sys.modules["bpy.types"] = mod
    return load_addon_module("core.async_op")


def test_a_modal_that_cannot_attach_ends_the_encode_bar(async_op, monkeypatch):
    cls = [v for v in vars(async_op).values()
           if isinstance(v, type) and hasattr(v, "start_stages")][0]
    op = cls.__new__(cls)
    scene = types.SimpleNamespace(session_uid=1)
    ctx = types.SimpleNamespace(scene=scene)

    def boom(context):
        raise IndexError("no window")

    op.setup_modal = boom
    op._timer = None
    ended = []
    # Restored afterwards: other tests drive the same modules.
    monkeypatch.setattr(async_op.encode_progress, "begin",
                        lambda n, label: ended.append("begin"))
    op._end_stages = lambda: ended.append("end")
    monkeypatch.setattr(async_op, "redraw_all_areas", lambda c: None)
    monkeypatch.setattr(async_op, "_history_moves", lambda: 0)
    with pytest.raises(IndexError):
        op.start_stages(ctx, [("a", lambda c: None)])
    assert ended == ["begin", "end"]
