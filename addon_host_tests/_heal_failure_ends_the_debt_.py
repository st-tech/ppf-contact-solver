# File: _heal_failure_ends_the_debt_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A heal that raises is logged and the debt it was owed for is cleared: left
# set, work_pending() stayed true for good, so the frame pump stayed resident,
# retried and logged on every tick, and Blender's auto-save stayed deferred.

import sys
import types
from types import SimpleNamespace

import pytest

from conftest import _install_stub_bpy, load_addon_module


def test_a_failing_heal_does_not_pin_the_pump(monkeypatch):
    # The pump is an Operator: the stub bpy has no `types`, so give it one.
    _install_stub_bpy()
    bpy = sys.modules["bpy"]
    bpy_types = types.ModuleType("bpy.types")
    bpy_types.Operator = type("Operator", (), {})
    monkeypatch.setitem(sys.modules, "bpy.types", bpy_types)
    monkeypatch.setattr(bpy, "types", bpy_types, raising=False)
    sys.modules.pop("blender_addon.core.frame_pump", None)
    fp = load_addon_module("core.frame_pump")
    calls = []

    def failing_heal():
        calls.append(1)
        raise RuntimeError("cache modifier gone")

    # The pump imports its work from .client when it ticks.
    client = types.ModuleType("blender_addon.core.client")
    client.PUMP_BUDGET_S = 0.0
    client.take_live_refusal = lambda: ""
    client.heal_mesh_caches_if_stale = failing_heal
    client.apply_animation = lambda budget_s=0: None
    monkeypatch.setitem(sys.modules, "blender_addon.core.client", client)
    monkeypatch.setattr(fp, "_log_pump_error", lambda msg: None)
    monkeypatch.setattr(fp, "_heal_tick_counter", 1)
    monkeypatch.setattr(fp, "_heal_requested", False)
    fp.request_heal()
    assert fp._heal_requested

    bpy_types.PPF_OT_frame_pump = fp.PPF_OT_FramePump  # the modal bails on a stale class
    pump = fp.PPF_OT_FramePump.__new__(fp.PPF_OT_FramePump)
    monkeypatch.setattr(fp.PPF_OT_FramePump, "_idle_expired", lambda self: False, raising=False)
    event = SimpleNamespace(type="TIMER")
    context = SimpleNamespace()
    fp.PPF_OT_FramePump.modal(pump, context, event)
    assert calls == [1], "the heal never ran"
    assert not fp._heal_requested, "a heal that failed is owed again on every tick"


def test_a_failing_heal_does_not_stop_the_frames_being_applied(monkeypatch):
    # The counter is 0 on the first tick of a pump, which heals: a heal that
    # raised there left it at 0 and skipped apply_animation, on every tick.
    _install_stub_bpy()
    bpy = sys.modules["bpy"]
    bpy_types = types.ModuleType("bpy.types")
    bpy_types.Operator = type("Operator", (), {})
    monkeypatch.setitem(sys.modules, "bpy.types", bpy_types)
    monkeypatch.setattr(bpy, "types", bpy_types, raising=False)
    sys.modules.pop("blender_addon.core.frame_pump", None)
    fp = load_addon_module("core.frame_pump")
    applied = []

    def failing_heal():
        raise RuntimeError("cache modifier gone")

    client = types.ModuleType("blender_addon.core.client")
    client.PUMP_BUDGET_S = 0.0
    client.take_live_refusal = lambda: ""
    client.heal_mesh_caches_if_stale = failing_heal
    client.apply_animation = lambda budget_s=0: applied.append(1)
    monkeypatch.setitem(sys.modules, "blender_addon.core.client", client)
    monkeypatch.setattr(fp, "_log_pump_error", lambda msg: None)
    monkeypatch.setattr(fp, "_heal_tick_counter", 0)
    monkeypatch.setattr(fp, "_heal_requested", False)
    bpy_types.PPF_OT_frame_pump = fp.PPF_OT_FramePump
    pump = fp.PPF_OT_FramePump.__new__(fp.PPF_OT_FramePump)
    monkeypatch.setattr(fp.PPF_OT_FramePump, "_idle_expired", lambda self: False, raising=False)
    event = SimpleNamespace(type="TIMER")
    for _ in range(3):
        fp.PPF_OT_FramePump.modal(pump, SimpleNamespace(), event)
    assert applied == [1, 1, 1], "a failing heal kept the frames from being applied"
    assert fp._heal_tick_counter == 3
