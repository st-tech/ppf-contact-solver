# File: addon_host_tests/_console_timer_survives_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The console timer (`ui/console.py`), which also runs every MCP tool call:
# each of its two steps runs under its own report, so one that raised neither
# ends the timer (Blender never calls a timer that raised again) nor takes the
# other step down with it, and the next tick runs both again.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture()
def ct(monkeypatch):
    module = load_addon_module("ui.console")
    failures = load_addon_module("core.timer_failures")
    tasks = load_addon_module("mcp.task_system")
    failures.forget_timer_failures()
    shown = []
    monkeypatch.setattr(failures, "_show", lambda site, message, exc: shown.append(site))
    ran = []
    monkeypatch.setattr(module, "get_timer_wait_time", lambda: 0.25)
    monkeypatch.setattr(module.console, "process_messages", lambda: ran.append("flush"))
    # The timer's pump is the one whose calls may answer later.
    monkeypatch.setattr(tasks, "process_mcp_tasks",
                        lambda deferrable: ran.append("pump" if deferrable
                                                      else "inline pump"))
    module.ran, module.shown, module.failures, module.tasks = ran, shown, failures, tasks
    yield module
    failures.forget_timer_failures()


def test_a_clean_tick_runs_both_steps_in_order_and_asks_for_the_next(ct):
    assert ct.timer_callback() == 0.25
    assert ct.ran == ["flush", "pump"] and ct.shown == []
    assert ct.failures.timer_failures() == {}


def test_a_flush_that_raised_is_reported_and_the_pump_still_runs(ct, monkeypatch):
    def boom():
        raise RuntimeError("flush broke")
    monkeypatch.setattr(ct.console, "process_messages", boom)
    assert ct.timer_callback() == 0.25
    assert ct.ran == ["pump"]
    assert ct.shown == ["console flush"]
    assert ct.failures.timer_failures()["console flush"]["count"] == 1


def test_a_pump_that_raised_is_reported_after_the_flush_ran(ct, monkeypatch):
    def boom(deferrable):
        raise ValueError("pump broke")
    monkeypatch.setattr(ct.tasks, "process_mcp_tasks", boom)
    assert ct.timer_callback() == 0.25
    assert ct.ran == ["flush"]
    assert ct.shown == ["MCP task pump"]
    assert ct.failures.timer_failures()["MCP task pump"]["last"] == "ValueError: pump broke"


def test_both_steps_failing_is_both_reported_and_the_timer_goes_on(ct, monkeypatch):
    def boom(**_):
        raise OSError("both")
    monkeypatch.setattr(ct.console, "process_messages", boom)
    monkeypatch.setattr(ct.tasks, "process_mcp_tasks", boom)
    assert ct.timer_callback() == 0.25
    assert ct.shown == ["console flush", "MCP task pump"]


def test_the_next_tick_runs_a_step_that_failed_the_tick_before(ct, monkeypatch):
    calls = []

    def flaky(deferrable):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("once")
    monkeypatch.setattr(ct.tasks, "process_mcp_tasks", flaky)
    ct.timer_callback()
    ct.timer_callback()
    assert calls == [1, 1]
    assert ct.shown == ["MCP task pump"]


@pytest.mark.parametrize("step, site", [("flush", "console flush"), ("pump", "MCP task pump")])
def test_a_step_that_ran_well_makes_the_same_failure_loud_again(ct, monkeypatch, step, site):
    state = {"fail": True}

    def sometimes(**_):
        if state["fail"]:
            raise RuntimeError("same")
    if step == "flush":
        monkeypatch.setattr(ct.console, "process_messages", sometimes)
    else:
        monkeypatch.setattr(ct.tasks, "process_mcp_tasks", sometimes)
    clock = [10.0]
    monkeypatch.setattr(ct.failures.time, "monotonic", lambda: clock[0])
    ct.timer_callback()
    ct.timer_callback()                  # the same failure again: counted only
    assert ct.shown == [site]
    state["fail"] = False
    ct.timer_callback()                  # ran well
    state["fail"] = True
    clock[0] += 6.0
    ct.timer_callback()
    assert ct.shown == [site, site]
    other = "MCP task pump" if step == "flush" else "console flush"
    assert other not in ct.failures.timer_failures()


@pytest.mark.parametrize("step", ["flush", "pump"])
def test_a_system_exit_is_not_swallowed(ct, monkeypatch, step):
    def leave(**_):
        raise SystemExit(3)
    if step == "flush":
        monkeypatch.setattr(ct.console, "process_messages", leave)
    else:
        monkeypatch.setattr(ct.tasks, "process_mcp_tasks", leave)
    with pytest.raises(SystemExit):
        ct.timer_callback()


def test_the_copy_settle_tick_reports_a_pass_that_raised_and_runs_it_again(monkeypatch):
    registry = load_addon_module("core.uuid_registry")
    failures = load_addon_module("core.timer_failures")
    failures.forget_timer_failures()
    shown, passes = [], []
    monkeypatch.setattr(failures, "_show", lambda site, message, exc: shown.append(site))
    clock = [10.0]
    monkeypatch.setattr(failures.time, "monotonic", lambda: clock[0])
    state = {"fail": True}
    monkeypatch.setattr(registry, "_data_key", lambda: "changed")

    def settle():
        passes.append(1)
        if state["fail"]:
            raise RuntimeError("settle broke")
    monkeypatch.setattr(registry, "settle_shared_uuids", settle)
    try:
        assert registry._settle_tick() == registry._SETTLE_INTERVAL_S
        assert registry._settle_tick() == registry._SETTLE_INTERVAL_S
        assert passes == [1, 1] and shown == ["copy settle pass"]
        # a pass that went well makes the same failure loud again
        state["fail"] = False
        registry._settle_tick()
        state["fail"] = True
        clock[0] += 6.0
        registry._settle_tick()
        assert shown == ["copy settle pass", "copy settle pass"]
    finally:
        failures.forget_timer_failures()


def test_the_copy_settle_tick_does_nothing_while_the_data_is_unchanged(monkeypatch):
    registry = load_addon_module("core.uuid_registry")
    passes = []
    monkeypatch.setattr(registry, "_data_key", lambda: registry._settled_key[0])
    monkeypatch.setattr(registry, "settle_shared_uuids", lambda: passes.append(1))
    assert registry._settle_tick() == registry._SETTLE_INTERVAL_S
    assert passes == []
