# File: addon_host_tests/_async_operator_modal_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The modal driver of `core/async_op.py` on a stand-in operator: what each
# timer tick answers (cancel, stage, timeout, complete, wait), how a staged
# encode ends when a stage refuses or the scene moved under it, and what a
# modal that raised leaves behind (its stages ended, its timer removed, the
# failure on the timer-failure record, `on_failure` called once, the job
# ended with CANCELLED).

from __future__ import annotations

import sys
import types

import pytest

from conftest import _install_stub_bpy, load_addon_module


@pytest.fixture()
def ao(monkeypatch):
    _install_stub_bpy()
    bpy_types = types.ModuleType("bpy.types")

    class Operator:
        bl_label = ""
    bpy_types.Operator = Operator
    handlers = sys.modules["bpy"].app.handlers
    for name in ("depsgraph_update_post", "save_pre"):
        monkeypatch.setattr(handlers, name, [], raising=False)
    monkeypatch.setitem(sys.modules, "bpy.types", bpy_types)
    monkeypatch.setattr(sys.modules["bpy"], "types", bpy_types, raising=False)
    module = load_addon_module("core.async_op")
    failures = load_addon_module("core.timer_failures")
    failures.forget_timer_failures()
    redraws = []
    monkeypatch.setattr(module, "redraw_all_areas", lambda context: redraws.append(1))
    monkeypatch.setattr(module, "_history_moves", lambda: module.history[0])
    monkeypatch.setattr(module, "_group_membership", lambda scene: module.groups[0])
    module.history = [0]
    module.groups = [("g",)]
    module.redraws = redraws
    shown = []
    monkeypatch.setattr(failures, "_show", lambda site, message, exc: shown.append((site, message)))
    module.shown = shown
    errors = []
    client = types.ModuleType("blender_addon.core.client")
    client.communicator = types.SimpleNamespace(set_error=errors.append)
    monkeypatch.setitem(sys.modules, "blender_addon.core.client", client)
    module.errors = errors
    yield module
    module.encode_progress.end()
    failures.forget_timer_failures()


def _context(uid=1):
    removed = []
    wm = types.SimpleNamespace(event_timer_remove=removed.append)
    return types.SimpleNamespace(
        scene=types.SimpleNamespace(session_uid=uid), window_manager=wm, removed=removed)


def _operator_over(ao, **flags):
    reports = []

    class Op(ao.AsyncOperator):
        bl_idname = ""
        bl_label = "Do It"
        done = False
        cancelled = False
        completes = []
        timeouts = []

        def is_complete(self):
            return self.done

        def is_cancelled(self):
            return self.cancelled

        def on_complete(self, context):
            self.completes.append(1)

        def on_timeout(self, context):
            self.timeouts.append(1)

        def report(self, kind, message):
            reports.append((tuple(kind), message))

    op = Op()
    op.completes, op.timeouts = [], []
    op.reports = reports
    for key, value in flags.items():
        setattr(op, key, value)
    op._start_time = ao.time.time()
    op._timer = object()
    return op


def _staged(ao, stages, **flags):
    op = _operator_over(ao, **flags)
    ao.encode_progress.begin(len(stages), stages[0][0])
    op._stages = list(stages)
    op._stage_index = 0
    op._stage_scene = 1
    op._stage_history = 0
    op._stage_groups = None
    return op


_TICK = types.SimpleNamespace(type="TIMER")


def test_an_event_that_is_not_a_timer_tick_passes_through(ao):
    for state in ({}, {"done": True}, {"cancelled": True}):
        op = _operator_over(ao, **state)
        assert op.modal(_context(), types.SimpleNamespace(type="MOUSEMOVE")) == {"PASS_THROUGH"}
        assert op._timer is not None and op.completes == []


def test_a_tick_redraws_only_for_an_operator_that_asks(ao):
    op = _operator_over(ao)
    op.modal(_context(), _TICK)
    assert ao.redraws == []
    op = _operator_over(ao, auto_redraw=True)
    op.modal(_context(), _TICK)
    assert ao.redraws == [1]


def test_a_cancel_on_a_tick_ends_the_stages_it_was_running(ao):
    op = _staged(ao, [("a", lambda c: None)], cancelled=True)
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert op._stages is None and not ao.encode_progress.is_active()


def test_a_tick_with_nothing_to_report_waits(ao):
    op = _operator_over(ao)
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert op.completes == [] and op.timeouts == [] and op._timer is not None


def test_a_complete_operation_finishes_and_removes_its_timer(ao):
    op = _operator_over(ao, done=True)
    context = _context()
    assert op.modal(context, _TICK) == {"FINISHED"}
    assert op.completes == [1] and op._timer is None and len(context.removed) == 1


def test_a_cancelled_operation_ends_without_completing(ao):
    op = _operator_over(ao, cancelled=True, done=True)
    context = _context()
    assert op.modal(context, _TICK) == {"CANCELLED"}
    assert op.completes == [] and op._timer is None and len(context.removed) == 1


def test_the_timeout_is_past_its_limit_and_not_at_it(ao, monkeypatch):
    clock = [1000.0]
    monkeypatch.setattr(ao.time, "time", lambda: clock[0])
    op = _operator_over(ao, timeout=60.0)
    op._start_time = 1000.0
    clock[0] = 1060.0
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    clock[0] = 1060.1
    context = _context()
    assert op.modal(context, _TICK) == {"CANCELLED"}
    assert op.timeouts == [1] and op.completes == [] and op._timer is None
    assert len(context.removed) == 1


def test_a_job_that_finished_past_its_timeout_is_a_finished_job(ao, monkeypatch):
    # The main thread can be held past the timeout by a long apply or encode;
    # a job that completed meanwhile is finished, not timed out.
    monkeypatch.setattr(ao.time, "time", lambda: 5000.0)
    op = _operator_over(ao, timeout=1.0, done=True)
    op._start_time = 0.0
    assert op.modal(_context(), _TICK) == {"FINISHED"}
    assert op.timeouts == [] and op.completes == [1]


def test_the_default_timeout_reports_an_error(ao, monkeypatch):
    monkeypatch.setattr(ao.time, "time", lambda: 5000.0)

    class Plain(ao.AsyncOperator):
        bl_idname = ""
        def is_complete(self):
            return False
        def report(self, kind, message):
            self.said = (tuple(kind), message)

    op = Plain()
    op._start_time, op._timer = 0.0, None
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert op.said[0] == ("ERROR",) and "timed out" in op.said[1]


def test_a_modal_that_raised_ends_the_job_and_says_so(ao):
    class Raises(ao.AsyncOperator):
        bl_idname = ""
        bl_label = "Fetch It"
        def is_complete(self):
            raise RuntimeError("the pump broke")
        def report(self, kind, message):
            self.said = (tuple(kind), message)

    op = Raises()
    op._start_time, op._timer = ao.time.time(), object()
    context = _context()
    assert op.modal(context, _TICK) == {"CANCELLED"}
    assert op._timer is None and len(context.removed) == 1
    assert ao.errors == ["Fetch It failed: the pump broke"]
    assert op.said == (("ERROR",), "Fetch It failed: the pump broke")
    # shown with its site, once, as an ending failure (not rate limited)
    assert ao.shown == [("Raises modal", "RuntimeError: the pump broke")]


def test_every_failure_of_an_ending_modal_is_shown(ao):
    class Raises(ao.AsyncOperator):
        bl_idname = ""
        def is_complete(self):
            raise RuntimeError("same")
        def report(self, kind, message):
            pass

    for _ in range(3):
        op = Raises()
        op._start_time, op._timer = ao.time.time(), None
        assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert len(ao.shown) == 3


def test_a_modal_that_raised_while_staging_ends_its_stages(ao):
    class Raises(ao.AsyncOperator):
        bl_idname = ""
        def is_complete(self):
            return False
        def _run_stage_tick(self, context):
            raise RuntimeError("no stage handler")
        def report(self, kind, message):
            pass

    op = Raises()
    op._start_time, op._timer = ao.time.time(), None
    ao.encode_progress.begin(2, "x")
    op._stages = [("a", lambda c: None)]
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert op._stages is None and not ao.encode_progress.is_active()
    assert ao.errors == ["Raises failed: no stage handler"]


def test_a_failure_hook_that_is_overridden_is_called_with_the_message(ao):
    seen = []

    class Hooked(ao.AsyncOperator):
        bl_idname = ""
        bl_label = ""
        def is_complete(self):
            raise ValueError("bad")
        def on_failure(self, context, message):
            seen.append(message)

    op = Hooked()
    op._start_time, op._timer = ao.time.time(), None
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    # no label: the class name stands in for it
    assert seen == ["Hooked failed: bad"]
    assert ao.errors == []


def test_the_base_failure_hook_records_the_error_and_reports_it(ao):
    op = _operator_over(ao)
    op.on_failure(_context(), "it broke")
    assert ao.errors == ["it broke"]
    assert op.reports == [(("ERROR",), "it broke")]


def test_a_stale_class_is_ended_without_touching_the_operator(ao, monkeypatch):
    op = _operator_over(ao, done=True)
    monkeypatch.setattr(type(op), "_is_stale_class", lambda self: True)
    context = _context()
    assert op.modal(context, _TICK) == {"CANCELLED"}
    assert op.completes == [] and op._timer is None and len(context.removed) == 1


def test_stages_run_one_per_tick_and_then_fall_through_to_the_wait(ao):
    order = []
    op = _staged(ao, [("one", lambda c: order.append(1)), ("two", lambda c: order.append(2))])
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert order == [1] and ao.encode_progress.snapshot() == (1, 2, "two")
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert order == [1, 2]
    assert op._stages is None and not ao.encode_progress.is_active()
    op.done = True
    assert op.modal(_context(), _TICK) == {"FINISHED"}


def test_another_timers_event_runs_no_stage_however_long_after_the_last(ao):
    order = []
    op = _staged(ao, [("one", lambda c: order.append(1)), ("two", lambda c: order.append(2))])
    op._timer = types.SimpleNamespace(time_duration=0.1, time_step=0.01)
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert order == [1]
    # Another timer's event, handled well after the slice ended (a loaded
    # machine): this operator's timer has not fired since.
    ao.time.sleep(0.05)
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert order == [1]
    op._timer.time_duration = 0.11
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert order == [1, 2]


def test_the_timeout_clock_starts_when_the_last_stage_ends(ao, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr(ao.time, "time", lambda: clock[0])
    op = _staged(ao, [("only", lambda c: None)], timeout=10.0)
    op._start_time = 0.0            # long ago: the encode before it may be slow
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    assert op._start_time == 100.0
    clock[0] = 105.0
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}


def test_a_stage_that_refuses_ends_the_job_with_its_message(ao):
    def refuse(context):
        raise ao.StageAbort("not now", "WARNING")
    op = _staged(ao, [("a", refuse), ("b", lambda c: None)])
    context = _context()
    assert op.modal(context, _TICK) == {"CANCELLED"}
    assert op.reports == [(("WARNING",), "not now")]
    assert op._stages is None and op._timer is None and not ao.encode_progress.is_active()
    assert ao.errors == []


def test_a_stage_that_raises_is_recorded_on_the_connection(ao):
    def boom(context):
        raise KeyError("k")
    op = _staged(ao, [("a", boom)])
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert ao.errors == ["'k'"]
    assert op.reports[0][0] == ("ERROR",) and "Encoding failed" in op.reports[0][1]
    assert op._stages is None and not ao.encode_progress.is_active()


def test_a_scene_switch_between_stages_ends_the_encode(ao):
    ran = []
    op = _staged(ao, [("a", lambda c: ran.append(1))])
    assert op.modal(_context(uid=2), _TICK) == {"CANCELLED"}
    assert ran == [] and "scene was switched" in op.reports[0][1]


def test_an_undo_between_stages_ends_the_encode(ao):
    ran = []
    op = _staged(ao, [("a", lambda c: ran.append(1))])
    ao.history[0] = 1
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert ran == [] and "undo or redo" in op.reports[0][1]


def test_a_group_change_between_stages_ends_the_encode(ao):
    ran = []
    op = _staged(ao, [("a", lambda c: ran.append(1)), ("b", lambda c: ran.append(2))])
    assert op.modal(_context(), _TICK) == {"PASS_THROUGH"}
    ao.groups[0] = ("g", "h")
    assert op.modal(_context(), _TICK) == {"CANCELLED"}
    assert ran == [1] and "groups changed" in op.reports[0][1]


def test_cancel_ends_the_stages_and_the_timer(ao):
    op = _staged(ao, [("a", lambda c: None)])
    context = _context()
    op.cancel(context)
    assert op._stages is None and op._timer is None and len(context.removed) == 1
    assert not ao.encode_progress.is_active()


def test_ending_an_unstaged_operator_leaves_another_operators_bar(ao):
    ao.encode_progress.begin(3, "other")
    op = _operator_over(ao)
    op._end_stages()
    assert ao.encode_progress.is_active()


def test_a_timer_that_is_already_gone_is_not_an_error(ao):
    op = _operator_over(ao)

    def gone(timer):
        raise ReferenceError("freed")
    context = _context()
    context.window_manager.event_timer_remove = gone
    op.cleanup_modal(context)
    assert op._timer is None
    op.cleanup_modal(context)       # none left: nothing to remove
