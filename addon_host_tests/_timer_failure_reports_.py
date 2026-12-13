# File: addon_host_tests/_timer_failure_reports_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The bookkeeping of `core/timer_failures.py`: a repeating timer step that
# raises is shown, counted when it fails the same way again, shown at most
# every few seconds when its message changes, and shown again once it ran well
# in between. A step that ends with its failure shows every one.

from __future__ import annotations

import types

import pytest

from conftest import load_addon_module


@pytest.fixture()
def tf(monkeypatch):
    module = load_addon_module("core.timer_failures")
    module.forget_timer_failures()
    shown = []
    clock = [100.0]
    monkeypatch.setattr(module, "_show",
                        lambda site, message, exc: shown.append((site, message, exc)))
    monkeypatch.setattr(module.time, "monotonic", lambda: clock[0])
    module.shown = shown
    module.clock = clock
    yield module
    module.forget_timer_failures()


def test_the_first_failure_is_shown_and_counted(tf):
    exc = ValueError("boom")
    tf.report_timer_failure("step", exc)
    assert tf.shown == [("step", "ValueError: boom", exc)]
    assert tf.timer_failures() == {"step": {"count": 1, "last": "ValueError: boom"}}


def test_the_same_failure_again_is_counted_not_shown(tf):
    for _ in range(5):
        tf.report_timer_failure("step", ValueError("boom"))
        tf.clock[0] += 60
    assert len(tf.shown) == 1
    assert tf.timer_failures()["step"]["count"] == 5


def test_a_message_that_changes_is_shown_at_most_every_five_seconds(tf):
    tf.report_timer_failure("step", ValueError("n=1"))
    tf.clock[0] += 4.9
    tf.report_timer_failure("step", ValueError("n=2"))
    assert [m for _, m, _ in tf.shown] == ["ValueError: n=1"]
    assert tf.timer_failures()["step"]["last"] == "ValueError: n=2"
    tf.clock[0] += 0.1
    tf.report_timer_failure("step", ValueError("n=3"))
    assert [m for _, m, _ in tf.shown] == ["ValueError: n=1", "ValueError: n=3"]
    assert tf.timer_failures()["step"]["count"] == 3


def test_sites_are_judged_apart(tf):
    tf.report_timer_failure("a", ValueError("x"))
    tf.report_timer_failure("b", ValueError("x"))
    assert [s for s, _, _ in tf.shown] == ["a", "b"]


def test_a_step_that_ran_well_shows_the_same_failure_again(tf):
    tf.report_timer_failure("step", ValueError("boom"))
    tf.timer_step_ok("step")
    tf.clock[0] += 5.0
    tf.report_timer_failure("step", ValueError("boom"))
    assert len(tf.shown) == 2
    assert tf.timer_failures()["step"]["count"] == 2


def test_a_failure_right_after_an_ok_step_still_waits_out_the_rate_limit(tf):
    tf.report_timer_failure("step", ValueError("boom"))
    tf.timer_step_ok("step")
    tf.clock[0] += 4.9
    tf.report_timer_failure("step", ValueError("boom"))
    assert len(tf.shown) == 1
    tf.timer_step_ok("step")      # the held one is shown by the next good tick
    assert len(tf.shown) == 2


def test_a_step_that_ran_well_shows_a_held_back_message_now(tf):
    tf.report_timer_failure("step", ValueError("n=1"))
    tf.clock[0] += 1
    tf.report_timer_failure("step", ValueError("n=2"))
    assert len(tf.shown) == 1
    tf.timer_step_ok("step")
    assert [m for _, m, _ in tf.shown] == ["ValueError: n=1", "ValueError: n=2"]
    # shown with no traceback: the exception is gone
    assert tf.shown[-1][2] is None
    # once shown, a further ok shows nothing
    tf.timer_step_ok("step")
    assert len(tf.shown) == 2


def test_a_step_that_never_failed_or_never_shown_is_left_alone(tf):
    tf.timer_step_ok("never")
    assert tf.shown == [] and tf.timer_failures() == {}
    tf.report_timer_failure("step", ValueError("boom"))
    tf.timer_step_ok("step")
    tf.timer_step_ok("step")
    assert len(tf.shown) == 1


def test_a_failure_that_ends_the_step_shows_every_time(tf):
    for _ in range(3):
        tf.report_timer_failure("modal", ValueError("same"), repeating=False)
    assert len(tf.shown) == 3
    # and not rate limited
    tf.report_timer_failure("modal", ValueError("other"), repeating=False)
    assert len(tf.shown) == 4


def test_a_held_message_that_was_shown_by_a_non_repeating_report_is_not_pending(tf):
    tf.report_timer_failure("s", ValueError("n=1"))
    tf.clock[0] += 1
    tf.report_timer_failure("s", ValueError("n=2"))          # held
    tf.report_timer_failure("s", ValueError("n=3"), repeating=False)  # shown
    assert [m for _, m, _ in tf.shown][-1] == "ValueError: n=3"
    tf.timer_step_ok("s")
    assert len(tf.shown) == 2


def test_a_long_message_is_cut_and_marked(tf):
    tf.report_timer_failure("s", ValueError("x" * 1000))
    message = tf.shown[0][1]
    assert message == ("ValueError: " + "x" * 1000)[:400] + "..."
    exact = "ValueError: ".ljust(400, "y")[len("ValueError: "):]
    tf.report_timer_failure("t", ValueError(exact))
    assert tf.shown[1][1] == "ValueError: " + exact and not tf.shown[1][1].endswith("...")


def test_forgetting_clears_every_site(tf):
    tf.report_timer_failure("s", ValueError("x"))
    tf.forget_timer_failures()
    assert tf.timer_failures() == {}
    tf.report_timer_failure("s", ValueError("x"))
    assert len(tf.shown) == 2


def test_showing_prints_the_traceback_and_writes_the_console(monkeypatch, capsys):
    module = load_addon_module("core.timer_failures")
    lines = []
    console_module = load_addon_module("models.console")
    monkeypatch.setattr(console_module, "console",
                        types.SimpleNamespace(write=lines.append))
    try:
        raise KeyError("k")
    except KeyError as exc:
        module._show("site", "KeyError: 'k'", exc)
    assert lines == ["[site] failed: KeyError: 'k'"]
    err = capsys.readouterr().err
    assert "site failed: KeyError: 'k'" in err and "Traceback" in err
    module._show("site", "held", None)
    err = capsys.readouterr().err
    assert "site failed: held" in err and "Traceback" not in err
    assert lines[-1] == "[site] failed: held"
