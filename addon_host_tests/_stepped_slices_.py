# File: test_stepped_slices.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
"""How long a slice of ``core.stepped`` is and what ends one. The clock is a
counter the steps move, so nothing here depends on the machine's speed.
"""

from conftest import load_addon_module

stepped = load_addon_module("core.stepped")


def _steps_in_first_slice(budget, step_seconds, wait_at=None):
    now = [0.0]
    ran = [0]

    def steps():
        for i in range(1000):
            now[0] += step_seconds
            ran[0] += 1
            yield stepped.WAIT if i == wait_at else None

    runner = stepped.Runner(steps(), stepped.Job("x"), clock=lambda: now[0])
    assert runner.advance(budget) == (False, None)
    return ran[0]


def test_a_cheap_turn_keeps_slices_short():
    assert stepped.slice_budget(0.0, 0.0) == stepped.BUDGET
    assert stepped.slice_budget(0.05, 0.05) == 0.05
    assert stepped.slice_budget(0.09, 0.09) == stepped.MAX_BUDGET
    # One slow turn alone, the first redraw after a change, lengthens nothing.
    assert stepped.slice_budget(0.3, 0.01) == stepped.MAX_BUDGET


def test_slow_turns_are_worked_twice_as_long_up_to_the_cap():
    assert stepped.SLOW_TURN == 0.1
    assert stepped.slice_budget(0.101, 0.3) == stepped.SLOW_BUDGET
    assert stepped.slice_budget(10.0, 10.0) == stepped.SLOW_BUDGET
    # A slice never outlasts the cap however slow the redraw, so the loop turns.
    assert _steps_in_first_slice(stepped.slice_budget(10.0, 10.0), 0.01) <= 19


def test_a_wait_ends_a_slice_unless_turns_are_slow():
    assert _steps_in_first_slice(stepped.BUDGET, 0.001, wait_at=2) == 3
    assert _steps_in_first_slice(stepped.SLOW_BUDGET, 0.001, wait_at=2) > 100


def test_small_work_starts_no_thread():
    import threading

    here = threading.get_ident()

    def run(size):
        steps = stepped.in_thread(threading.get_ident, size)
        yields = []
        try:
            while True:
                yields.append(next(steps))
        except StopIteration as stop:
            return stop.value, yields

    assert run(stepped.INLINE_SIZE - 1) == (here, [])
    assert run(stepped.INLINE_SIZE)[0] != here
