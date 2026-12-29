# File: _stepped_thread_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# core/stepped.py, steps_in_thread: what a step generator run on a worker thread
# gives the run that waits for it.
#
#   python -m pytest addon_host_tests/_stepped_thread_.py

from __future__ import annotations

import threading
import time

import pytest
from conftest import load_addon_module

stepped = load_addon_module("core.stepped")


def test_the_long_steps_are_off_the_calling_thread():
    where, shares = [], []

    def steps():
        where.append(threading.get_ident())
        time.sleep(0.05)
        yield 0.5
        time.sleep(0.05)
        return "done"

    relay = stepped.steps_in_thread(steps(), shares.append)
    turns = 0
    while True:
        try:
            assert next(relay) is stepped.WAIT
            turns += 1
        except StopIteration as end:
            assert end.value == "done"
            break
    assert where != [threading.get_ident()] and turns > 2 and 0.5 in shares


def test_an_error_reaches_the_caller():
    def steps():
        yield 0.0
        raise KeyError("boom")

    with pytest.raises(KeyError):
        stepped.drain(stepped.steps_in_thread(steps(), lambda share: None))


def test_a_closed_run_stops_the_thread_at_its_next_step():
    made, closed = [], threading.Event()

    def steps():
        try:
            while True:
                time.sleep(0.01)
                made.append(1)
                yield 0.0
        finally:
            closed.set()

    held = steps()
    relay = stepped.steps_in_thread(held, lambda share: None)
    next(relay)
    relay.close()
    assert closed.wait(2.0)
    count = len(made)
    time.sleep(0.05)
    assert len(made) == count
