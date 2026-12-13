# File: _engine_tick_runs_every_effect_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The engine commits an event's state before it runs the effects. An effect
# that raised ended the rest of them, which left the state waiting on reports
# (a query, the fetched record being set) that were never asked for. Every
# effect runs, and the first error is raised once all are done.

import pytest

from conftest import load_addon_module

ENG = load_addon_module("core.engine")
EV = load_addon_module("core.events")
TR = load_addon_module("core.transitions")
EF = load_addon_module("core.effects")


class Runner:
    def __init__(self, fail_on=None):
        self.ran = []
        self.fail_on = fail_on

    def execute(self, effect):
        self.ran.append(effect)
        if self.fail_on is not None and len(self.ran) == self.fail_on:
            raise RuntimeError("the first effect raises")


def test_an_effect_that_raises_does_not_end_the_others(monkeypatch):
    engine = ENG.Engine()
    effects = [EF.DoRedrawUI(), EF.DoRedrawUI(), EF.DoRedrawUI()]
    monkeypatch.setattr(ENG, "transition", lambda state, event: (state, effects))
    engine.dispatch(EV.PollTick())
    runner = Runner(fail_on=1)
    with pytest.raises(RuntimeError, match="first effect"):
        engine.tick(runner)
    assert len(runner.ran) == 3


def test_without_an_error_every_effect_runs_and_nothing_is_raised(monkeypatch):
    engine = ENG.Engine()
    effects = [EF.DoRedrawUI(), EF.DoRedrawUI()]
    monkeypatch.setattr(ENG, "transition", lambda state, event: (state, effects))
    engine.dispatch(EV.PollTick())
    runner = Runner()
    engine.tick(runner)
    assert len(runner.ran) == 2
