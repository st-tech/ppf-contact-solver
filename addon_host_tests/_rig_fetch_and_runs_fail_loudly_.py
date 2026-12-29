# File: _rig_fetch_and_runs_fail_loudly_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The rig driver's run_and_wait and fetch_and_drain raise when the run is not
# over or a frame is missing. A scenario once passed with only its first and
# last frames fetched: the wait for the run timed out in silence, the Fetch All
# was refused while the solver ran, and that too went unsaid.

import contextlib
import sys
import threading
import time
import types
from pathlib import Path

import pytest

SCENARIOS = Path(__file__).resolve().parents[1] / "blender_addon" / "debug" / "scenarios"


def _helpers_class():
    source = (SCENARIOS / "_driver_lib.py").read_text(encoding="utf-8")
    body = source.split('DRIVER_LIB = BUILD_FAILURE_LIB + FLUID_BAKE_LIB + r"""', 1)[1]
    body = body.split('\n"""', 1)[0]
    stubbed = "bpy" not in sys.modules
    if stubbed:
        sys.modules["bpy"] = types.ModuleType("bpy")
    try:
        names = {}
        exec(body, names)
    finally:
        if stubbed:
            del sys.modules["bpy"]
    return names["DriverHelpers"]


def _named(name):
    return types.SimpleNamespace(name=name)


def _driver(*, solver="READY", frame=5, delivered=5, accepted=True, error=""):
    """A driver whose server has *frame* frames and whose Fetch All brings
    *delivered* of them, or is refused."""
    state = types.SimpleNamespace(
        solver=_named(solver), activity=_named("IDLE"), server=_named("RUNNING"), frame=frame,
        completed_fetch=0, busy=False, error=error, start_refusal="")
    runner = types.SimpleNamespace(
        _anim_lock=threading.Lock(), _anim_frames=[], _anim_applied=0, _anim_total=0,
        clear_fetched_frames=lambda: None)

    def fetch():
        if not accepted:
            return 0
        runner._anim_total = runner._anim_applied = delivered
        state.completed_fetch = 7
        return 7

    dh = object.__new__(_helpers_class())
    dh.facade = types.SimpleNamespace(
        engine=types.SimpleNamespace(state=state, dispatch=lambda event: None),
        runner=runner, tick=lambda: None)
    dh.client = types.SimpleNamespace(apply_animation=lambda: None)
    dh.events = types.SimpleNamespace(PollTick=object)
    dh.com = types.SimpleNamespace(fetch=fetch, run=lambda: True)
    dh.log = lambda message: None
    return dh


def _raises(match):
    return pytest.raises(RuntimeError, match=match) if match else contextlib.nullcontext()


@pytest.mark.parametrize("case, match", [
    ({}, None),
    ({"frame": 0, "delivered": 0}, None),
    ({"accepted": False}, "Fetch All was refused"),
    ({"delivered": 2}, "did not bring every frame"),
    ({"delivered": 0}, "did not bring every frame"),
    ({"solver": "FAILED", "frame": 0, "delivered": 0, "error": "FATAL: a face"}, "FATAL: a face"),
])
def test_fetch_and_drain_returns_only_with_every_frame(case, match):
    dh = _driver(**case)
    with _raises(match):
        dh.fetch_and_drain(fetch_timeout=0.3, drain_timeout=0.3)


@pytest.mark.parametrize("solver, match", [
    ("READY", None),
    ("FAILED", None),
    ("RUNNING", "not over"),
    ("SAVING", "not over"),
])
def test_run_and_wait_says_when_the_run_is_not_over(solver, match):
    with _raises(match):
        _driver(solver=solver).run_and_wait(timeout=0.2)


def test_fetch_and_drain_does_not_wait_out_a_failed_solver():
    dh = _driver(solver="FAILED", frame=0, delivered=0, error="FATAL")
    started = time.monotonic()
    with _raises("FATAL"):
        dh.fetch_and_drain(fetch_timeout=30.0, drain_timeout=30.0)
    assert time.monotonic() - started < 10.0
