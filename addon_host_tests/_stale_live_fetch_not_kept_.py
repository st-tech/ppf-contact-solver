# File: addon_host_tests/_stale_live_fetch_not_kept_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A live fetch queued under one animation context, which a Transfer, an Abort
# or a clear has since moved on, is dropped when its worker runs it with the
# pump behind. Kept as the fetch to send once the apply is through, it ran in
# the context that is current then and brought the old run's latest frame into
# the new animation. And a worker whose failure handler itself raises logs it
# and stays: out of the loop it ended the thread, nothing drained the queue
# again and every project switch was refused for good.

import ast

import pytest

from conftest import ADDON_ROOT, load_addon_module


@pytest.fixture(scope="module")
def mods():
    return load_addon_module("core.state"), load_addon_module("core.effect_runner")


def _runner(mods):
    state, runner_mod = mods

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.ONLINE, server="RUNNING",
                                        remote_root="/r")

        def dispatch(self, event):
            pass

    runner = runner_mod.EffectRunner(Engine())
    runner.stop()
    runner._backend = object()
    runner._project_name = "p"
    runner._response_cache.record({"status": "BUSY"})
    return runner


def test_a_fetch_of_a_moved_context_is_not_kept_for_later(mods):
    runner = _runner(mods)
    old_fetched, old_epoch = runner._fetched, runner.animation_epoch
    runner._fetched = []            # the context was replaced since it was queued
    runner._applying = True         # the pump is mid-frame
    runner._do_fetch_frames("/r", 5, old_fetched, True, epoch=old_epoch)
    assert runner._live_fetch_waiting is None


def test_a_fetch_of_the_present_context_is_kept_while_the_pump_is_behind(mods):
    runner = _runner(mods)
    runner._applying = True
    runner._do_fetch_frames("/r", 5, runner._fetched, True, epoch=runner.animation_epoch)
    assert runner._live_fetch_waiting == ("/r", 5)


def test_the_worker_survives_a_failure_handler_that_raises():
    tree = ast.parse((ADDON_ROOT / "core" / "effect_runner.py").read_text(encoding="utf-8"))
    loop = next(n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef) and n.name == "_worker_loop")
    calls = [n for n in ast.walk(loop) if isinstance(n, ast.Call)
             and getattr(n.func, "attr", "") == "_job_failed"]
    assert len(calls) == 1
    guarded = any(
        isinstance(t, ast.Try) and t.handlers
        and any(c is calls[0] for stmt in t.body for c in ast.walk(stmt))
        for t in ast.walk(loop))
    assert guarded, "the failure handler runs outside a guard of its own"
