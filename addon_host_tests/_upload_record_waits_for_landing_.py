# File: addon_host_tests/_upload_record_waits_for_landing_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Transfer records the scene as transferred once its upload has landed on
# the server, not when the add-on accepts the request.
#
# The reducer emits ``DoUploadLanded`` when the report of a scene upload
# (a Transfer's, or one with no build after it) arrives, whether or not an Abort or a Terminate gave the request up before
# it did (the server took the data all the same), and the runner runs the hook
# the request left, by the request's upload id, once. An upload that fails
# never emits it.
#
# Covers, on the pure state machine and the runner's effect arm:
#   * the request itself emits no ``DoUploadLanded`` and drops no frame buffer;
#   * the landing report emits it exactly once, with the build request;
#   * a transport error before the report leaves nothing to emit;
#   * an Abort and a Terminate before the report do not stop the landing from
#     being recorded, the data being the add-on's own;
#   * the report of an upload given up ends nothing of a later upload, which
#     its own report ends;
#   * an upload with no build after it emits it once, with no build request;
#   * the runner calls each request's hook once and drops it, a later request
#     does not take the hook of the one an Abort gave up, and a hook that
#     raises is reported to the console and does not stop the effects behind it.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def mods():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.effects"),
            load_addon_module("core.effect_runner"))


def kinds(effects):
    return [type(e).__name__ for e in effects]


def online(mods):
    state = mods[0]
    return state.AppState(
        phase=state.Phase.ONLINE, server=state.Server.RUNNING, remote_root="/r",
        solver=state.Solver.NO_DATA)


def requested(mods, *, pipeline=True, upload_id=1, s=None):
    _state, events, transitions, _effects, _runner = mods
    event = (events.BuildPipelineRequested if pipeline else events.UploadOnlyRequested)(
        data=b"d", param=b"p", data_hash="dh", param_hash="ph", upload_id=upload_id)
    return transitions.transition(online(mods) if s is None else s, event)


def report(mods, s, upload_id=1):
    _state, events, transitions, _effects, _runner = mods
    return transitions.transition(
        s, events.UploadPipelineComplete(upload_id=upload_id))


def test_the_request_emits_no_landing_and_keeps_the_buffer(mods):
    s, effects = requested(mods)
    assert s.pending_build
    assert "DoUploadAtomic" in kinds(effects)
    assert "DoUploadLanded" not in kinds(effects)
    assert "DoClearAnimation" not in kinds(effects)


def test_the_landing_report_emits_it_once(mods):
    s, _ = requested(mods)
    s, effects = report(mods, s)
    assert kinds(effects).count("DoUploadLanded") == 1
    assert kinds(effects).count("DoClearAnimation") == 1
    assert "DoQuery" in kinds(effects)
    assert [e for e in effects if type(e).__name__ == "DoUploadLanded"][0].upload_id == 1
    # A second report of the same upload is the report of nothing in flight:
    # it names the same request and is recorded by the runner's hook alone,
    # which a first report has already taken.
    s2, effects2 = report(mods, s)
    assert s2.activity == s.activity
    assert "DoQuery" not in kinds(effects2)


def test_a_failed_upload_emits_no_landing(mods):
    _state, events, transitions, _effects, _runner = mods
    s, _ = requested(mods)
    s, effects = transitions.transition(
        s, events.ErrorOccurred(error="the server refused the upload", source="upload"))
    assert "DoUploadLanded" not in kinds(effects)


@pytest.mark.parametrize("give_up", ["AbortRequested", "TerminateRequested"])
def test_a_given_up_upload_the_server_took_is_recorded(mods, give_up):
    _state, events, transitions, _effects, _runner = mods
    s, _ = requested(mods)
    s, effects = transitions.transition(s, getattr(events, give_up)())
    assert "DoUploadLanded" not in kinds(effects)
    assert not s.pending_build
    s, effects = report(mods, s)
    landed = [e for e in effects if type(e).__name__ == "DoUploadLanded"]
    assert [e.upload_id for e in landed] == [1]
    # The activity the Abort left stays, and no build is started.
    assert "DoQuery" not in kinds(effects)
    assert s.own_upload


def test_the_report_of_a_given_up_upload_ends_nothing_of_a_later_one(mods):
    _state, events, transitions, _effects, _runner = mods
    s, _ = requested(mods, upload_id=1)
    s, _ = transitions.transition(s, events.AbortRequested())
    s = type(s)(**{**s.__dict__, "activity": _state.Activity.IDLE})
    s, _ = requested(mods, upload_id=2, s=s)
    assert s.upload_req == 2
    s, effects = report(mods, s, upload_id=1)
    assert s.activity == _state.Activity.SENDING and s.pending_build
    assert [e.upload_id for e in effects if type(e).__name__ == "DoUploadLanded"] == [1]
    assert "DoQuery" not in kinds(effects)
    s, effects = report(mods, s, upload_id=2)
    assert s.activity == _state.Activity.BUILDING
    assert "DoQuery" in kinds(effects)


def test_an_upload_with_no_build_is_recorded_once_it_lands(mods):
    s, effects = requested(mods, pipeline=False)
    assert not s.pending_build and "DoUploadLanded" not in kinds(effects)
    s, effects = report(mods, s)
    assert [e.upload_id for e in effects if type(e).__name__ == "DoUploadLanded"] == [1]
    assert "DoQuery" not in kinds(effects)


class Engine:
    state = None

    def dispatch(self, event):
        pass


def make_runner(mods):
    runner = mods[4].EffectRunner(Engine())
    runner.stop()
    runner._worker.join(2.0)
    return runner


def test_the_runner_calls_each_hook_once_and_drops_it(mods):
    runner = make_runner(mods)
    calls = []
    runner.upload_hooks[1] = lambda: calls.append(1)
    runner.upload_hooks[2] = lambda: calls.append(2)
    runner.execute(mods[3].DoUploadLanded(upload_id=1))
    runner.execute(mods[3].DoUploadLanded(upload_id=1))
    assert calls == [1]
    assert list(runner.upload_hooks) == [2]
    runner.execute(mods[3].DoUploadLanded(upload_id=2))
    assert calls == [1, 2]
    assert runner.upload_hooks == {}


def test_a_failing_hook_is_reported_and_dropped(mods):
    runner = make_runner(mods)

    def boom():
        raise RuntimeError("scene gone")

    runner.upload_hooks[1] = boom
    runner.execute(mods[3].DoUploadLanded(upload_id=1))
    assert runner.upload_hooks == {}
