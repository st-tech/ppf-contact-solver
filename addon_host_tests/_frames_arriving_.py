# File: addon_host_tests/_frames_arriving_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Frames on their way onto the objects are a job of the job matrix (its
# Pump row): every refusal the matrix states for it
# reads CommunicatorFacade.frames_arriving, which folds in a run's last live
# fetch still downloading on the I/O worker (EffectRunner.live_fetch_pending).
# The engine has moved on from the run by then and the frame queue is still
# empty, so a reading that dropped the live fetch admits Render Animation,
# Fetch All, a bake or a capture under frames about to be written.
#
# This reads both functions as code: each case below is one state of the
# worker and the answer the model gives for it, and a version of either
# function that leaves a part out fails the case that part is for. The rig
# scenario bl_run_end_frames_in_flight holds the same over a real run.

from types import SimpleNamespace

from conftest import load_addon_module

load_addon_module("models.defaults")
_runner_mod = load_addon_module("core.effect_runner")
_facade_mod = load_addon_module("core.facade")
EffectRunner = _runner_mod.EffectRunner
Activity = _facade_mod.Activity
Server = _facade_mod.Server
Facade = _facade_mod.CommunicatorFacade


def _runner(queue=(), running=False, gen=3):
    """An EffectRunner with only what live_fetch_pending reads."""
    import threading

    runner = EffectRunner.__new__(EffectRunner)
    runner._io_lock = threading.Lock()
    runner._cmd_queue = list(queue)
    runner._live_fetch_running = running
    runner._conn_gen = gen
    return runner


def _queued(runner, only_latest, gen=3, fn=None):
    # (function, args, connection generation, interrupt): a fetch's args are
    # (a, b, c, only_latest).
    return (fn or runner._do_fetch_frames, (None, None, None, only_latest), gen, None)


def test_a_queued_live_fetch_of_this_connection_is_pending():
    runner = _runner()
    runner._cmd_queue.append(_queued(runner, True))
    assert runner.live_fetch_pending() is True


def test_a_live_fetch_downloading_is_pending_with_nothing_queued():
    assert _runner(running=True).live_fetch_pending() is True


def test_nothing_queued_and_nothing_running_is_not_pending():
    assert _runner().live_fetch_pending() is False


def test_a_fetch_of_all_frames_is_not_a_live_fetch():
    # Fetch All reads as FETCHING / APPLYING, which frames_arriving counts
    # through the engine's activity; it is not this job.
    runner = _runner()
    runner._cmd_queue.append(_queued(runner, False))
    assert runner.live_fetch_pending() is False


def test_a_live_fetch_of_an_old_connection_is_not_pending():
    runner = _runner()
    runner._cmd_queue.append(_queued(runner, True, gen=2))
    assert runner.live_fetch_pending() is False


def test_another_command_is_not_a_live_fetch():
    runner = _runner()
    runner._cmd_queue.append(_queued(runner, True, fn=runner._do_exec))
    assert runner.live_fetch_pending() is False


def _facade(activity=Activity.IDLE, pending=False, applying=False, live=False,
            server=Server.RUNNING):
    runner = SimpleNamespace(
        has_pending_animation_frames=lambda: pending,
        applying=applying,
        live_fetch_pending=lambda: live,
    )
    return SimpleNamespace(
        _engine=SimpleNamespace(state=SimpleNamespace(activity=activity, server=server)),
        _runner=runner,
    )


def test_frames_arrive_while_each_of_the_five_things_that_bring_them_holds():
    assert Facade.frames_arriving(_facade(activity=Activity.FETCHING)) is True
    assert Facade.frames_arriving(_facade(activity=Activity.APPLYING)) is True
    assert Facade.frames_arriving(_facade(pending=True)) is True
    assert Facade.frames_arriving(_facade(applying=True)) is True
    assert Facade.frames_arriving(_facade(live=True)) is True


def test_no_frames_arrive_when_none_of_them_holds():
    assert Facade.frames_arriving(_facade()) is False


def test_a_live_fetch_on_a_server_that_is_gone_brings_no_frames():
    # The server killed under a run: the fetch still on the worker ends only
    # once its connection attempts fail (about two seconds each on Windows),
    # and until then it must not read as frames arriving, or every tool that
    # needs the server is refused with "fetching or applying frames" rather
    # than naming the stopped server (bl_mcp_server_killed_mid_job).
    for server in (Server.UNKNOWN, Server.LAUNCHING, Server.STOPPING):
        assert Facade.frames_arriving(_facade(live=True, server=server)) is False
    assert Facade.frames_arriving(_facade(live=True, server=Server.RUNNING)) is True


def test_frames_already_downloaded_arrive_whatever_became_of_the_server():
    for server in (Server.UNKNOWN, Server.RUNNING):
        assert Facade.frames_arriving(_facade(pending=True, server=server)) is True
        assert Facade.frames_arriving(_facade(applying=True, server=server)) is True
