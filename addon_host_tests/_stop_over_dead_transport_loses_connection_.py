# File: _stop_over_dead_transport_loses_connection_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Stop Server over an SSH or Docker transport that has died could not reach
# the host. The stop was ended with an error and nothing else, so the panel
# stayed connected over a closed link with nothing polling. It is the
# connection lost, as a failed query over the same link is.

import pytest

from conftest import load_addon_module

RM = load_addon_module("core.effect_runner")
EV = load_addon_module("core.events")


class Backend:
    backend_type = "ssh"
    container = ""
    server_port = 9090

    def __init__(self, alive):
        self._alive = alive

    def exec_command(self, *a, **k):
        return {"exit_code": 1, "stdout": [], "stderr": ["dead"]}

    def query(self, *a, **k):
        return ({}, False)

    def is_alive(self):
        return self._alive


def run_stop(alive):
    got = []

    class Engine:
        def dispatch(self, e):
            got.append(e)

    r = RM.EffectRunner(Engine())
    r.stop()
    r._backend = Backend(alive)
    r._project_name = "p"
    r._running_job.gen = r._conn_gen
    r._running_job.interrupt = r._interrupt
    try:
        r._do_stop_server()
    except Exception as exc:  # the worker's job-failed handling takes it
        return got, exc
    return got, None


def test_a_stop_over_a_dead_transport_raises_for_the_worker():
    got, exc = run_stop(alive=False)
    assert isinstance(exc, ConnectionError)
    assert "Stop Server" in str(exc)


def test_a_stop_that_could_not_tell_over_a_live_transport_is_an_error_only():
    got, exc = run_stop(alive=True)
    assert exc is None
    assert [type(e).__name__ for e in got] == ["ErrorOccurred"]
