# File: _failed_launch_and_raising_disconnect_leave_nothing_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A remote launch whose startup wait failed left the server it had started
# running, and the next Start Server died on its port. And a backend whose
# disconnect raised (SSH lets a close error through) skipped the rest of the
# teardown, which left the old connection's project name for the next one.

import pytest

from conftest import load_addon_module

RM = load_addon_module("core.effect_runner")


class Engine:
    def __init__(self):
        self.got = []

    def dispatch(self, e):
        self.got.append(e)


class Raising:
    backend_type = "ssh"

    def disconnect(self):
        raise OSError("the close failed")


def test_a_disconnect_that_raises_still_forgets_the_connection():
    r = RM.EffectRunner(Engine())
    r.stop()
    r._backend = Raising()
    r._project_name = "p"
    with pytest.raises(OSError):
        r._do_disconnect()
    assert r._backend is None
    assert r._project_name is None


class Remote:
    backend_type = "ssh"
    container = ""
    server_port = 9090
    current_directory = "/r"

    def __init__(self):
        self.commands = []

    def exec_command(self, cmd, **k):
        self.commands.append(cmd)
        # The launch script runs; the startup log then names a failure.
        if "progress" in cmd or "cat " in cmd or "tail" in cmd:
            return {"exit_code": 0, "stdout": ["ERROR the server failed"], "stderr": []}
        return {"exit_code": 0, "stdout": [], "stderr": []}

    def query(self, *a, **k):
        return ({}, False)

    def is_alive(self):
        return True


def test_a_remote_launch_that_fails_after_it_started_ends_what_it_started(monkeypatch):
    killed = []
    monkeypatch.setattr(
        RM, "kill_remote_server",
        lambda run, where, port: killed.append(port),
    )
    r = RM.EffectRunner(Engine())
    r.stop()
    r._remote_server_binary = lambda *a, **k: "/r/target/cuda/release/ppf-cts-server"
    backend = Remote()
    r._backend = backend
    r._project_name = "p"
    r._running_job.gen = r._conn_gen
    r._running_job.interrupt = r._interrupt
    with pytest.raises(Exception, match="startup failed"):
        r._do_launch_server(-1, "", "cpu", "", None)
    assert killed == [9090]


def test_a_launch_of_a_connection_since_replaced_ends_nothing_of_the_new_one(monkeypatch):
    killed = []
    monkeypatch.setattr(
        RM, "kill_remote_server",
        lambda run, where, port: killed.append(port),
    )
    r = RM.EffectRunner(Engine())
    r.stop()
    r._remote_server_binary = lambda *a, **k: "/r/target/cuda/release/ppf-cts-server"
    backend = Remote()
    r._backend = backend
    r._project_name = "p"
    r._running_job.gen = r._conn_gen - 1  # the launch belongs to an earlier connection
    r._running_job.interrupt = r._interrupt
    with pytest.raises(Exception):
        r._do_launch_server(-1, "", "cpu", "", None)
    assert killed == []
