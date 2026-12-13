# File: addon_host_tests/_mcp_server_start_stop_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Start and Stop of `mcp/mcp_server.py` on real sockets: a restart on the same
# port, a refused restart that leaves the running server alone, what a refused
# start keeps of the last run, a slow bind that start waits for, a Stop that
# does nothing twice, and a run that one of its two accept loops ended.

from __future__ import annotations

import socket
import threading
import time

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def server_mod():
    load_addon_module("mcp.http_handler")
    return load_addon_module("mcp.mcp_server")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _answers(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=3) as s:
            s.settimeout(3)
            s.sendall(
                f"OPTIONS /mcp HTTP/1.1\r\nHost: localhost:{port}\r\n"
                "Connection: close\r\n\r\n".encode())
            return s.recv(64).startswith(b"HTTP/1.")
    except OSError:
        return False


def _refused(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(2)
        try:
            s.connect(("127.0.0.1", port))
        except ConnectionRefusedError:
            return True
        except OSError:
            return False
    return False


def _wait(condition, seconds=6.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if condition():
            return True
        time.sleep(0.05)
    return condition()


@pytest.fixture()
def server(server_mod):
    server = server_mod.BlenderMCPServer()
    yield server
    server.stop()


def test_a_restart_on_the_port_it_runs_on_keeps_serving(server):
    port = _free_port()
    server.start(port)
    first = server.server
    server.start(port)
    assert server.is_running() and server.port == port
    assert server.server is not first
    assert _answers(port)


def test_a_start_on_another_taken_port_leaves_the_running_server_alone(server):
    port, taken = _free_port(), _free_port()
    server.start(port)
    running, thread, listener = server.server, server.thread, server.listener
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", taken))
        holder.listen(1)
        with pytest.raises(Exception, match=f"port {taken} is held.*keeps running on port {port}"):
            server.start(taken)
    assert server.is_running() and server.port == port
    assert server.server is running and server.thread is thread
    assert server.listener is listener and not listener.closed
    assert _answers(port)


def test_a_start_on_another_free_port_moves_the_server(server):
    port, other = _free_port(), _free_port()
    server.start(port)
    server.start(other)
    assert server.port == other and _answers(other)
    assert _wait(lambda: _refused(port))


def test_a_refused_start_keeps_the_port_and_listener_of_the_last_run(server_mod, monkeypatch):
    server = server_mod.BlenderMCPServer()
    port, taken = _free_port(), _free_port()
    server.start(port)
    server.stop()
    listener = server.listener
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", taken))
        holder.listen(1)
        with pytest.raises(Exception, match="held by another program"):
            server.start(taken)
        assert (server.port, server.listener) == (port, listener)
        # the port found free by the probe and taken in between
        monkeypatch.setattr(server_mod, "is_port_available", lambda *a, **k: True)
        with pytest.raises(Exception, match="Failed to bind"):
            server.start(taken)
    assert (server.port, server.listener) == (port, listener)
    assert not server.is_running()


def test_a_failed_start_is_not_held_against_the_next_one(server_mod, monkeypatch):
    server = server_mod.BlenderMCPServer()
    taken, port = _free_port(), _free_port()
    with monkeypatch.context() as patch:
        patch.setattr(server_mod, "is_port_available", lambda *a, **k: True)
        with socket.socket() as holder:
            holder.bind(("127.0.0.1", taken))
            holder.listen(1)
            with pytest.raises(Exception, match="Failed to bind"):
                server.start(taken)
    assert server._bind_error is not None
    try:
        server.start(port)
        assert server._bind_error is None and _answers(port)
    finally:
        server.stop()


def test_a_note_about_a_missing_ipv6_does_not_outlive_its_run(server_mod, monkeypatch):
    server = server_mod.BlenderMCPServer()
    port, taken = _free_port(), _free_port()
    with monkeypatch.context() as patch:
        patch.setattr(server_mod, "ipv6_loopback_available", lambda: False)
        server.start(port)
        server.stop()
    assert server.ipv6_note
    # a bind that fails (the port probe saw it free) is a start of its own
    monkeypatch.setattr(server_mod, "is_port_available", lambda *a, **k: True)
    with socket.socket() as holder:
        holder.bind(("127.0.0.1", taken))
        holder.listen(1)
        with pytest.raises(Exception, match="Failed to bind"):
            server.start(taken)
    assert server.ipv6_note is None


def test_start_waits_for_a_slow_bind_even_after_an_earlier_run(server_mod, monkeypatch):
    server = server_mod.BlenderMCPServer()
    port = _free_port()
    server.start(port)
    server.stop()
    real = server_mod.MCPHTTPServer

    class Slow(real):
        def __init__(self, *args, **kwargs):
            time.sleep(0.5)
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(server_mod, "MCPHTTPServer", Slow)
    try:
        server.start(port)
        assert server.server is not None and _answers(port)
    finally:
        server.stop()


def test_the_two_sockets_share_one_connection_count(server):
    server.start(_free_port())
    if server.server6 is None:
        pytest.skip("no IPv6 loopback on this host")
    assert server.server6._count is server.server._count
    assert server.server6._slot_freed is server.server._slot_freed


def test_stop_of_a_stopped_server_changes_nothing(server_mod, monkeypatch):
    calls = []
    for name in ("clear_all_sessions", "end_all_subscriptions", "refuse_queued_tasks"):
        monkeypatch.setattr(server_mod, name, lambda name=name: calls.append(name))
    server = server_mod.BlenderMCPServer()
    server.stop()
    assert calls == []
    server.start(_free_port())
    server.stop()
    assert sorted(calls) == ["clear_all_sessions", "end_all_subscriptions",
                             "refuse_queued_tasks"]
    server.stop()
    assert len(calls) == 3


@pytest.mark.parametrize("which", ["server", "server6"])
def test_a_run_whose_accept_loop_ended_is_stopped_whole(server_mod, which):
    server = server_mod.BlenderMCPServer()
    port = _free_port()
    server.start(port)
    if server.server6 is None:
        server.stop()
        pytest.skip("no IPv6 loopback on this host")
    sockets = (server.server, server.server6)
    threads = threading.active_count()
    getattr(server, which).server_close()      # the accept loop of one family ends
    assert _wait(lambda: not server.is_running())
    server.stop()
    # Stop let go of both sockets and joined both loops, whatever had ended
    assert server.server is None and server.server6 is None
    assert server.thread is None and server.thread6 is None
    assert all(s.socket.fileno() == -1 for s in sockets)
    assert _wait(lambda: _refused(port))
    assert _wait(lambda: threading.active_count() <= threads - 1)
    assert server.listener.closed


def test_a_start_after_an_accept_loop_ended_takes_the_port_again(server_mod):
    server = server_mod.BlenderMCPServer()
    port = _free_port()
    server.start(port)
    if server.server6 is None:
        server.stop()
        pytest.skip("no IPv6 loopback on this host")
    try:
        server.server6.server_close()
        assert _wait(lambda: not server.is_running())
        server.start(port)
        assert server.is_running() and _answers(port)
    finally:
        server.stop()


def test_a_run_is_held_by_any_socket_or_live_loop(server_mod):
    from types import SimpleNamespace as NS
    server = server_mod.BlenderMCPServer()
    assert not server._holds_a_run()
    server.running = True            # a flag with no loop behind it is no run
    assert not server.is_running()
    server.running = False
    live, dead = NS(is_alive=lambda: True), NS(is_alive=lambda: False)
    for field in ("server", "server6", "thread", "thread6"):
        server = server_mod.BlenderMCPServer()
        setattr(server, field, live)
        assert server._holds_a_run(), field
        setattr(server, field, dead if field.startswith("thread") else None)
        assert not server._holds_a_run(), field


def test_a_bind_that_never_reports_is_refused_and_leaves_the_last_run(server_mod):
    server = server_mod.BlenderMCPServer()
    port, other = _free_port(), _free_port()
    server.start(port)
    server.stop()
    listener = server.listener

    class Silent:
        def clear(self): pass
        def set(self): pass
        def wait(self, timeout=None): return False

    real = server._bind_ready
    server._bind_ready = Silent()
    try:
        with pytest.raises(Exception, match="Timed out waiting for bind"):
            server.start(other)
        assert not server.running
        assert (server.port, server.listener) == (port, listener)
    finally:
        server._bind_ready = real
        server.stop()
    assert _wait(lambda: _refused(other))


def test_stop_closes_both_sockets_and_wakes_both_loops_promptly(server):
    server.start(_free_port())
    if server.server6 is None:
        pytest.skip("no IPv6 loopback on this host")
    sockets = (server.server, server.server6)
    threads = (server.thread, server.thread6)
    began = time.monotonic()
    server.stop()
    # each accept loop waits up to a second for a connection (Stop takes a
    # millisecond with the wake-up, a second without): the wake-up
    # connection to each ends that wait, so both ended well inside it
    assert time.monotonic() - began < 0.5
    assert all(s.socket.fileno() == -1 for s in sockets)
    assert not any(t.is_alive() for t in threads)


def test_unloading_the_add_on_lets_go_of_a_run_whose_accept_loop_ended(server_mod, monkeypatch):
    mine = server_mod.BlenderMCPServer()
    monkeypatch.setattr(server_mod, "mcp_server", mine)
    port = _free_port()
    mine.start(port)
    if mine.server6 is None:
        mine.stop()
        pytest.skip("no IPv6 loopback on this host")
    try:
        mine.server6.server_close()
        assert _wait(lambda: not mine.is_running())
        server_mod.cleanup_mcp_server()
        assert mine.server is None and mine.server6 is None
        assert mine.thread is None and mine.thread6 is None
        assert _wait(lambda: _refused(port))
    finally:
        mine.stop()


def test_unloading_the_add_on_with_nothing_running_changes_nothing(server_mod, monkeypatch):
    mine = server_mod.BlenderMCPServer()
    monkeypatch.setattr(server_mod, "mcp_server", mine)
    stops = []
    monkeypatch.setattr(mine, "stop", lambda: stops.append(1))
    server_mod.cleanup_mcp_server()
    assert stops == []
