# File: addon_host_tests/_mcp_server_listens_on_both_loopbacks_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP server answers on 127.0.0.1 and on ::1 at the same port, because a
# client resolving `localhost` to ::1 first (older Node, some Windows setups)
# gets ECONNREFUSED from an IPv4-only listener. A taken port stays refused,
# never swapped, whichever family holds it, and a refused Start or a Stop leaves
# neither socket, thread nor descriptor behind.

from __future__ import annotations

import os
import socket
import threading
import time

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def server_mod():
    load_addon_module("mcp.http_handler")
    return load_addon_module("mcp.mcp_server")


@pytest.fixture(scope="module")
def utils_mod():
    return load_addon_module("mcp.server_utils")


def _v6():
    if not socket.has_ipv6:
        pytest.skip("no IPv6 on this host")
    try:
        with socket.socket(socket.AF_INET6) as probe:
            probe.bind(("::1", 0))
    except OSError:
        pytest.skip("no IPv6 loopback on this host")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _ask(family, host, port, host_header) -> bytes:
    with socket.socket(family) as s:
        s.settimeout(5)
        s.connect((host, port))
        s.sendall(
            f"OPTIONS /mcp HTTP/1.1\r\nHost: {host_header}\r\n"
            "Connection: close\r\n\r\n".encode()
        )
        data = b""
        while chunk := s.recv(4096):
            data += chunk
        return data


def _refused(family, host, port) -> bool:
    with socket.socket(family) as s:
        s.settimeout(2)
        try:
            s.connect((host, port))
        except ConnectionRefusedError:
            return True
        except OSError:
            return False
    return False


def _fds() -> int:
    return len(os.listdir("/proc/self/fd")) if os.path.isdir("/proc/self/fd") else -1


def test_both_families_answer_and_stop_closes_both(server_mod):
    _v6()
    server = server_mod.BlenderMCPServer()
    port = _free_port()
    server.start(port)
    try:
        assert server.listening_on() == [f"127.0.0.1:{port}", f"[::1]:{port}"]
        assert server.ipv6_note is None
        four = _ask(socket.AF_INET, "127.0.0.1", port, f"localhost:{port}")
        six = _ask(socket.AF_INET6, "::1", port, f"[::1]:{port}")
        assert four.startswith(b"HTTP/1.") and six.startswith(b"HTTP/1.")
        assert four.split(b"\r\n")[0] == six.split(b"\r\n")[0]
        # The same Host/Origin rule on the IPv6 socket: a foreign Host is refused.
        foreign = _ask(socket.AF_INET6, "::1", port, "evil.example")
        assert b" 403 " in foreign.split(b"\r\n")[0]
    finally:
        server.stop()
    assert _refused(socket.AF_INET, "127.0.0.1", port)
    assert _refused(socket.AF_INET6, "::1", port)
    assert server.server is None and server.server6 is None
    assert server.thread is None and server.thread6 is None


def test_a_taken_port_is_refused_on_either_family_and_holds_nothing(server_mod):
    _v6()
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        server = server_mod.BlenderMCPServer()
        port = _free_port()
        threads, fds = _settled()
        with socket.socket(family) as holder:
            if family == socket.AF_INET6:
                holder.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            holder.bind((host, port))
            holder.listen(1)
            with pytest.raises(Exception, match=f"port {port} is held by another program"):
                server.start(port)
        assert not server.is_running()
        assert server.server is None and server.server6 is None
        assert _settled() == (threads, fds)
        # Nothing of the refused start is left bound: both sockets are free.
        for fam, h in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
            with socket.socket(fam) as probe:
                if fam == socket.AF_INET6:
                    probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                if family != fam:
                    probe.bind((h, port))


def test_a_bind_that_fails_on_ipv6_alone_leaves_nothing_half_bound(server_mod, monkeypatch):
    _v6()
    port = _free_port()
    # The pre-check passes (as when a program takes the port just after it),
    # then the ::1 bind finds it taken: the IPv4 socket must be let go.
    monkeypatch.setattr(server_mod, "is_port_available", lambda *a, **k: True)
    server = server_mod.BlenderMCPServer()
    threads, fds = _settled()
    with socket.socket(socket.AF_INET6) as holder:
        holder.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        holder.bind(("::1", port))
        holder.listen(1)
        with pytest.raises(Exception, match="Failed to bind"):
            server.start(port)
    assert not server.is_running()
    assert _refused(socket.AF_INET, "127.0.0.1", port)
    assert _settled() == (threads, fds)


def test_a_host_without_ipv6_runs_ipv4_only_and_says_so(server_mod, monkeypatch):
    monkeypatch.setattr(server_mod, "ipv6_loopback_available", lambda: False)
    server = server_mod.BlenderMCPServer()
    port = _free_port()
    server.start(port)
    try:
        assert server.listening_on() == [f"127.0.0.1:{port}"]
        assert server.server6 is None
        assert "IPv6 is unavailable" in server.ipv6_note
        assert "127.0.0.1" in server.ipv6_note
    finally:
        server.stop()


def test_the_port_probe_covers_ipv6(utils_mod):
    _v6()
    port = _free_port()
    assert utils_mod.is_port_available(port)
    with socket.socket(socket.AF_INET6) as holder:
        holder.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        holder.bind(("::1", port))
        holder.listen(1)
        assert not utils_mod.is_port_available(port)
    assert utils_mod.is_port_available(port)


def _settled() -> tuple[int, int]:
    """The thread and descriptor counts once they stop changing. Stop's wake-up
    connection leaves one short request thread that ends a moment after Stop
    returns, so a count taken at that instant is not the run's count."""
    deadline = time.monotonic() + 5
    last = (threading.active_count(), _fds())
    stable_since = time.monotonic()
    while time.monotonic() < deadline:
        time.sleep(0.05)
        now = (threading.active_count(), _fds())
        if now != last:
            last, stable_since = now, time.monotonic()
        elif time.monotonic() - stable_since >= 0.5:
            break
    return last


def test_repeated_start_stop_leaks_no_thread_or_descriptor(server_mod):
    _v6()
    server = server_mod.BlenderMCPServer()
    port = _free_port()
    server.start(port)
    server.stop()
    threads, fds = _settled()
    for _ in range(5):
        server.start(port)
        server.stop()
    assert _settled() == (threads, fds)


def test_stop_leaves_the_port_bindable_without_address_reuse(server_mod):
    # Stop's wake-up connection must not leave the port in TIME_WAIT on the
    # server side: a plain bind (no SO_REUSEADDR, as a program or the replay
    # holding the port makes) must succeed the moment Stop returns.
    server = server_mod.BlenderMCPServer()
    for _ in range(30):
        port = _free_port()
        server.start(port)
        server.stop()
        with socket.socket() as plain:
            plain.bind(("127.0.0.1", port))
