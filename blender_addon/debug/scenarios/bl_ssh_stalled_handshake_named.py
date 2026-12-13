# File: scenarios/bl_ssh_stalled_handshake_named.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A host that accepts the connection and then says nothing is reported as
# what it is.
#
# Background: the handshake is capped (backends.SSH_HANDSHAKE_TIMEOUT_S) so a
# dead host is reported rather than waited on. But paramiko's three timers
# (connect, banner, authentication) all run out together, the banner timer
# closes the transport, and the authentication step then raised "No existing
# session", which is what the Connection box and get_connection_info showed
# after 20 seconds: a message that names neither the host nor the cause.
#
# A real paramiko connects to a listener on this machine that accepts and
# never speaks; the cap is shortened so the scenario takes seconds.
#
#   A. stalled_host_is_named -- create_backend("ssh") against it fails with a
#      message naming host:port and the handshake that did not finish, and
#      not "No existing session".
#   B. stalled_jump_host_is_named -- the same through a ProxyJump hop: the
#      message names the jump host and the handshake.
#   C. refused_port_is_unchanged -- a port nothing listens on still fails
#      with paramiko's own text (the translation covers the one message).
#
# No server, no solver; loopback sockets only.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: a socket and a thread; no window.
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import socket, threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

def check(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}

listener = socket.socket()
accepted = []
stop = threading.Event()
try:
    backends = __import__(pkg + ".core.backends", fromlist=["x"])
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen(8)
    listener.settimeout(0.2)
    port = listener.getsockname()[1]

    def hold():
        while not stop.is_set():
            try:
                accepted.append(listener.accept()[0])
            except OSError:
                pass
    threading.Thread(target=hold, daemon=True).start()

    backends.SSH_HANDSHAKE_TIMEOUT_S = 2.0

    def failure(config):
        try:
            backends.create_backend("ssh", config)
        except Exception as exc:
            return str(exc)
        return None

    base = {"host": "127.0.0.1", "port": port, "username": "nobody",
            "key_path": None, "path": "/tmp/x"}
    stalled = failure(base)
    check("A_stalled_host_is_named",
          stalled is not None and "No existing session" not in stalled
          and ("127.0.0.1:%d" % port) in stalled and "handshake" in stalled,
          {"message": stalled})

    hop = {"host": "127.0.0.1", "port": port, "username": "nobody", "key_path": None}
    via = failure(dict(base, host="192.0.2.9", port=22, jumps=[hop]))
    check("B_stalled_jump_host_is_named",
          via is not None and "No existing session" not in via
          and via.startswith("Jump host 127.0.0.1:%d failed" % port)
          and "handshake" in via,
          {"message": via})

    closed = socket.socket()
    closed.bind(("127.0.0.1", 0))
    dead = closed.getsockname()[1]
    closed.close()
    refused = failure(dict(base, port=dead))
    check("C_refused_port_is_unchanged",
          refused is not None and "handshake" not in refused
          and "No existing session" not in refused,
          {"message": refused})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    stop.set()
    for sock in accepted:
        sock.close()
    listener.close()
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
