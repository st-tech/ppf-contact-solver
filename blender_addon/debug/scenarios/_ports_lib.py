# File: scenarios/_ports_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The ports a scenario allocates and uses a moment later (its MCP listener,
# the server the add-on is told to launch).
#
# A port taken by binding port 0 and closing is handed back to the next
# program that asks the kernel for one, and to any outgoing connection that
# is given it as its source port, before the program it was meant for binds
# it. Eight gate runs lost one scenario each to that ("server (slot N) did
# not reach SERVER_READY within 15.0s", server stderr "Address already in
# use"); the rig's own servers now start on port 0 and report the port they
# got, which leaves no window. For a port that has to be named before its
# listener exists, the rig draws from 29500-32700: below the ephemeral range
# (32768-60999 on Linux, 49152-65535 on Windows and macOS), so neither
# another allocation nor an outgoing connection can take it, and above the
# 20000-28999 the stand-ins of rig_remote_kill_port_scope carry on their
# command lines. A number is checked free by a bind, and no number is given
# out twice by one process, because one allocated and not yet bound would
# pass that check again.
#
# The source is a string as well as a function: Blender-side drivers prepend
# it (the MCP scenarios allocate their own listener's port inside Blender).

from __future__ import annotations

PORT_LOW = 29500
PORT_HIGH = 32700

PORTS_LIB = r"""
import random
import socket
import threading

_PORTS_LOCK = threading.Lock()
_PORTS_GIVEN = set()


def alloc_rig_port(low=29500, high=32700):
    # A free port in [low, high), never one this process gave out before.
    rng = random.SystemRandom()
    for _ in range(2000):
        port = rng.randrange(low, high)
        with _PORTS_LOCK:
            if port in _PORTS_GIVEN:
                continue
            probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            finally:
                probe.close()
            _PORTS_GIVEN.add(port)
            return port
    raise RuntimeError("no free port in %d-%d" % (low, high - 1))
"""

exec(PORTS_LIB)
