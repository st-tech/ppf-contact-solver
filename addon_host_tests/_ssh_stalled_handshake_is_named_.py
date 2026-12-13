# File: _ssh_stalled_handshake_is_named_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A host that accepts the connection and never speaks ends paramiko's connect
# with one of two messages, whichever of its three timers is read first. Both
# are reported as the stalled handshake they are, naming the host and port;
# any other failure, a reset or a refusal included, keeps paramiko's text.
# Public Windows run 49090259068 got the banner message where the rig expected
# the handshake wording.

import pytest

from conftest import load_addon_module

backends = load_addon_module("core.backends")


class SSHException(Exception):
    pass


@pytest.mark.parametrize("text", [
    "No existing session",
    "Error reading SSH protocol banner",
    "Error reading SSH protocol banner[WinError 10038] An operation was attempted on something that is not a socket",
])
def test_a_stalled_handshake_is_named(text):
    named = backends._handshake_failure(SSHException(text), "h.example", 2222)
    assert "h.example:2222" in str(named)
    assert "handshake" in str(named)
    assert text not in str(named)


@pytest.mark.parametrize("exc", [
    SSHException("Error reading SSH protocol banner[Errno 104] Connection reset by peer"),
    SSHException("Error reading SSH protocol banner[WinError 10054] reset"),
    SSHException("Authentication failed."),
    OSError("refused"),
])
def test_any_other_failure_is_unchanged(exc):
    assert backends._handshake_failure(exc, "h", 22) is exc
