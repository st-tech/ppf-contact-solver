# File: _ssh_failed_connect_closes_the_client_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A client whose connect raised holds a socket and a transport thread, so it is
# closed on the failure path (a jump hop, or the target), and a target whose
# close raises still closes the jump clients.

import pytest

from conftest import load_addon_module

backends = load_addon_module("core.backends")


class Client:
    made = []

    def __init__(self, fail=True, close_raises=False):
        self.closed = False
        self.fail = fail
        self.close_raises = close_raises
        Client.made.append(self)

    def set_missing_host_key_policy(self, policy):
        pass

    def connect(self, **kw):
        if self.fail:
            raise OSError("refused")

    def close(self):
        self.closed = True
        if self.close_raises:
            raise RuntimeError("close failed")


class Paramiko:
    SSHClient = Client
    AutoAddPolicy = staticmethod(lambda: None)


def test_a_hop_whose_connect_raises_is_closed():
    Client.made.clear()
    with pytest.raises(Exception, match="Jump host h:22 failed"):
        backends._open_jump_chain(Paramiko, [{"host": "h"}], "t", 22, 30)
    assert [c.closed for c in Client.made] == [True]


def test_the_jump_clients_close_though_the_target_close_raises():
    jump = Client(fail=False)
    target = Client(fail=False, close_raises=True)
    backend = backends.SSHBackend(instance=target, directory="/p", port=1,
                                  container="", jump_clients=[jump])
    with pytest.raises(RuntimeError):
        backend.disconnect()
    assert jump.closed and target.closed
