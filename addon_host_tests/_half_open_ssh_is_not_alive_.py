# File: _half_open_ssh_is_not_alive_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A host that vanished without closing the connection leaves paramiko's
# transport "active" for many minutes, so the add-on stayed connected to it.
# Liveness is asked of the host.

from conftest import load_addon_module

backends = load_addon_module("core.backends")


class Channel:
    def close(self):
        pass


class Refused(Exception):
    code = 1


class Transport:
    def __init__(self, answer):
        self.answer = answer

    def is_active(self):
        return True

    def open_session(self, timeout):
        assert timeout
        if self.answer is not None:
            raise self.answer
        return Channel()


class Client:
    def __init__(self, answer=None):
        self.transport = Transport(answer)

    def get_transport(self):
        return self.transport


def alive(answer=None):
    return backends.SSHBackend(
        instance=Client(answer), directory="/p", port=1, container="",
        jump_clients=[]).is_alive()


def test_a_host_that_answers_is_alive():
    assert alive()
    assert alive(Refused("no more sessions"))


def test_a_host_that_does_not_answer_is_not():
    assert not alive(RuntimeError("Timeout opening channel."))
    assert not alive(EOFError())
