# File: addon_host_tests/_receive_copies_each_byte_once_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""Receiving a file over the socket copies what has arrived once, not once per
chunk.

`core.protocol.socket_data_receive` appended every chunk to one `bytes` object,
which copies all that arrived before it: a frame of 96 MB took 40 s to receive
and held the interpreter lock for each copy. The chunks are joined once now.

The copies are counted rather than timed: a chunk here is a `bytes` subclass
that notes every append made onto what had already arrived.
"""

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def protocol():
    return load_addon_module("core.protocol")


class _Appends:
    copied = 0


class _Chunk(bytes):
    def __radd__(self, arrived):
        _Appends.copied += len(arrived)
        return bytes(arrived) + bytes(self)


class _Sock:
    def __init__(self, payload, chunk):
        header = b'{"size": %d}\n' % len(payload)
        self._replies = [header + payload[:3]]
        self._replies += [
            _Chunk(payload[i:i + chunk]) for i in range(3, len(payload), chunk)
        ]

    def sendall(self, data):
        pass

    def send(self, data):
        return len(data)

    def recv(self, size):
        return self._replies.pop(0) if self._replies else b""


class _Bps:
    def add_sample(self, total):
        pass

    def get_bytes_per_second(self):
        return 0.0


@pytest.mark.parametrize("size", [0, 3, 4, 40_000, 400_000])
def test_received_bytes_are_not_copied_per_chunk(protocol, size):
    payload = bytes(i % 251 for i in range(size))
    _Appends.copied = 0
    seen = []
    data = protocol.socket_data_receive(
        _Sock(payload, 1000), {}, 1000,
        lambda progress, traffic: seen.append(progress), None, _Bps())
    assert data == payload and type(data) is bytes
    assert _Appends.copied <= size
    if size > 1000:
        assert seen[-1] == 1.0
