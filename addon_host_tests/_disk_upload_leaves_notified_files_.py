# File: _disk_upload_leaves_notified_files_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A direct-disk upload stages its files, then sends the server a notice.
# Once the server has the notice whole the staged files are the server's: it
# puts them in place as the upload lands and removes them as it refuses it.
# The add-on removed them as well, so its removal raced the server's (the
# server's refusal was replaced by the file not being found), and a notice
# whose answer timed out while the server still committed had its files
# removed under the commit, the upload lost. A notice that never went out
# still leaves nothing staged.

from __future__ import annotations

import os

import pytest

from conftest import load_addon_module


class _Taken:
    """A channel the server read the notice from, answering ``reply`` (or
    timing out)."""

    def __init__(self, reply):
        self.reply = reply

    def settimeout(self, _t):
        pass

    def sendall(self, _b):
        pass

    def send(self, b):
        return len(b)

    def recv(self, _n):
        if self.reply is None:
            raise TimeoutError("timed out")
        out, self.reply = self.reply, b""
        return out

    def close(self):
        pass


def _staged(root: str, backends) -> list[str]:
    staging = os.path.join(os.path.dirname(root), backends.UPLOAD_STAGING_DIR)
    return sorted(n for d in (root, staging) if os.path.isdir(d)
                  for n in os.listdir(d) if ".staged." in n)


@pytest.fixture
def project(tmp_path):
    root = tmp_path / "proj"
    root.mkdir()
    return str(root)


@pytest.mark.parametrize("reply, error", [
    (None, "timed out"),
    (b'{"error": "busy with project rig-other"}\n', "busy with project rig-other"),
])
def test_a_notice_the_server_has_leaves_its_files_to_the_server(project, reply, error):
    backends = load_addon_module("core.backends")
    with pytest.raises(Exception) as raised:
        backends._upload_atomic_via_disk(
            lambda: _Taken(reply), project, b"D", b"P", "proj", None, None, "x", "y")
    assert str(raised.value) == error
    assert len(_staged(project, backends)) == 2


def test_a_notice_never_sent_leaves_nothing_staged(project):
    backends = load_addon_module("core.backends")

    def refused():
        raise RuntimeError("refused")

    with pytest.raises(RuntimeError):
        backends._upload_atomic_via_disk(
            refused, project, b"D", b"P", "proj", None, None, "x", "y")
    assert _staged(project, backends) == []
