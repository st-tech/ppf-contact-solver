# File: addon_host_tests/_count_remote_frames_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Fetch All asks the solver host which frames it has. A listing that FAILED (the
# ssh channel, the shell) used to answer 0, and the fetch then completed with
# zero frames as though the run had made none. A failed listing now raises, so
# the fetch reports a failure; an empty listing with status 0 is still "none".

import pytest

from conftest import load_addon_module

ER = load_addon_module("core.effect_runner")


class _Backend:
    backend_type = "SSH"

    def __init__(self, result=None, raises=None):
        self._result, self._raises = result, raises

    def exec_command(self, command, shell=False):
        if self._raises:
            raise self._raises
        return self._result


def _runner(backend):
    runner = ER.EffectRunner.__new__(ER.EffectRunner)
    runner._backend = backend
    runner._project_name = "p"
    return runner


def test_the_highest_frame_is_counted():
    out = ["/r/session/output/vert_0.bin", "/r/session/output/vert_12.bin",
           "/r/session/output/vert_3.bin"]
    backend = _Backend({"exit_code": 0, "stdout": out, "stderr": []})
    assert _runner(backend)._count_remote_frames("/r") == 12


def test_an_empty_listing_with_status_zero_is_no_frames():
    backend = _Backend({"exit_code": 0, "stdout": [], "stderr": []})
    assert _runner(backend)._count_remote_frames("/r") == 0


@pytest.mark.parametrize("code", [255, 1, 2])
def test_a_failed_listing_is_raised_not_read_as_no_frames(code):
    backend = _Backend({"exit_code": code, "stdout": [], "stderr": ["ssh: timed out"]})
    with pytest.raises(RuntimeError, match="timed out"):
        _runner(backend)._count_remote_frames("/r")


def test_a_channel_error_is_raised():
    with pytest.raises(OSError):
        _runner(_Backend(raises=OSError("channel closed")))._count_remote_frames("/r")


def test_the_listing_command_exits_zero_when_nothing_matches():
    rs = load_addon_module("core.remote_shell")
    assert rs.list_frames("/r/out").endswith("|| true")
