# File: addon_host_tests/_kill_report_inspection_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# kill_local_server looks at the port again after it signals the listener. A
# look that FAILED (lsof gone, a timeout) used to read as "nobody is left", so
# a kill that could not tell was reported as a clean one. It is now a report
# that could not check, with the reason, which Stop Server shows as an error.

import os
import signal
import subprocess
import sys
import types

import pytest

from conftest import load_addon_module

SK = load_addon_module("core.server_kill")


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal path")
def test_a_failed_look_after_the_kill_is_not_a_clean_kill(monkeypatch):
    calls = []

    def listeners(port):
        calls.append(port)
        if len(calls) == 1:
            return [4242]
        raise OSError("lsof: not found")

    monkeypatch.setattr(SK, "find_local_listener_pids", listeners)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    report = SK.kill_local_server(9)
    assert not report.checked
    assert "lsof: not found" in report.error
    assert report.killed == (4242,)
    assert not report.nothing_found


@pytest.mark.skipif(os.name == "nt", reason="POSIX signal path")
def test_a_kill_that_can_look_and_finds_nobody_is_clean(monkeypatch):
    calls = []

    def listeners(port):
        calls.append(port)
        return [4242] if len(calls) == 1 else []

    monkeypatch.setattr(SK, "find_local_listener_pids", listeners)
    monkeypatch.setattr(os, "kill", lambda pid, sig: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    report = SK.kill_local_server(9)
    assert report.checked and not report.error and not report.survivors
    assert report.killed == (4242,)


def test_a_windows_kill_that_fails_is_reported_not_raised(monkeypatch):
    def refused(pid):
        raise OSError("[WinError 5] Access is denied.")

    monkeypatch.setattr(SK, "os", types.SimpleNamespace(name="nt"))
    monkeypatch.setattr(SK, "_windows_kill_tree", refused)
    monkeypatch.setattr(SK, "find_local_listener_pids", lambda port: [4242])
    report = SK.kill_local_server(9)
    assert "kill pid 4242" in report.error
    assert report.survivors == (4242,)


@pytest.mark.skipif(os.name != "nt", reason="Windows process calls")
def test_a_windows_kill_ends_the_process_and_what_it_started():
    """The listener's solver child goes with it, without a taskkill."""
    parent = subprocess.Popen(
        [sys.executable, "-c",
         "import subprocess, sys, time\n"
         "c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
         "print(c.pid, flush=True); time.sleep(60)"],
        stdout=subprocess.PIPE, encoding="utf-8")
    try:
        child = int(parent.stdout.readline())
        assert child in SK._windows_process_tree(parent.pid)
        assert SK._windows_kill_tree(parent.pid) == []
        assert parent.wait(timeout=5) == 1
        assert SK._windows_creation_time(child) is None or child not in _running()
    finally:
        parent.kill()
        parent.stdout.close()


def _running():
    out = subprocess.run(["tasklist", "/NH", "/FO", "CSV"], capture_output=True,
                         encoding="oem", errors="replace", check=True).stdout
    return {int(row.split('","')[1]) for row in out.splitlines() if '","' in row}
