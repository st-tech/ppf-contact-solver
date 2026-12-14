# File: _each_blender_has_its_own_display_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The X clipboard belongs to the X server. Reading wm.clipboard waits, with
# no limit, for the process that owns the selection to answer, and a Blender
# answers only between event-loop turns while a scenario driver holds the
# main thread for minutes. Blenders sharing one Xvfb therefore stalled each
# other: in two gates three scenarios (bl_mcp_sequence_fuzz,
# bl_mcp_undo_every_edit, bl_mcp_refusal_in_a_stale_scene) wrote no result
# in a parallel sweep and passed alone. The fix gives every Blender the rig
# launches its own Xvfb when the rig owns the display, and stops it with the
# Blender. These checks run the harness's spawn and shutdown with the
# processes faked, so they need neither Blender nor X.

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

HARNESS = (pathlib.Path(__file__).resolve().parents[1]
           / "blender_addon" / "debug" / "blender_harness.py")


class _FakeProc:
    _next_pid = 5000

    def __init__(self, display=None):
        type(self)._next_pid += 1
        self.pid = type(self)._next_pid
        self.returncode = None
        self.stderr = None
        self._ppf_display = display
        self._ppf_log = ""
        self.stopped = False

    def poll(self):
        return self.returncode

    def wait(self, timeout=None):
        return 0

    def terminate(self):
        self.stopped = True
        self.returncode = 0

    kill = terminate


@pytest.fixture()
def harness(monkeypatch, tmp_path):
    spec = importlib.util.spec_from_file_location("blender_harness_under_test", HARNESS)
    mod = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, mod)
    spec.loader.exec_module(mod)
    servers: list[_FakeProc] = []
    launched: list[dict] = []

    def fake_spawn_xvfb(exe, number, w, h):
        proc = _FakeProc(f":{number}")
        servers.append(proc)
        return proc, ""

    def fake_popen(args, env=None, **kw):
        proc = _FakeProc()
        launched.append(dict(env))
        return proc

    monkeypatch.setattr(mod, "_spawn_xvfb", fake_spawn_xvfb)
    monkeypatch.setattr(mod.shutil, "which", lambda name: "/usr/bin/Xvfb")
    monkeypatch.setattr(mod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(mod, "_kill_tree", lambda proc, timeout: setattr(proc, "returncode", -15))
    monkeypatch.delenv("PPF_BLENDER_HEADLESS", raising=False)
    mod.servers, mod.launched = servers, launched
    mod.tmp = tmp_path
    return mod


def _spec(mod, name):
    ws = mod.tmp / name
    return mod.BlenderSpec(blender_bin="blender", workspace=str(ws), probe_dir=str(ws / "p"),
                           blend_file="", driver_source="pass")


def test_two_blenders_of_a_rig_owned_display_do_not_share_it(harness, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":100")
    monkeypatch.setenv(harness._OWNED_DISPLAY_VAR, ":100")
    a = harness.spawn(_spec(harness, "a"))
    b = harness.spawn(_spec(harness, "b"))
    shown = [env["DISPLAY"] for env in harness.launched]
    assert len(set(shown)) == 2 and ":100" not in shown, shown
    assert len(harness.servers) == 2
    harness.shutdown(a)
    assert harness.servers[0].stopped and not harness.servers[1].stopped
    harness.shutdown(b)
    assert harness.servers[1].stopped


def test_a_blender_that_exited_by_itself_still_releases_its_server(harness, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":100")
    monkeypatch.setenv(harness._OWNED_DISPLAY_VAR, ":100")
    proc = harness.spawn(_spec(harness, "c"))
    proc.returncode = 0  # quit after writing its result
    harness.shutdown(proc)
    assert harness.servers[0].stopped


def test_an_ambient_display_is_left_alone(harness, monkeypatch):
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.delenv(harness._OWNED_DISPLAY_VAR, raising=False)
    proc = harness.spawn(_spec(harness, "d"))
    assert harness.launched[0]["DISPLAY"] == ":0"
    assert harness.servers == []
    harness.shutdown(proc)
