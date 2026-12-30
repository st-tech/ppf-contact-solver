# File: addon_host_tests/_fetch_watchdog_counts_arriving_bytes_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The fetch watchdog fails a fetch whose progress has stood still. The bar
# moves only with the frame files, so a map or a Fluid Simulator file that
# took longer than the watchdog's wait over a slow link failed a Fetch All
# whose bytes were still arriving.

import ast
import sys
import types

import pytest

from conftest import ADDON_ROOT, load_addon_module


@pytest.fixture(scope="module")
def mods():
    state = load_addon_module("core.state")
    facade = load_addon_module("core.facade")
    return state, facade


def _watch(mods, monkeypatch, chunks_arrive: bool) -> list:
    """Run a download of 100 s through the runner, the watchdog looking every
    10 s, and return what it dispatched."""
    state, facade = mods
    client = types.ModuleType(facade.__package__ + ".client")
    client.waiting_for_scene = False
    monkeypatch.setitem(sys.modules, client.__name__, client)
    monkeypatch.setattr(sys.modules[facade.__package__], "client", client, raising=False)

    clock = [1000.0]
    monkeypatch.setattr("time.monotonic", lambda: clock[0])
    sent = []
    engine = types.SimpleNamespace(
        state=state.AppState(activity=state.Activity.FETCHING, fetch_id=1),
        dispatch=sent.append)
    monkeypatch.setattr(facade, "engine", engine)
    facade._watchdog_reset()

    def receive_data(path, project, *, progress_cb=None, **_kwargs):
        for i in range(10):
            clock[0] += 10.0
            if chunks_arrive and progress_cb:
                progress_cb((i + 1) / 10, "")
            facade._watchdog_check()
        return b""

    runner = facade.runner
    monkeypatch.setattr(runner, "_backend", types.SimpleNamespace(receive_data=receive_data))
    monkeypatch.setattr(runner, "_project_name", "p")
    facade._watchdog_check()
    runner._receive_fetch("/r/session/map.pickle")
    facade._watchdog_reset()
    return sent


def test_a_download_whose_bytes_arrive_is_not_stalled(mods, monkeypatch):
    assert _watch(mods, monkeypatch, chunks_arrive=True) == []


def test_a_download_with_nothing_arriving_is_failed(mods, monkeypatch):
    sent = _watch(mods, monkeypatch, chunks_arrive=False)
    assert sent and all(type(e).__name__ == "FetchFailed" for e in sent)


def test_every_download_of_a_fetch_counts_its_bytes():
    tree = ast.parse((ADDON_ROOT / "core" / "effect_runner.py").read_text(encoding="utf-8"))
    callers = {
        fn.name
        for fn in ast.walk(tree) if isinstance(fn, ast.FunctionDef)
        for node in ast.walk(fn)
        if isinstance(node, ast.Attribute) and node.attr == "receive_data"
    }
    assert callers == {"_receive_fetch", "_do_receive_data"}
