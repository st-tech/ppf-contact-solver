# File: addon_host_tests/_overtaken_answers_are_not_kept_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A worker job a disconnect overtook still returns. Its report is dropped, and
# what it read must not be kept either: a download kept that way was read by
# the next connection's operator as its own file when its own download failed.

import ast
import types

import pytest

from conftest import ADDON_ROOT, load_addon_module


@pytest.fixture(scope="module")
def facade():
    return load_addon_module("core.facade")


@pytest.mark.parametrize("overtaken", [False, True])
def test_a_download_is_kept_only_for_its_own_connection(facade, monkeypatch, overtaken):
    runner = facade.runner

    def receive_data(path, project, **_kwargs):
        if overtaken:
            runner._next_connection()
        return b"file"

    monkeypatch.setattr(runner, "_backend", types.SimpleNamespace(receive_data=receive_data))
    monkeypatch.setattr(runner, "_project_name", "p")
    monkeypatch.setattr(runner, "_received_data", None)
    monkeypatch.setattr(runner, "_engine", types.SimpleNamespace(dispatch=lambda event: None))
    monkeypatch.setattr(runner._running_job, "gen", runner._conn_gen, raising=False)
    runner._do_receive_data("/r/file", 1)
    assert runner.received_data == (None if overtaken else b"file")


def test_every_held_answer_is_stored_under_its_connection():
    """A job that keeps an answer for a later reader tests its connection."""
    tree = ast.parse((ADDON_ROOT / "core" / "effect_runner.py").read_text(encoding="utf-8"))
    stores = {}
    for fn in ast.walk(tree):
        if not (isinstance(fn, ast.FunctionDef) and fn.name.startswith("_do_")
                and fn.name != "_do_disconnect"):
            continue
        attrs = [n for n in ast.walk(fn) if isinstance(n, ast.Attribute)]
        for n in attrs:
            if (isinstance(n.ctx, ast.Store)
                    and n.attr in ("_received_data", "_exec_output", "last_kill_report")):
                stores[fn.name] = any(a.attr == "_conn_gen" for a in attrs)
    assert {"_do_receive_data", "_do_exec"} <= set(stores)
    assert all(stores.values()), stores
