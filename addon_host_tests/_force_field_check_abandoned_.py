# File: addon_host_tests/_force_field_check_abandoned_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Compile and Check whose thread never gets its channel (the host is gone)
# left `running` set for the rest of the session: every later check was
# refused. `abandon_check` ends it, and the late answer of the abandoned
# thread is dropped instead of being read as the next check's.

from __future__ import annotations

import threading

import pytest

from conftest import load_addon_module


@pytest.fixture()
def ff():
    mod = load_addon_module("core.force_field")
    before = dict(mod._check_state)
    yield mod
    with mod._check_lock:
        mod._check_state.clear()
        mod._check_state.update(before)


def test_abandoning_a_stuck_check_lets_the_next_one_start(ff):
    gate = threading.Event()

    def stuck_channel():
        gate.wait(10)
        raise RuntimeError("late")

    ff.request_check(stuck_channel, "x = 1", "first")
    assert ff.check_state()["running"]
    with pytest.raises(RuntimeError, match="still running"):
        ff.request_check(stuck_channel, "x = 2", "second")
    ff.abandon_check("the connection was closed")
    state = ff.check_state()
    assert not state["running"] and not state["result"]["ok"]
    assert "closed" in state["result"]["error"]
    # The next check starts, and the abandoned thread's late failure does
    # not overwrite it.
    second_gate = threading.Event()

    def second_channel():
        second_gate.wait(10)
        raise RuntimeError("second")

    ff.request_check(second_channel, "x = 3", "third")
    gate.set()
    for t in threading.enumerate():
        if t.name == "ppf-force-field-check" and t.is_alive():
            t.join(0.3)
    assert ff.check_state()["running"] and ff.check_state()["text"] == "third"
    second_gate.set()


def test_abandoning_with_no_check_changes_nothing(ff):
    ff.abandon_check("x")
    before = ff.check_state()
    assert not before["running"]
    assert ff.check_state() == before


def test_a_script_too_long_for_the_json_line_is_refused_by_name(ff):
    # Escaped, a non-ASCII character is six bytes: 12000 of them pass 64 KiB.
    source = "# " + "あ" * 12000
    with pytest.raises(RuntimeError, match="too long to check"):
        ff.request_check(lambda: None, source, "long")
    assert not ff.check_state()["running"]


def test_the_line_limit_is_the_servers():
    import os
    import re

    wire = open(os.path.join(os.path.dirname(__file__), "..", "crates",
                             "ppf-cts-server", "src", "wire", "mod.rs")).read()
    want = re.search(r"const MAX_JSON_LINE_BYTES: usize = (\d+) \* 1024;", wire)
    assert want, "the server's JSON line limit moved"
    assert load_addon_module("core.force_field").JSON_LINE_LIMIT == int(want.group(1)) * 1024
