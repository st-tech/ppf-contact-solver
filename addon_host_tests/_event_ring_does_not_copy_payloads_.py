# File: _event_ring_does_not_copy_payloads_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every dispatch put the repr of its event in the recent-events ring, cut to
# 200 characters only after the whole repr was built: a Transfer's event holds
# the scene and parameters, and a receive's the bytes it brought, so the call
# took about a second per 100 MB on the dispatching thread.

import time

from conftest import load_addon_module

engine_mod = load_addon_module("core.engine")
E = load_addon_module("core.events")


def test_the_summary_of_an_event_does_not_walk_its_payload():
    big = b"x" * (200 * 1024 * 1024)
    ev = E.ReceiveDataComplete(data=big) if hasattr(E, "ReceiveDataComplete") else None
    assert ev is not None
    t0 = time.monotonic()
    text = engine_mod._brief(ev)
    assert time.monotonic() - t0 < 0.5
    assert "bytes" in text and len(text) <= 200


def test_the_summary_names_the_event_and_its_small_fields():
    text = engine_mod._brief(E.AbortRequested())
    assert text.startswith("AbortRequested(")
