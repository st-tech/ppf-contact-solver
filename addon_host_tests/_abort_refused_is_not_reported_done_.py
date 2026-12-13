# File: _abort_refused_is_not_reported_done_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An Abort the state machine turns down (an event queued ahead of the click
# left nothing in flight) was reported done: the facade returned nothing, and
# the operator and the scripting service finished with no message. It says so
# now, as Terminate and Save and Quit do.

import pytest

from conftest import load_addon_module

FACADE = load_addon_module("core.facade")
SERVICES = load_addon_module("core.services")


def test_an_abort_with_nothing_in_flight_is_refused():
    assert FACADE.communicator.abort() is False


def test_the_scripting_service_raises_for_a_refused_abort(monkeypatch):
    monkeypatch.setattr(SERVICES.com, "abort", lambda: False)
    with pytest.raises(RuntimeError, match="not taken up"):
        SERVICES.abort()
