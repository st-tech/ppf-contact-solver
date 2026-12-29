# File: _refused_connect_keeps_the_error_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An MCP connect tool writes the connection Type before it presses Connect, and
# writing the Type drops the standing error. A refused press restored the Type
# and lost the error, so get_connection_info no longer said why the last
# connection failed.

import pytest

from conftest import load_addon_module

# Loaded by the fixture, not at collection: the tool handlers bring in the whole
# MCP package, and imported while pytest collects they are bound to this file's
# ``bpy`` stub for every test that runs before this one.


@pytest.fixture(autouse=True)
def _modules():
    global F, S, E, H
    F = load_addon_module("core.facade")
    S = load_addon_module("core.state")
    E = load_addon_module("core.engine")
    H = load_addon_module("mcp.handlers.connection")


class _Props:
    """Writing the Type runs the property's update, as Blender's does."""

    def __init__(self, com):
        object.__setattr__(self, "_com", com)
        object.__setattr__(self, "server_type", "DOCKER")

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)
        self._com.connection_type_changed()


def _facade(monkeypatch):
    engine = E.Engine()
    engine._state = S.AppState(error="the last connection failed")
    com = F.CommunicatorFacade(engine, None)
    monkeypatch.setattr(H, "com", com)
    return engine, com


def _drain(engine):
    class Runner:
        def execute(self, effect):
            raise AssertionError(effect)

    engine.tick(Runner())


def test_a_refused_connect_keeps_the_error(monkeypatch):
    engine, com = _facade(monkeypatch)
    props = _Props(com)
    with pytest.raises(H.MCPError):
        with H._settings_kept_unless_started(props, ("server_type",)):
            props.server_type = "CUSTOM"
            raise H.MCPError("refused")
    _drain(engine)
    assert props.server_type == "DOCKER"
    assert engine.state.error == "the last connection failed"


def test_a_type_picked_by_hand_still_drops_it(monkeypatch):
    engine, com = _facade(monkeypatch)
    _Props(com).server_type = "CUSTOM"
    _drain(engine)
    assert engine.state.error == ""
