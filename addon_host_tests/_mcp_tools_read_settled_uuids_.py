# File: addon_host_tests/_mcp_tools_read_settled_uuids_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every MCP tool runs the pass that tells a copied object from its original
# before its handler, so no tool reads or writes through a UUID two objects
# share. Scene > Full Copy fires no depsgraph update, so without this pass a
# tool of the new scene resolved its groups, pins and merge pairs to the other
# scene's objects. The rig's bl_mcp_full_copy_no_update holds it in Blender.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def decorators():
    return load_addon_module("mcp.decorators")


@pytest.fixture(scope="module")
def registry():
    return load_addon_module("core.uuid_registry")


def test_the_pass_runs_before_every_handler(decorators, registry, monkeypatch):
    order = []
    monkeypatch.setattr(registry, "settle_shared_uuids", lambda: order.append("settle"))

    @decorators.mcp_handler
    def _probe_settled(value: int = 0):
        """Record that the handler ran."""
        order.append("handler")
        return {"value": value}

    reply = decorators.get_handler_registry()["_probe_settled"]["func"]({"value": 2})
    assert reply["value"] == 2
    assert order == ["settle", "handler"]


def test_a_refused_argument_still_settled_first(decorators, registry, monkeypatch):
    order = []
    monkeypatch.setattr(registry, "settle_shared_uuids", lambda: order.append("settle"))

    @decorators.mcp_handler
    def _probe_settled_refused(value: int = 0):
        """Never reached: the argument is not an int."""
        order.append("handler")
        return {}

    reply = decorators.get_handler_registry()["_probe_settled_refused"]["func"]({"value": "x"})
    assert reply["status"] == "error"
    assert order == ["settle"]


def test_an_empty_file_settles_to_nothing(registry):
    # No objects, no scenes: the pass leaves nothing and refuses nothing.
    assert registry._split_shared_uuids() == {}
    registry.settle_shared_uuids()
