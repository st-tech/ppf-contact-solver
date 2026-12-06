# File: addon_host_tests/_no_fallback_stitch_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A damaged stored record or a malformed server answer is an explicit error
# with its cause, never a default (owner rule 2026-12-05):
#   * a server answer whose other_solvers count is not a non-negative integer
#     is a protocol error settled as the exchange failing (the error names the
#     field), where it used to read as zero solvers;
#   * a material map on a property with no readable minimum.

from __future__ import annotations

import types

import pytest

from conftest import load_addon_module


def _poll(mods, **answer):
    state_mod, events, transitions, protocol = mods
    state = state_mod.AppState(
        phase=state_mod.Phase.ONLINE, server=state_mod.Server.RUNNING,
    )
    response = {
        "protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "",
        "status": "READY", **answer,
    }
    return transitions.transition(state, events.ServerPolled(response=response))


@pytest.fixture(scope="module")
def mods():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.protocol"))


def test_malformed_other_solvers_is_a_protocol_error(mods):
    state, effects = _poll(mods, other_solvers=2)
    assert state.version_ok and state.other_solvers == 2
    state, effects = _poll(mods)
    assert state.version_ok and state.other_solvers == 0
    for bad in ("many", -1, 1.5, True, None, [1]):
        state, effects = _poll(mods, other_solvers=bad)
        assert "malformed other_solvers" in state.error, bad
        assert state.other_solvers == 0
        assert any("other_solvers" in e.message for e in effects), bad


def test_material_map_property_without_a_minimum_is_refused():
    mm = load_addon_module("core.encoder.material_maps")
    group = types.SimpleNamespace(
        name="G", bl_rna=types.SimpleNamespace(properties={}),
    )
    with pytest.raises(ValueError, match="no readable minimum"):
        mm._property_floor(group, "young-mod", "young_modulus")
    group.bl_rna.properties["x"] = types.SimpleNamespace(hard_min=2)
    assert mm._property_floor(group, "k", "x") == 2.0
