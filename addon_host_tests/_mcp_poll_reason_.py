# File: addon_host_tests/_mcp_poll_reason_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# ``decorators._poll_reason``: the reason a tool's refusal carries when the
# operator it pressed turned the call down at its poll. bpy.ops words that as
# "Operator bpy.ops.<module>.<name>.poll() <reason>", which names an API
# function ahead of the reason the panel shows on the greyed button.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def poll_reason():
    return load_addon_module("mcp.decorators")._poll_reason


@pytest.mark.parametrize("exc, reason", [
    (RuntimeError("Operator bpy.ops.ppf.bake_all.poll() A bake is running"),
     "A bake is running"),
    (RuntimeError("Operator bpy.ops.ppf.bake_all.poll()   padded  \n"), "padded"),
    # A reason that itself holds the marker is cut at the first one only.
    (RuntimeError("Operator bpy.ops.a.b.poll() see x.poll() for why"), "see x.poll() for why"),
    # Blender's text when the poll set no message: no reason to give.
    (RuntimeError("Operator bpy.ops.ppf.bake_all.poll() failed, context is incorrect"), ""),
    (RuntimeError("Operator bpy.ops.ppf.bake_all.poll() failed, context is incorrect: x"), ""),
    # Nothing after the marker.
    (RuntimeError("Operator bpy.ops.ppf.bake_all.poll() "), ""),
    (RuntimeError("Operator bpy.ops.ppf.bake_all.poll()"), ""),
    # Not a poll refusal: another runtime error, another operator text.
    (RuntimeError("Operator bpy.ops.ppf.bake_all.execute() went wrong"), ""),
    (RuntimeError("bake failed: Operator bpy.ops.a.b.poll() reason"), ""),
    (RuntimeError("something else entirely"), ""),
    # Only Blender's RuntimeError carries it.
    (ValueError("Operator bpy.ops.a.b.poll() A bake is running"), ""),
    (KeyError("Operator bpy.ops.a.b.poll() A bake is running"), ""),
])
def test_poll_reason_reads_only_a_polls_own_words(poll_reason, exc, reason):
    assert poll_reason(exc) == reason
