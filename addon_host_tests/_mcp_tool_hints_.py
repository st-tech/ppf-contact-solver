# File: addon_host_tests/_mcp_tool_hints_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a client reads of a tool's argument schema and hints, on a plain
# interpreter: an optional argument whose default is None advertises no
# "default" (null would fail the property's own type), every default
# validates against its property, and the proven hint table names only hints
# the protocol defines. The rig holds the same against the live list
# (bl_mcp_schema_conformance U) and proves each hint on Blender
# (bl_mcp_accepted_effects).

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def decorators():
    return load_addon_module("mcp.decorators")


def sample(a: int | None = None, b: int = 3, c: list[int] | None = None, d: str = "x"):
    """A tool.

    Args:
        a: first
        b: second
        c: third
        d: fourth
    """


def test_a_none_default_is_not_advertised(decorators):
    schema = decorators.generate_tool_schema(
        sample, "A tool.", decorators.parse_docstring(sample)["parameters"])
    props = schema["inputSchema"]["properties"]
    assert "default" not in props["a"] and "default" not in props["c"]
    assert props["b"]["default"] == 3 and props["d"]["default"] == "x"
    assert "required" not in schema["inputSchema"]


def test_every_advertised_default_validates(decorators):
    jsonschema = pytest.importorskip("jsonschema")
    schema = decorators.generate_tool_schema(
        sample, "A tool.", decorators.parse_docstring(sample)["parameters"])
    for name, prop in schema["inputSchema"]["properties"].items():
        if "default" in prop:
            own = {k: v for k, v in prop.items() if k != "default"}
            jsonschema.validate(prop["default"], own)


def test_proven_hints_are_protocol_hints(decorators):
    allowed = {"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"}
    for name, hints in decorators.PROVEN_ANNOTATIONS.items():
        assert set(hints) <= allowed, name
        assert all(isinstance(v, bool) for v in hints.values()), name
        # A read-only tool is never destructive, and the families own their names.
        assert not (hints.get("readOnlyHint") and hints.get("destructiveHint")), name
        assert not name.startswith(("get_", "list_", "remove_", "delete_", "clear_")), name
        assert decorators.derive_annotations(name) == hints
