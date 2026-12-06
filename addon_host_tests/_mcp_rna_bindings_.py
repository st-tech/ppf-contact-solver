# File: addon_host_tests/_mcp_rna_bindings_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The pure half of mcp/rna_bindings.py, on a plain interpreter: how a bound
# argument's schema is derived from the property it carries, and how a value
# past the property's limits is refused before the handler runs. A stand-in
# property object plays the RNA property; the rig's
# bl_mcp_property_coverage holds the same rules against Blender's own RNA.

from __future__ import annotations

import struct
import types

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def bindings():
    return load_addon_module("mcp.rna_bindings")


@pytest.fixture(scope="module")
def decorators():
    return load_addon_module("mcp.decorators")


def _f32(value: float) -> float:
    return struct.unpack("f", struct.pack("f", value))[0]


_FLT_MAX = struct.unpack("f", struct.pack("I", 0x7F7FFFFF))[0]


def _number_prop(identifier, kind="FLOAT", low=-_FLT_MAX, high=_FLT_MAX, length=0,
            default=0.0):
    """A stand-in RNA number property, its bounds stored as Blender stores them."""
    cast = _f32 if kind == "FLOAT" else int
    return types.SimpleNamespace(
        identifier=identifier, type=kind, hard_min=cast(low), hard_max=cast(high),
        array_length=length, default=default, is_enum_flag=False,
    )


def _enum(identifier, items):
    return types.SimpleNamespace(
        identifier=identifier, type="ENUM", is_enum_flag=False,
        enum_items=[types.SimpleNamespace(identifier=i, name=n) for i, n in items],
    )


def test_a_float_limit_is_stated_as_the_decimal_it_was_registered_with(bindings):
    # 0.001 is stored as 0.0010000000474974513; a schema stating that double
    # would refuse the 0.001 a client means.
    for registered in (0.001, 0.02, 1e-05, 0.1, 0.4999, 1000.0, 3.0):
        assert bindings.float32_decimal(_f32(registered)) == registered


def test_a_bounded_number_states_its_minimum_and_maximum(bindings):
    facts = bindings.schema_facts(_number_prop("step_size", low=0.001, high=0.02))
    assert facts == {"minimum": 0.001, "maximum": 0.02}


def test_a_bound_registered_with_none_is_not_stated(bindings):
    assert bindings.schema_facts(_number_prop("speed", low=0.0)) == {"minimum": 0.0}
    assert bindings.schema_facts(_number_prop("delta")) == {}
    unbounded_int = _number_prop("port", kind="INT", low=-(2 ** 31), high=2 ** 31 - 1)
    assert bindings.schema_facts(unbounded_int) == {}


def test_a_vector_states_its_length_and_its_components_limits(bindings):
    facts = bindings.schema_facts(
        _number_prop("preview_resolution", kind="INT", low=2, high=48, length=3))
    assert facts == {"minItems": 3, "maxItems": 3,
                     "items": {"minimum": 2, "maximum": 48}}
    assert bindings.schema_facts(_number_prop("gravity", length=3)) == {
        "minItems": 3, "maxItems": 3}


def test_an_enum_states_only_the_identifiers_its_picker_offers(bindings):
    prop = _enum("shell_model", [("STABLE_NEOHOOKEAN", ""), ("ARAP", "ARAP"),
                                 ("BARAFF_WITKIN", "Baraff-Witkin")])
    assert bindings.schema_facts(prop) == {"enum": ["ARAP", "BARAFF_WITKIN"]}
    # A dynamic enum asked outside a scene has no fixed set to state.
    assert bindings.schema_facts(_enum("profile_selection", [])) == {}


def test_a_value_past_a_limit_is_refused_by_name(bindings):
    prop = _number_prop("friction", low=0.0, high=1.0)
    refusal = bindings.value_refusal(prop, "friction", 2.0)
    assert "friction must be within [0.0, 1.0], got 2.0" in refusal
    assert bindings.value_refusal(prop, "friction", -0.1) is not None
    assert bindings.value_refusal(prop, "friction", 0.5) is None


def test_a_value_written_at_a_float_bound_is_accepted(bindings):
    # The double 0.001 sits below the stored minimum; its single-precision
    # image is the minimum itself, which is what the property compares.
    prop = _number_prop("step_size", low=0.001, high=0.02)
    assert bindings.value_refusal(prop, "step_size", 0.001) is None
    assert bindings.value_refusal(prop, "step_size", 0.02) is None
    assert bindings.value_refusal(prop, "step_size", 0.0009) is not None


def test_an_integer_and_a_vector_are_held_to_their_limits(bindings):
    count = _number_prop("max_console_lines", kind="INT", low=8, high=10000)
    assert "n must be within [8, 10000], got 7" in bindings.value_refusal(count, "n", 7)
    assert bindings.value_refusal(count, "n", 8) is None
    vector = _number_prop("preview_resolution", kind="INT", low=2, high=48, length=3)
    assert bindings.value_refusal(vector, "r", [8, 8, 8]) is None
    assert "within [2, 48]" in bindings.value_refusal(vector, "r", [49, 8, 8])
    one_sided = _number_prop("speed", low=0.0)
    assert "at least 0.0" in bindings.value_refusal(one_sided, "speed", -1.0)


def test_a_value_of_another_type_is_left_to_the_handler(bindings):
    prop = _number_prop("friction", low=0.0, high=1.0)
    assert bindings.value_refusal(prop, "friction", "high") is None
    assert bindings.value_refusal(prop, "friction", True) is None
    assert bindings.value_refusal(_enum("mode", [("A", "A")]), "mode", "B") is None


def _set_things(group_uuid: str, friction: float = None, gravity: list = None,
                levels: int = None):
    """A writer with three bound arguments and one that names a group.

    Args:
        group_uuid: A group
        friction: A friction
        gravity: A gravity
        levels: Levels
    """
    return {"friction": friction}


@pytest.fixture()
def bound_tool(bindings, monkeypatch):
    properties = {
        "friction": _number_prop("friction", low=0.0, high=1.0),
        "gravity_3d": _number_prop("gravity_3d", length=3),
        "levels": _enum("levels", [("LEVEL_1", "1"), ("LEVEL_2", "2")]),
    }
    monkeypatch.setitem(
        bindings.TOOL_PROPERTY_BINDINGS, "_set_things",
        ("FakeState", {"gravity": "gravity_3d", "levels": None}),
    )
    monkeypatch.setattr(
        bindings, "_rna_struct",
        lambda name: types.SimpleNamespace(properties=properties),
    )
    return properties


def test_arguments_bind_by_name_by_rename_and_not_where_translated(bindings, bound_tool):
    bound = bindings.tool_bindings("_set_things", _set_things)
    assert sorted(bound) == ["friction", "gravity"]
    assert bound["gravity"] is bound_tool["gravity_3d"]
    assert bindings.tool_bindings("_not_in_the_table", _set_things) == {}


def test_the_schema_of_a_bound_argument_carries_its_property_limits(bindings, bound_tool):
    schema = {
        "name": "_set_things",
        "inputSchema": {"type": "object", "properties": {
            "group_uuid": {"type": "string"},
            "friction": {"type": "number", "description": "A friction"},
            "gravity": {"type": "array", "items": {"type": "number"}},
            "levels": {"type": "integer"},
        }},
    }
    enriched = bindings.enrich_tool_schema(schema, _set_things)
    arguments = enriched["inputSchema"]["properties"]
    assert arguments["friction"] == {"type": "number", "description": "A friction",
                                     "minimum": 0.0, "maximum": 1.0}
    assert arguments["gravity"] == {"type": "array", "items": {"type": "number"},
                                    "minItems": 3, "maxItems": 3}
    assert arguments["levels"] == {"type": "integer"}
    assert arguments["group_uuid"] == {"type": "string"}
    # The declared schema is left as it was.
    assert schema["inputSchema"]["properties"]["friction"] == {
        "type": "number", "description": "A friction"}


def test_a_call_past_a_limit_is_refused_and_an_omitted_argument_is_not_judged(
        bindings, decorators, bound_tool):
    with pytest.raises(decorators.ValidationError) as refused:
        bindings.check_arguments("_set_things", _set_things,
                                 {"group_uuid": "g", "friction": 1.5})
    assert "friction must be within [0.0, 1.0], got 1.5" in str(refused.value)
    bindings.check_arguments("_set_things", _set_things, {"group_uuid": "g"})
    bindings.check_arguments("_set_things", _set_things, {"friction": None})
    bindings.check_arguments("_not_in_the_table", _set_things, {"friction": 9.0})


def test_the_handler_wrapper_refuses_before_the_handler_runs(
        bindings, decorators, bound_tool):
    ran = []

    def _set_things(group_uuid: str, friction: float = None, gravity: list = None,
                    levels: int = None):
        """A writer.

        Args:
            group_uuid: A group
            friction: A friction
            gravity: A gravity
            levels: Levels
        """
        ran.append(friction)
        return {"friction": friction}

    tool = decorators.mcp_handler(_set_things)
    try:
        refused = tool({"group_uuid": "g", "friction": 3.0})
        assert refused["status"] == "error"
        assert "friction must be within" in refused["message"]
        assert ran == []
        assert tool({"group_uuid": "g", "friction": 0.25}) == {
            "status": "success", "friction": 0.25}
        assert ran == [0.25]
    finally:
        decorators._handler_registry.pop("_set_things", None)
