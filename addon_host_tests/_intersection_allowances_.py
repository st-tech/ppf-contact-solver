# File: addon_host_tests/_intersection_allowances_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The pure rules of `models/intersection_allowances.py`: which checkboxes a
# SAND group is never offered, when a stored value is refused as turning one
# on, and which allowance is fixed on. Each has its refuse and accept side.

from __future__ import annotations

from types import SimpleNamespace as NS

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def ia():
    return load_addon_module("models.intersection_allowances")


def _group(kind, **switches):
    return NS(object_type=kind, allow_existing_intersection=False,
              allow_rest_proximity=False, other=False, **switches)


@pytest.mark.parametrize("name", ["allow_existing_intersection",
                                  "allow_rest_proximity"])
def test_a_sand_group_is_refused_a_true_value_for_an_unoffered_switch(ia, name):
    sand = _group("SAND")
    for value in (True, 1):
        assert ia.unoffered_switch_refuses_value(sand, name, value), value


@pytest.mark.parametrize("name", ["allow_existing_intersection",
                                  "allow_rest_proximity"])
def test_turning_an_unoffered_switch_off_is_never_refused(ia, name):
    sand = _group("SAND")
    for value in (False, 0, None, 2, -1, 1.0, "1", "true", 0.0, [], [True]):
        assert not ia.unoffered_switch_refuses_value(sand, name, value), value


def test_only_sand_and_only_the_two_switches_are_refused(ia):
    for kind in ("SOLID", "SHELL", "ROD", "STATIC"):
        assert not ia.unoffered_switch_refuses_value(
            _group(kind), "allow_existing_intersection", True), kind
        assert not ia.unoffered_switch_refuses_value(
            _group(kind), "allow_rest_proximity", 1), kind
    assert not ia.unoffered_switch_refuses_value(_group("SAND"), "other", True)
    assert not ia.unoffered_switch_refuses_value(_group("SAND"), "", True)


def test_a_switch_held_on_by_a_sand_group_is_stuck_on_and_nothing_else(ia):
    sand = _group("SAND")
    assert not ia.unoffered_switch_stuck_on(sand, "allow_existing_intersection")
    sand.allow_existing_intersection = True
    assert ia.unoffered_switch_stuck_on(sand, "allow_existing_intersection")
    assert not ia.unoffered_switch_stuck_on(sand, "allow_rest_proximity")
    sand.allow_rest_proximity = True
    assert ia.unoffered_switch_stuck_on(sand, "allow_rest_proximity")
    sand.other = True
    assert not ia.unoffered_switch_stuck_on(sand, "other")
    solid = _group("SOLID")
    solid.allow_existing_intersection = True
    assert not ia.unoffered_switch_stuck_on(solid, "allow_existing_intersection")


def test_existing_intersections_are_offered_on_every_type_but_sand(ia):
    for kind in ("SOLID", "SHELL", "ROD", "STATIC"):
        assert ia.allowance_offered(_group(kind), ia.EXISTING_ALLOWANCE), kind
    assert not ia.allowance_offered(_group("SAND"), ia.EXISTING_ALLOWANCE)
    assert ia.allowance_offered(_group("SAND"), ia.SELF_ALLOWANCE)


def test_self_intersections_are_fixed_on_for_a_static_group_only(ia):
    assert ia.allowance_fixed_on(_group("STATIC"), ia.SELF_ALLOWANCE)
    assert not ia.allowance_fixed_on(_group("STATIC"), ia.EXISTING_ALLOWANCE)
    for kind in ("SOLID", "SHELL", "ROD", "SAND"):
        assert not ia.allowance_fixed_on(_group(kind), ia.SELF_ALLOWANCE), kind
