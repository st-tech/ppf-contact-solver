# File: addon_host_tests/_fluid_sim_payload_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The parts of the fluid simulator's payload that read no Blender data
# (blender_addon/core/fluid_sim.py and models/fluid_sims.py): which meshes
# enclose a volume and which way they face, and the names of the simulators.
# What reads a scene is held by the rig's bl_fluid_sim_panel.
#
#   python -m pytest addon_host_tests/_fluid_sim_payload_.py

from __future__ import annotations

import types

import numpy as np
import pytest

from conftest import load_addon_module

CORNERS = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], np.float32)
# Outward triangles of the unit cube over CORNERS (index 4x + 2y + z).
CUBE = np.array([
    [0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
    [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.uint32)


@pytest.fixture(scope="module")
def core():
    return load_addon_module("core.fluid_sim")


@pytest.fixture(scope="module")
def model():
    return load_addon_module("models.fluid_sims")


def test_a_closed_mesh_is_taken_with_its_volume(core):
    assert core.surface_refusal(CORNERS, CUBE) == ""
    assert core.signed_volume(CORNERS, CUBE) == pytest.approx(1.0)
    assert core.signed_volume(CORNERS, CUBE[:, ::-1]) == pytest.approx(-1.0)
    # Far from the origin, single precision keeps the size of the volume.
    assert core.signed_volume(CORNERS + 1000.0, CUBE) == pytest.approx(1.0)


def test_two_closed_parts_are_taken(core):
    vert = np.concatenate([CORNERS, CORNERS + 3.0])
    assert core.surface_refusal(vert, np.concatenate([CUBE, CUBE + 8])) == ""


@pytest.mark.parametrize("face, said", [
    (CUBE[:0], "no faces"),
    (CUBE[1:], "not closed"),
    (np.concatenate([CUBE, CUBE[:1]]), "not closed"),
    (np.concatenate([CUBE[:1, ::-1], CUBE[1:]]), "same way"),
])
def test_other_meshes_are_refused_by_what_is_wrong(core, face, said):
    assert said in core.surface_refusal(CORNERS, face)


def test_a_cube_of_loose_faces_is_not_closed(core):
    loose = CORNERS[CUBE.reshape(-1)]
    assert "not closed" in core.surface_refusal(loose, np.arange(36, dtype=np.uint32).reshape(-1, 3))


def test_names_are_numbered_until_free(model):
    assert model.unique_name("Fluid", set()) == "Fluid"
    assert model.unique_name("Fluid", {"Fluid", "Fluid 2"}) == "Fluid 3"


def test_a_profile_is_refused_for_a_blank_or_a_repeated_name(model):
    assert model.profile_refusals([{"name": "A"}, {"name": "B"}]) == []
    said = model.profile_refusals([{"name": "A"}, {"name": "A"}, {"cell_size": 1.0}])
    assert len(said) == 2 and "'A'" in said[0] and "blank" in said[1]


def test_every_group_but_sand_takes_part(model):
    group = types.SimpleNamespace(object_type="SAND")
    assert model.influence_refuses_value(group, "fluid_sim", "Air")
    assert not model.influence_refuses_value(group, "fluid_sim", "")
    for kind in ("SHELL", "SOLID", "PDRD", "STATIC", "ROD"):
        group.object_type = kind
        assert not model.influence_refuses_value(group, "fluid_sim", "Air")


def test_a_rod_stands_for_the_strands_that_weigh_the_same(model):
    assert model.strands_of(6.5e-6, 8.0e-5) == 1
    assert model.strands_of(1.0e-9, 8.0e-5) == 1
    assert model.strands_of(0.1, 8.0e-5) == 15303
    assert model.strands_of(0.1, 0.01) == 1
