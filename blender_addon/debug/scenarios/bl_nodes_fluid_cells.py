# File: scenarios/bl_nodes_fluid_cells.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Fluid Simulator whose Max Cells does not hold its cell size solves with
# larger cells, where a small emitter can blow nothing.
#
#   A. apply_says_so: the Apply reply and the node carry the sidebar's warning.
#   B. cells_across_counts_the_cells_used: the emitter's width is counted in
#      those cells, not in cell_size.
#   C. a_grid_that_fits_says_nothing.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_apply_says_so", "B_cells_across_counts_the_cells_used",
           "C_a_grid_that_fits_says_nothing")

_DRIVER_BODY = r"""
try:
    sheets(1)
    bpy.ops.mesh.primitive_cube_add(size=0.2, location=(0.0, 0.0, -1.0))
    bpy.context.object.name = "Fan"

    must("create_node_graph", name="Air", graph={"nodes": [
        {"id": "Sheet", "type": "objects", "values": {"names": "Cloth0"}},
        {"id": "Fabric", "type": "material", "values": {"fluid_sim": "Fluid"}},
        {"id": "Cloth", "type": "group"},
        {"id": "FanObj", "type": "objects", "values": {"names": "Fan"}},
        {"id": "Blow", "type": "fluid_emitter", "values": {"aim": "OBJECT", "speed": 2.0}},
        {"id": "Sim", "type": "fluid_sim",
         "values": {"cell_from": "VALUE", "cell_size": 0.01, "max_cells": 4096}},
        {"id": "Setup", "type": "output"}],
        "links": [["Sheet.objects", "Cloth.objects"], ["Fabric.material", "Cloth.material"],
                  ["Cloth.group", "Setup.groups"], ["FanObj.objects", "Blow.objects"],
                  ["Blow.emitter", "Sim.emitters"], ["Sim.scene", "Setup.scene"]]})
    applied = must("apply_node_graph", name="Air")
    said = [w for w in applied["warnings"] if w["node"] == "Sim"]
    record("A_apply_says_so", len(said) == 1 and "Max Cells" in said[0]["message"],
           {"warnings": applied["warnings"]})

    grid = must("get_fluid_grid", name="Fluid")
    across = must("list_fluid_sims")["fluid_sims"][0]["emitters"][0]["cells_across"]
    record("B_cells_across_counts_the_cells_used",
           grid["cell_size"] > 0.01 and abs(across - 0.2 / grid["cell_size"]) < 1e-3,
           {"cell": grid["cell_size"], "across": across})

    must("edit_node_graph", name="Air", edits=[
        {"op": "set", "id": "Sim", "values": {"cell_size": 0.1, "max_cells": 2000000}}])
    applied = must("apply_node_graph", name="Air")
    record("C_a_grid_that_fits_says_nothing",
           not [w for w in applied["warnings"] if w["node"] == "Sim"], {"warnings": applied["warnings"]})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
