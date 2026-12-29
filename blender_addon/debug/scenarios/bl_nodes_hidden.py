# File: scenarios/bl_nodes_hidden.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A setting the panels hide keeps a value nothing reads, and the tools refuse
# to write it.
#
#   A. the_graph_rebuilds_the_scene: a scene with such values behind scene,
#      Fluid Simulator and Flow View switches is read into a graph that Apply
#      takes after Clear All; Visualize with no force field comes back.
#   B. switching_what_sizes_cells_applies: a Fluid Simulator node can change
#      Cell From once a limit of the other choice was applied.
#   C. a_hidden_value_is_refused_first: Check names a hidden value a node
#      gives, and Apply then writes nothing.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_the_graph_rebuilds_the_scene",
    "B_switching_what_sizes_cells_applies",
    "C_a_hidden_value_is_refused_first",
)

_DRIVER_BODY = r"""
try:
    sheets()

    def state():
        return mod("models.groups").get_addon_data(bpy.context.scene).state

    def read():
        s = state()
        sim = s.fluid_sims[0]
        return [s.use_scene_frame_start, s.use_scene_fps, s.use_scene_gravity, s.real_air, s.auto_save,
                s.precond, s.force_field_visualize, s.flow_view_kind, sim.cell_from]

    must("set_scene_parameters", frame_start=2, frame_rate=61, gravity=[0.0, 0.0, -1.0], real_air=False,
         air_friction=0.4, precond="SCHWARZ", schwarz_levels=2, auto_save=True, auto_save_interval=33)
    must("set_scene_parameters", use_scene_frame_start=True, use_scene_fps=True, use_scene_gravity=True,
         real_air=True, precond="BLOCK_JACOBI", auto_save=False)
    must("set_flow_view_settings", kind="SLICE", quantity="VORTICITY", opacity=0.3, auto_range=False,
         largest_value=3.0)
    must("set_flow_view_settings", kind="STREAMLINES", auto_range=True)
    must("add_fluid_sim", name="Air")
    must("set_fluid_sim", name="Air", cell_size=0.05)
    must("set_fluid_sim", name="Air", cell_from="TRIANGLE", cells_per_edge=3.0)
    must("set_force_field_settings", visualize=True)

    want = read()
    must("node_graph_from_scene", name="Read")
    must("clear_solver")
    reply = tool("apply_node_graph", name="Read")
    applied = reply.get("status") != "error"
    left = changes("Read") if applied else []
    record("A_the_graph_rebuilds_the_scene", applied and not left and read() == want,
           {"reply": reply.get("message"), "left": left, "want": want, "got": read() if applied else None})

    must("clear_solver")
    graph("Sizes", [node("air", "fluid_sim", name="Air", cell_from="TRIANGLE", cells_per_edge=3.0),
                    node("scene", "scene_settings", frame_count=30)],
          [("scene.scene", "Setup.scene"), ("air.scene", "Setup.scene")])
    must("apply_node_graph", name="Sizes")
    edit("Sizes", {"op": "set", "id": "air", "values": {"cell_from": "VALUE", "cells_per_edge": None}})
    reply = tool("apply_node_graph", name="Sizes")
    record("B_switching_what_sizes_cells_applies",
           reply.get("status") != "error" and state().fluid_sims[0].cell_from == "VALUE" and changes("Sizes") == [],
           {"reply": reply.get("message")})

    must("clear_solver")
    told = {}
    for name, row, named in (
            ("Cells", node("air", "fluid_sim", name="Air", cell_from="VALUE", cells_per_edge=3.0), "cells_per_edge"),
            ("Flow", node("air", "flow_view", kind="STREAMLINES", quantity="VORTICITY"), "quantity")):
        graph(name, [node("scene", "scene_settings", frame_count=33), row],
              [("scene.scene", "Setup.scene"), ("air.scene", "Setup.scene")])
        checked = must("check_node_graph", name=name)
        frames = state().frame_count
        refused = tool("apply_node_graph", name=name)
        told[name] = [[e["message"] for e in checked["errors"]], refused.get("status"), state().frame_count == frames,
                      named]
    record("C_a_hidden_value_is_refused_first",
           all(any(t[3] in m for m in t[0]) and t[1] == "error" and t[2] for t in told.values()), told)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
