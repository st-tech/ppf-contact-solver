# File: scenarios/bl_nodes_dynamic_wind.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Dynamic Parameter node of the wind takes either part alone: keyed strength
# blows along the scene's direction, keyed direction at the scene's strength,
# as add_dynamic_param_keyframe does with a part left out. A part typed into
# the Scene Settings of the same graph is the one taken, and editing it moves
# the keys.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_strength_alone_takes_the_scenes_direction",
    "B_direction_alone_takes_the_scenes_strength",
    "C_an_edit_of_the_scene_part_moves_the_keys",
    "D_applying_again_changes_nothing",
)

_DRIVER_BODY = r"""
try:
    import bpy

    schedule = mod("core.scene_schedule")

    def keyed():
        scene = bpy.context.scene
        state = mod("models.groups").get_addon_data(scene).state
        return [[round(float(v), 4) for v in schedule.values_at(scene, state, "WIND", f)["wind_direction"]]
                + [round(float(schedule.values_at(scene, state, "WIND", f)["wind_strength"]), 4)]
                for f in (1, 20)]

    must("set_scene_parameters", wind_direction=[1.0, 0.0, 0.0], wind_strength=3.0)
    graph("Gust", [node("k", "keyframes", keys="1: 0, 20: 8"),
                   node("w", "dynamic_parameter", {"param_type": "WIND"})],
          [("k.value", "w.wind_strength"), ("w.scene", "Setup.scene")])
    must("apply_node_graph", name="Gust")
    record("A_strength_alone_takes_the_scenes_direction",
           keyed() == [[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 8.0]], keyed())

    edit("Gust", {"op": "remove", "id": "k"},
         {"op": "add", "node": node("d", "keyframes", {"kind": "VECTOR"}, keys="1: 1 0 0, 20: 0 1 0")},
         link("d.value", "w.wind_direction"))
    must("apply_node_graph", name="Gust")
    record("B_direction_alone_takes_the_scenes_strength",
           keyed() == [[1.0, 0.0, 0.0, 3.0], [0.0, 1.0, 0.0, 3.0]], keyed())

    edit("Gust", {"op": "add", "node": node("s", "scene_settings", wind_strength=5.0)},
         link("s.scene", "Setup.scene"))
    must("apply_node_graph", name="Gust")
    first = keyed()
    edit("Gust", {"op": "set", "id": "s", "values": {"wind_strength": 6.0}})
    must("apply_node_graph", name="Gust")
    record("C_an_edit_of_the_scene_part_moves_the_keys",
           [k[3] for k in first] == [5.0, 5.0] and [k[3] for k in keyed()] == [6.0, 6.0],
           {"first": first, "after": keyed()})
    record("D_applying_again_changes_nothing", changes("Gust") == [], changes("Gust"))
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
