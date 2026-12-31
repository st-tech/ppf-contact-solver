# File: scenarios/bl_nodes_actions_show_warnings.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a step of a node graph's run warned of is shown in the node editor,
# which draws the result of an Apply step nowhere else.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

_CHECKS = ("A_the_run_shows_the_warning",)

_DRIVER_BODY = r"""
try:
    sheets(1)
    mesh = bpy.data.meshes.new("Line")
    mesh.from_pydata([(0.1 * i, 3.0, 1.0) for i in range(4)], [(i, i + 1) for i in range(3)], [])
    bpy.context.scene.collection.objects.link(bpy.data.objects.new("Line", mesh))
    graph("W", [node("l", "objects", names="Line"), node("r", "group", {"object_type": "ROD"}, name="Hose"),
                node("w", "scene_settings", wind_direction=[1, 0, 0], wind_strength=2.0),
                node("after", "apply_action")],
          [("l.objects", "r.objects"), ("r.group", "Setup.groups"), ("w.scene", "Setup.scene"),
           ("after.then", "Setup.actions")])

    def session():
        must("run_node_actions", name="W")
        for _ in range(400):
            done = must("get_node_actions_status")
            if done["state"] != "RUNNING":
                break
            yield 0.25
        lines = [text for _, text in mod("nodes.actions").status_lines("W")]
        record("A_the_run_shows_the_warning",
               done["state"] == "FINISHED" and any("Wind does not move" in t and "'Hose'" in t for t in lines),
               {"done": done, "lines": lines})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
