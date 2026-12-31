# File: scenarios/bl_nodes_actions_new_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A step may open another scene, as Populate Example into a new scene does. The
# run goes on, and the steps after it act in that scene.
#
# Pure add-on scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_the_run_goes_on_in_the_new_scene",
)

_DRIVER_BODY = r"""
try:
    sheets()
    first = bpy.context.scene.name

    def session():
        example = must("list_examples")["examples"][0]["key"]
        graph("New", [node("make", "action", {"tool": "populate_example"}, example=example, target="NEW"),
                      node("after", "action", {"tool": "set_current_frame"}, frame=3)],
              [("make.then", "after.after"), ("after.then", "Setup.actions")])
        must("run_node_actions", name="New")
        for _ in range(600):
            now = must("get_node_actions_status")
            if now["state"] != "RUNNING":
                break
            yield 0.25
        scene = bpy.context.scene
        record("A_the_run_goes_on_in_the_new_scene",
               now["state"] == "FINISHED" and len(now["done"]) == 2 and scene.name != first
               and scene.frame_current == 3, {"status": now, "scene": scene.name, "frame": scene.frame_current})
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
