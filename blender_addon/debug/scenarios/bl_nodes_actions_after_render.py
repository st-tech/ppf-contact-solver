# File: scenarios/bl_nodes_actions_after_render.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Debug Render that failed belongs to the step that started it. A later run
# of actions is not failed by what an earlier render left.
#
# Pure add-on scenario: no server, no solver.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_a_render_with_no_camera_fails_its_step",
    "B_the_next_run_is_not_failed_by_it",
)

_DRIVER_BODY = r"""
try:
    sheets()
    scene = bpy.context.scene
    scene.camera = None
    scene.frame_end = scene.frame_start + 1

    def finish():
        for _ in range(200):
            now = must("get_node_actions_status")
            if now["state"] != "RUNNING":
                return now
            yield 0.25
        return now

    def session():
        graph("Render", [node("a", "action", {"tool": "render_animation"})], [("a.then", "Setup.actions")])
        must("run_node_actions", name="Render")
        first = yield from finish()
        record("A_a_render_with_no_camera_fails_its_step",
               first["state"] == "FAILED" and "camera" in first["message"], {"status": first})
        graph("Look", [node("a", "action", {"tool": "refresh_ui"})], [("a.then", "Setup.actions")])
        must("run_node_actions", name="Look")
        second = yield from finish()
        record("B_the_next_run_is_not_failed_by_it", second["state"] == "FINISHED", {"status": second})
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
