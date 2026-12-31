# File: scenarios/bl_nodes_actions_start_frame.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Start From This Frame reads the solved frame after its tool has answered. Run
# as a step of a graph's actions it writes the start all the same, and the step
# after it runs. The step before it sets the frame while the fetched animation
# plays, and that frame is the one read.
#
# Needs a server and a short solve.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_the_step_starts_the_cloth_from_the_frame",
    "B_the_frame_set_is_the_one_read",
)

_DRIVER_BODY = r"""
try:
    dh = DriverHelpers(pkg, result)
    sheets()
    dh.save_blend(PROBE_DIR, "nodes_start_frame.blend")
    dh.configure_state(project_name="nodes_start_frame", frame_count=6, frame_rate=25, gravity=(0.0, 0.0, -9.8))
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="nodes_start_frame")
    start_ops = __import__(pkg + ".ui.dynamics.start_frame_ops", fromlist=["_"])
    group = must("create_group", name="Cloth", type="SHELL")["group_uuid"]
    must("add_objects_to_group", group_uuid=group, object_names=["Cloth0"])
    must("flatten_to_pattern", object_name="Cloth0", uv_map="Flat")
    must("set_rest_shape_source", group_uuid=group, object_name="Cloth0", source="UV_PATTERN",
         pattern_uv_map="Flat", pattern_scale=1.0)

    def finish():
        for _ in range(1600):
            now = must("get_node_actions_status")
            if now["state"] != "RUNNING":
                return now
            yield 0.25
        return now

    def session():
        graph("Solve", [node("send", "action", {"tool": "transfer_data"}),
                        node("run", "action", {"tool": "run_simulation"}),
                        node("ended", "wait_action", {"until": "RUN_FINISHED"}),
                        node("fetch", "action", {"tool": "fetch_animation"})],
              [("send.then", "run.after"), ("run.then", "ended.after"), ("ended.then", "fetch.after"),
               ("fetch.then", "Setup.actions")])
        must("run_node_actions", name="Solve")
        solved = yield from finish()
        # The fetch plays the animation as it ends: a step that sets the frame
        # has to stop that, or the next one reads whatever frame it is at.
        windows = bpy.context.window_manager.windows
        played = any(w.screen.is_animation_playing for w in windows)
        read, real = [], start_ops.solved_frame

        def solved_frame(scene, frame=None):
            read.append([scene.frame_current, any(w.screen.is_animation_playing for w in windows)])
            return real(scene, frame)

        start_ops.solved_frame = solved_frame
        graph("Start", [node("at", "action", {"tool": "set_current_frame"}, frame=4),
                        node("start", "action", {"tool": "start_from_frame"}, object_names=["Cloth0"]),
                        node("after", "action", {"tool": "refresh_ui"})],
              [("at.then", "start.after"), ("start.then", "after.after"), ("after.then", "Setup.actions")])
        must("run_node_actions", name="Start")
        done = yield from finish()
        start_ops.solved_frame = real
        record("B_the_frame_set_is_the_one_read", played and bool(read) and read[0] == [4, False],
               {"played": played, "read": read})
        ends = must("get_modal_job_status").get("last_outcomes", {}).get("start_from_frame")
        record("A_the_step_starts_the_cloth_from_the_frame",
               solved["state"] == "FINISHED" and done["state"] == "FINISHED" and len(done["done"]) == 3
               and (ends or {}).get("level") == "INFO", {"solved": solved["state"], "status": done, "ends": ends})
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
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS)
