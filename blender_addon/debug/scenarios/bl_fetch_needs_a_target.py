# File: scenarios/bl_fetch_needs_a_target.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Fetch All on a scene that holds none of the simulated objects. The server
# keeps the last upload under the project name, so a new file that connects to
# it (or a scene whose groups were emptied) is offered Fetch All. The apply
# step found no object to write to, wrote nothing, and still reported
# "Animation data fetch finished", recorded every frame as fetched, cut the
# timeline to the frames it had not shown and started playback.
#
#   A. refused -- the fetch ends in an error that says why.
#   B. scene_untouched -- the timeline's range is what it was and no frame is
#      recorded as fetched.
#   C. offered_while_held -- with the object in its group Fetch All is offered.
#   D. not_offered -- with the groups gone it is greyed and no frame is counted
#      as unfetched, so the panel does not ask for a fetch that is refused.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# A full build, run and fetch needs Blender's event loop.
PLATFORMS = ("linux", "darwin")

_DRIVER_BODY = r"""
import time
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3, size=0.5,
                                    location=(0.0, 0.0, 1.0))
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    dh.save_blend(PROBE_DIR, "fetch_needs_a_target.blend")
    root = dh.configure_state(project_name="fetch_needs_a_target", frame_count=3)
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "fetch_needs_a_target:build")
    dh.run_and_wait()

    def settle():
        end = time.time() + 30.0
        while time.time() < end:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            dh.client.apply_animation()
            if (dh.facade.engine.state.activity.name == "IDLE"
                    and not dh.facade.communicator.frames_arriving()):
                break
            time.sleep(0.1)

    # With the object still in its group the button is offered, so a greyed
    # one below is the missing object's doing.
    settle()
    dh.record("C_offered_while_held",
              bool(bpy.ops.solver.fetch_remote_data.poll()), {})
    dh.api.solver.delete_all_groups()
    dh.wait_not_busy(timeout=30.0)
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    dh.facade.runner.clear_fetched_frames()
    state = dh.groups.get_addon_data(bpy.context.scene).state
    state.clear_fetched_frames()
    # Neither the panel nor the button may ask for a fetch that is refused.
    settle()
    offered = {"poll": bool(bpy.ops.solver.fetch_remote_data.poll()),
               "unfetched": bake.unfetched_frame_count(bpy.context.scene),
               "solved": int(dh.com.info.response.get("frame", 0))}
    dh.record("D_not_offered",
              offered["solved"] > 0 and not offered["poll"]
              and offered["unfetched"] == 0, offered)
    bpy.context.scene.frame_start = 1
    bpy.context.scene.frame_end = 250
    fetch_id = dh.com.fetch(bpy.context)
    dh.taken_up(fetch_id, "Fetch All")
    deadline = time.time() + 60.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        dh.client.apply_animation()
        s = dh.facade.engine.state
        if s.activity.name == "IDLE" and not dh.com.has_pending_animation_frames():
            break
        time.sleep(0.1)
    s = dh.facade.engine.state
    facts = {"activity": s.activity.name, "error": str(s.error or ""),
             "completed": s.completed_fetch == fetch_id,
             "range": [bpy.context.scene.frame_start, bpy.context.scene.frame_end],
             "fetched": list(state.convert_fetched_frames_to_list())}
    dh.record("A_refused",
              not facts["completed"] and "simulated objects" in facts["error"],
              facts)
    dh.record("B_scene_untouched",
              facts["range"] == [1, 250] and facts["fetched"] == [], facts)
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
