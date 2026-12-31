# File: scenarios/bl_new_file_shows_no_old_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A new file connected under the project name of an earlier run. The server
# still holds that run, and the panel showed its statistics, its Scene Info and
# "Ready to Run", with Run, Resume and Fetch All enabled, in a file that had
# none of it.
#
#   A. own_scene -- the file that ran it shows the Scene Info and can fetch,
#      and with its animation applied says to clear it before running.
#   B. record_lost -- the same scene with no record of its Transfer (saved
#      before it, reopened after) can still fetch, and once its animation is
#      cleared it can run: the server holds what the scene would send.
#   B2. no_build -- where the server has nothing built, the panel does not
#      say that clearing the animation is what Run waits for.
#   C. new_file_shows_nothing -- no statistics, no Scene Info.
#   D. new_file_greyed -- Run and Fetch All cannot be pressed.
#   E. edited_record_lost -- a record-less scene whose geometry differs from
#      what the server holds is refused at the Run press, saying that this
#      file has not transferred it.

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
    dh.save_blend(PROBE_DIR, "new_file_shows_no_old_run.blend")
    root = dh.configure_state(project_name="new_file_shows_no_old_run", frame_count=3)
    dh.api.solver.create_group("Cloth", "SHELL").add("Sheet")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "new_file_shows_no_old_run:build",
                      data_hash=dh.encoder_mesh.compute_data_hash(bpy.context))
    # The record an accepted Transfer keeps in the file.
    state = dh.groups.get_addon_data(bpy.context.scene).state
    state.commit_transfer(state.pending_transfer_stamp())
    dh.run_and_wait()

    deadline = time.time() + 60.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        dh.client.apply_animation()
        if not dh.com.frames_arriving():
            break
        time.sleep(0.1)
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["x"])

    def shown():
        state = dh.groups.get_addon_data(bpy.context.scene).state
        return {
            "scene_info": bool(main_panel.displayed_scene_info(dh.com.response, state)),
            "statistics": main_panel.displayed_statistics(dh.com.response, state) is not None,
            "run": bpy.ops.solver.run.poll(),
            "fetch": bpy.ops.solver.fetch_remote_data.poll(),
            "status": dh.com.info.status.value,
        }

    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])

    class Layout:
        def __init__(self, labels):
            self.__dict__["labels"] = labels

        def label(self, text="", **_):
            self.labels.append(text)

        def __getattr__(self, name):
            return lambda *a, **k: Layout(self.labels)

        def __setattr__(self, name, value):
            pass

    class Context:
        region = type("Region", (), {"width": 4000})()

        def __getattr__(self, name):
            return getattr(bpy.context, name)

    def says_clear():
        labels = []
        solver_ui.SOLVER_PT_SolverPanel.draw(
            type("Panel", (), {"layout": Layout(labels)})(), Context())
        return "Clear local animation before running" in labels

    facts = shown()
    facts["says_clear"] = says_clear()
    dh.record("A_own_scene",
              facts["scene_info"] and facts["fetch"] and facts["says_clear"], facts)
    state = dh.groups.get_addon_data(bpy.context.scene).state
    record = state.mesh_hash_json
    state.mesh_hash_json = ""
    facts = shown()
    facts["says_clear"] = says_clear()
    dh.record("B_record_lost",
              facts["fetch"] and not facts["run"] and facts["says_clear"], facts)

    runner = dh.facade.runner
    held = dict(dh.com.info.response)
    runner._response_cache.record({"status": "NO_BUILD"})
    no_build = says_clear()
    runner._response_cache.record(held)
    dh.record("B2_no_build", not no_build, {"says_clear": no_build})

    bpy.ops.solver.clear_animation()
    cleared = shown()
    dh.record("B_record_lost_runs_once_cleared", cleared["run"], cleared)

    sheet.data.vertices[0].co.x += 0.1
    try:
        pressed = sorted(bpy.ops.solver.run(at_once=True))
    except RuntimeError as exc:
        pressed = [str(exc)]
    dh.record("E_edited_record_lost",
              "has not transferred" in " ".join(pressed), {"run": pressed})
    sheet.data.vertices[0].co.x -= 0.1
    state.mesh_hash_json = record

    bpy.ops.wm.read_homefile(use_empty=True)
    deadline = time.time() + 20.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        time.sleep(0.1)
    if not dh.com.is_connected() or not dh.com.is_server_running():
        dh.configure_state(project_name="new_file_shows_no_old_run", frame_count=3)
        dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                   project_name="new_file_shows_no_old_run")
        dh.wait_not_busy(timeout=30.0)
    facts = shown()
    dh.record("C_new_file_shows_nothing",
              not facts["scene_info"] and not facts["statistics"], facts)
    dh.record("D_new_file_greyed", not facts["run"] and not facts["fetch"], facts)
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
