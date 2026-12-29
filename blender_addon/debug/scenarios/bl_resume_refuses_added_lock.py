# File: scenarios/bl_resume_refuses_added_lock.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A LOCK TRANSLATION ADDED BEFORE A RESUME IS REFUSED BY UPDATE PARAMS.
#
# The lock holds the center of mass on a line through where the object
# started, which the saved states of a free run have left, so the resume was
# refused by the solver's invariant check long after the change.
#
# A sheet falls from two corners with a state saved every four frames. A lock
# along x is then turned on and Update Params is run.
#
#   A. update_params_refuses_the_lock -- by the object's name.
#   B. the_saved_states_are_kept
#   C. without_the_lock_the_run_resumes

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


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
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=1.0)
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    corners = sheet.vertex_groups.new(name="Corners")
    held = [v.index for v in sheet.data.vertices
            if v.co.y > 0.49 and abs(v.co.x) > 0.49]
    corners.add(held, 1.0, "REPLACE")
    dh.save_blend(PROBE_DIR, "resume_lock.blend")
    FRAME_COUNT = 11
    root = dh.configure_state(project_name="resume_lock",
                              frame_count=FRAME_COUNT, gravity=(0.0, 0.0, -9.8))
    root.state.auto_save = True
    root.state.auto_save_interval = 4
    root.state.keep_states = 0

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(sheet.name)
    cloth.create_pin(sheet.name, "Corners")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="resume-lock:build")
    dh.run_and_wait()
    dh.settle_idle(timeout=15.0)
    states = sorted(dh.com.saved_state_frames())

    group = next(iter(dh.groups.iterate_active_object_groups(bpy.context.scene)))
    assigned = group.assigned_objects[0]

    def update_params():
        before_id = dh.facade.engine.state.server_upload_id
        bpy.ops.solver.update_params()
        deadline = time.time() + 90.0
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            s = dh.facade.engine.state
            if (s.activity.name == "IDLE" and s.server_upload_id != before_id
                    and s.solver.name != "BUILDING"):
                return s
            time.sleep(0.05)
        raise RuntimeError("Update Params did not finish")

    assigned.lock_translation_enable = True
    assigned.lock_translation_axis = (1.0, 0.0, 0.0)
    s = update_params()
    message = f"{s.server_error} {s.error}"
    dh.record("A_update_params_refuses_the_lock",
              "Lock Translation of 'Sheet'" in message,
              {"solver": s.solver.name, "message": message[:600]})
    dh.record("B_the_saved_states_are_kept",
              sorted(dh.com.saved_state_frames()) == states, {"states": states})

    assigned.lock_translation_enable = False
    s = update_params()
    resumable = s.solver.name
    dh.taken_up(dh.com.resume(from_frame=states[0]), "Resume")
    dh._await_running_then_ready(timeout=90.0)
    dh.settle_idle(timeout=30.0)
    s = dh.facade.engine.state
    dh.record("C_without_the_lock_the_run_resumes",
              resumable == "RESUMABLE" and s.solver.name != "FAILED",
              {"after_update": resumable, "after_resume": s.solver.name,
               "error": s.server_error[:600]})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
