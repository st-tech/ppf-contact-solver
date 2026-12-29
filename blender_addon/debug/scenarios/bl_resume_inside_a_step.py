# File: scenarios/bl_resume_inside_a_step.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A RESUME FROM INSIDE A STEP THAT CROSSED SEVERAL FRAMES.
#
# At a keyframed step of 0.019 s and 100 frames a second one step covers
# 1.9 frames, and a state saved for an earlier one of them holds the pose at the
# step's end. The resume ran on from that pose without writing the step's
# later frames from its two poses, so they repeated the end pose.
#
# A sheet falls from two corners with a state saved every three frames. The run
# is resumed from the first one.
#
#   A. the_state_is_inside_a_step -- its step-start companion is on disk.
#   B. later_frames_of_the_step_are_the_first_runs -- byte for byte.
#   C. resumed_frames_match -- the rest of the run lands where the first did.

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
    dh.save_blend(PROBE_DIR, "resume_inside_step.blend")
    FRAME_COUNT = 11
    root = dh.configure_state(project_name="resume_inside_step",
                              frame_count=FRAME_COUNT, gravity=(0.0, 0.0, -9.8),
)
    root.state.auto_save = True
    root.state.auto_save_interval = 3
    root.state.keep_states = 0

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(sheet.name)
    cloth.create_pin(sheet.name, "Corners")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="resume-inside-step:build")
    output_dir = os.path.join(dh.facade.engine.state.remote_root, "session", "output")
    # A keyframed step of 1.9 frames, which the add-on has no
    # control for (a notebook's `session.param.dyn("dt")`), so it is written
    # into the built session.
    dyn_path = os.path.join(os.path.dirname(output_dir), "dyn_param.txt")
    if os.path.exists(dyn_path):
        raise RuntimeError("the built session already has a dyn_param.txt")
    with open(dyn_path, "w", encoding="utf-8") as f:
        f.write("[dt]\n0.0 0.019\n")
    dh.run_and_wait()
    dh.settle_idle(timeout=15.0)
    checkpoint = min(dh.com.saved_state_frames())
    last = FRAME_COUNT - 1

    def frame_path(n):
        return os.path.join(output_dir, f"vert_{n}.bin")

    def frame_bytes(n):
        with open(frame_path(n), "rb") as f:
            return f.read()

    first = {n: frame_bytes(n) for n in range(1, last + 1)}
    companion = os.path.join(output_dir, f"stepstart_{checkpoint}.bin.gz")
    dh.record("A_the_state_is_inside_a_step", os.path.exists(companion),
              {"checkpoint": checkpoint})

    resumed_at = os.stat(frame_path(last)).st_mtime_ns
    dh.taken_up(dh.com.resume(from_frame=checkpoint), "Resume")
    dh._await_running_then_ready(timeout=90.0)
    deadline = time.time() + 60.0
    while not os.path.exists(frame_path(last)) or os.stat(frame_path(last)).st_mtime_ns == resumed_at:
        if time.time() > deadline:
            raise RuntimeError(f"the resume wrote no frame {last}")
        time.sleep(0.05)
    dh.settle_idle(timeout=30.0)

    after = checkpoint + 1
    dh.record("B_later_frames_of_the_step_are_the_first_runs",
              frame_bytes(after) == first[after], {"frame": after})
    largest = max(float(np.max(np.abs(np.frombuffer(frame_bytes(n), dtype=np.float32)
                                      - np.frombuffer(first[n], dtype=np.float32))))
                  for n in range(1, last + 1))
    dh.record("C_resumed_frames_match", largest < 1e-3, {"largest_change": largest})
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
