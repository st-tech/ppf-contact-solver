# File: scenarios/bl_resume_takes_material_edit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A MATERIAL EDIT REACHES A RESUMED RUN.
#
# Update Params keeps the saved states, so that a run goes on from one with
# the new parameters. The resume read the dataset the first run had saved, so
# every material value stayed what it was when that run began, and nothing
# said so.
#
# A sheet held by two corners falls under gravity with a state saved every
# four frames, without friction or plasticity. Its stiffness is then raised a
# hundred-thousandfold, friction and plasticity are turned on, Update Params
# is run, and the run is resumed from the first state.
#
#   A. edit_reaches_resumed_frames -- the last frame is elsewhere than where
#      the first run put it.
#   B. frames_up_to_the_state_are_kept -- the frames up to the state are the
#      first run's, byte for byte.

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
    FRAME_COUNT = 11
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
    dh.save_blend(PROBE_DIR, "resume_material.blend")
    root = dh.configure_state(project_name="resume_material",
                              frame_count=FRAME_COUNT, gravity=(0.0, 0.0, -9.8))
    root.state.auto_save = True
    root.state.auto_save_interval = 4
    root.state.keep_states = 0

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(sheet.name)
    cloth.create_pin(sheet.name, "Corners")
    cloth.param.shell_young_modulus = 1.0
    cloth.param.friction = 0.0
    cloth.param.enable_plasticity = False

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="resume-material:build")
    output_dir = os.path.join(dh.facade.engine.state.remote_root, "session", "output")
    dh.run_and_wait()
    dh.settle_idle(timeout=15.0)
    checkpoint = min(dh.com.saved_state_frames())
    after = FRAME_COUNT - 1

    def frame_bytes(n):
        with open(os.path.join(output_dir, f"vert_{n}.bin"), "rb") as f:
            return f.read()

    first = {n: frame_bytes(n) for n in range(1, after + 1)}

    cloth.param.shell_young_modulus = 100000.0
    cloth.param.friction = 0.5
    cloth.param.enable_plasticity = True
    cloth.param.plasticity = 1.0
    cloth.param.plasticity_threshold = 0.05
    before_id = dh.facade.engine.state.server_upload_id
    bpy.ops.solver.update_params()
    deadline = time.time() + 60.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = dh.facade.engine.state
        if (s.activity.name == "IDLE" and s.server_upload_id != before_id
                and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
            break
        time.sleep(0.05)
    s = dh.facade.engine.state
    if s.solver.name != "RESUMABLE":
        raise RuntimeError(f"Update Params did not leave a resumable project: "
                           f"{s.solver.name} {s.server_error[:300]!r}")

    resumed_at = os.stat(os.path.join(output_dir, f"vert_{after}.bin")).st_mtime_ns
    dh.taken_up(dh.com.resume(from_frame=checkpoint), "Resume")
    dh._await_running_then_ready(timeout=90.0)
    deadline = time.time() + 60.0
    while (os.stat(os.path.join(output_dir, f"vert_{after}.bin")).st_mtime_ns == resumed_at
           if os.path.exists(os.path.join(output_dir, f"vert_{after}.bin")) else True):
        if time.time() > deadline:
            raise RuntimeError(f"the resume wrote no frame {after}")
        time.sleep(0.05)
    dh.settle_idle(timeout=30.0)

    old = np.frombuffer(first[after], dtype=np.float32)
    new = np.frombuffer(frame_bytes(after), dtype=np.float32)
    moved = float(np.max(np.abs(new - old))) if old.shape == new.shape else -1.0
    dh.record("A_edit_reaches_resumed_frames", moved > 1e-2,
              {"frame": after, "checkpoint": checkpoint, "largest_change": moved})
    changed = [n for n in range(1, checkpoint + 1) if frame_bytes(n) != first[n]]
    dh.record("B_frames_up_to_the_state_are_kept", not changed,
              {"checkpoint": checkpoint, "changed": changed})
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
