# File: scenarios/bl_crash_update_params_resume.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A crash, then Update Params, then Resume from the last checkpoint, the way
# an artist recovers a run: the resumed run takes the new parameter, the crash
# is gone from the panel, and the run goes on from the checkpoint to its end.
#
#   A. crash_reported: killing the solver after its checkpoint reads FAILED,
#      with a crash cause.
#   B. update_params_lands: Update Params after the crash keeps the checkpoint
#      and leaves the project resumable from it, and the session's parameter
#      file, the one the solver reads, holds the new value.
#   C. crash_cleared: once the resume is under way the panel carries no crash
#      cause and no error.
#   D. resumed_from_checkpoint: the run rewrites the frames after the
#      checkpoint and leaves the frames up to it as they were, and reaches the
#      last frame.
#
# A 10-frame pinned plane, auto-save every 4 frames; Resume takes the latest
# checkpoint, which is below the crash's frame.
# The parameter changed is the CG iteration cap, which moves nothing in a
# pinned scene and is written to the session's param.toml as `cg_max_iter`.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

KNOBS = {"PPF_STEP_DELAY_MS": "300"}

BACKENDS = ("real",)


# A run that crashes once it is past a checkpoint. `run_until_crash` starts
# it, waits for a frame two past its latest saved state, then kills the solver
# by the pid its status record names, and waits for the crash to be reported.
CRASH_LIB = r"""
import os
import signal
import time


def poll_once(dh, pump=True):
    dh.facade.engine.dispatch(dh.events.PollTick())
    dh.facade.tick()
    if pump:
        dh.client.apply_animation()


def solver_pid(output_dir):
    import cbor2
    # The solver is running and rewrites its progress record in place, so a
    # read can land mid-write: read again until one is whole.
    deadline = time.time() + 10.0
    while True:
        with open(os.path.join(output_dir, "status.cbor"), "rb") as f:
            data = f.read()
        try:
            return int(cbor2.loads(data)["payload"]["pid"])
        except cbor2.CBORDecodeError:
            if time.time() > deadline:
                raise
            time.sleep(0.001)


def run_until_crash(dh, output_dir, timeout=120.0):
    dh.com.run(context=bpy.context)
    deadline = time.time() + timeout
    while True:
        poll_once(dh)
        s = dh.facade.engine.state
        saved = dh.com.saved_state_frames()
        if s.solver.name == "RUNNING" and saved and s.frame >= max(saved) + 2:
            break
        if s.solver.name in ("READY", "RESUMABLE", "FAILED") and s.frame > 0:
            raise RuntimeError(f"the run ended before it could be crashed: {s.solver.name} "
                               f"frame={s.frame} saved={dh.com.saved_state_frames()}")
        if time.time() > deadline:
            raise RuntimeError(f"no frame past a checkpoint: {s.solver.name} "
                               f"frame={s.frame} saved={dh.com.saved_state_frames()}")
        time.sleep(0.03)
    pid = solver_pid(output_dir)
    os.kill(pid, getattr(signal, "SIGKILL", signal.SIGTERM))
    dh.log(f"killed solver pid {pid} at frame {dh.facade.engine.state.frame}")
    deadline = time.time() + 60.0
    while time.time() < deadline:
        poll_once(dh)
        s = dh.facade.engine.state
        if s.solver.name == "FAILED" and s.crash_kind:
            return s
        time.sleep(0.05)
    s = dh.facade.engine.state
    raise RuntimeError(f"the kill was not reported as a crash: {s.solver.name} "
                       f"crash_kind={s.crash_kind!r} error={s.server_error[:200]!r}")
"""


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>


def session_param(session_dir, key):
    import tomllib
    with open(os.path.join(session_dir, "param.toml"), "rb") as f:
        doc = tomllib.load(f)
    stack = [doc]
    while stack:
        d = stack.pop()
        if key in d:
            return d[key]
        stack.extend(v for v in d.values() if isinstance(v, dict))
    return None


def frame_times(output_dir, frames):
    out = {}
    for n in frames:
        p = os.path.join(output_dir, f"vert_{n}.bin")
        out[n] = os.stat(p).st_mtime if os.path.exists(p) else None
    return out


try:
    FRAME_COUNT = 10
    NEW_CG_MAX_ITER = 777

    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="CrashResumeMesh")
    dh.save_blend(PROBE_DIR, "crash_resume.blend")
    root = dh.configure_state(project_name="crash_resume", frame_count=FRAME_COUNT)
    root.state.auto_save = True
    root.state.auto_save_interval = 4
    root.state.keep_states = 0

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    pin = cloth.create_pin(plane.name, "AllPin")
    pin.move_by(delta=(0.5, 0.0, 0.0), frame_start=1, frame_end=8,
                transition="LINEAR")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="crash-resume:build")
    session_dir = os.path.join(dh.facade.engine.state.remote_root, "session")
    output_dir = os.path.join(session_dir, "output")
    old_value = session_param(session_dir, "cg_max_iter")

    crashed = run_until_crash(dh, output_dir)
    crash_frame = crashed.frame
    CKPT = max(dh.com.saved_state_frames())
    dh.record("crash_reported", crashed.solver.name == "FAILED" and bool(crashed.crash_kind),
              {"crash_kind": crashed.crash_kind, "frame": crash_frame,
               "saved": dh.com.saved_state_frames()})
    dh.settle_idle(timeout=15.0)

    # Update Params, the panel's operator, run to its verdict.
    root.state.cg_max_iter = NEW_CG_MAX_ITER
    UpdateParams = __import__(pkg + ".ui.solver", fromlist=["x"]).SOLVER_OT_UpdateParams
    poll_ok = bool(UpdateParams.poll(bpy.context))
    before_id = dh.facade.engine.state.server_upload_id
    bpy.ops.solver.update_params()
    deadline = time.time() + 60.0
    while time.time() < deadline:
        poll_once(dh)
        s = dh.facade.engine.state
        if (s.activity.name == "IDLE" and s.server_upload_id != before_id
                and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
            break
        time.sleep(0.05)
    s = dh.facade.engine.state
    saved = dh.com.saved_state_frames()
    new_value = session_param(session_dir, "cg_max_iter")
    dh.record("update_params_lands",
              poll_ok and s.solver.name == "RESUMABLE" and CKPT in saved
              and new_value == NEW_CG_MAX_ITER,
              {"poll": poll_ok, "solver": s.solver.name, "saved": saved,
               "param_before": old_value, "param_after": new_value,
               "error": (s.server_error or "")[:300]})

    before = frame_times(output_dir, range(1, FRAME_COUNT))
    resumed_at = time.time()
    time.sleep(0.05)
    dh.com.resume(context=bpy.context)
    under_way = None
    ended = None
    deadline = time.time() + 120.0
    while time.time() < deadline:
        poll_once(dh)
        s = dh.facade.engine.state
        if under_way is None and s.solver.name == "RUNNING":
            under_way = (s.frame, s.crash_kind, s.server_error)
        if under_way is not None and s.solver.name in ("READY", "RESUMABLE", "FAILED"):
            ended = (s.solver.name, s.frame, s.crash_kind)
            break
        time.sleep(0.05)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=20.0)
    s = dh.facade.engine.state
    dh.record("crash_cleared",
              under_way is not None and not under_way[1] and not under_way[2]
              and ended is not None and not ended[2] and not s.server_error,
              {"under_way": under_way, "ended": ended, "error": (s.server_error or "")[:300]})

    after = frame_times(output_dir, range(1, FRAME_COUNT))
    kept = [n for n in range(1, CKPT + 1) if after[n] != before[n]]
    redone = [n for n in range(CKPT + 1, FRAME_COUNT) if not (after[n] and after[n] > resumed_at)]
    dh.record("resumed_from_checkpoint",
              ended is not None and ended[0] in ("READY", "RESUMABLE")
              and not kept and not redone and s.frame == FRAME_COUNT - 1,
              {"ended": ended, "frame": s.frame, "frames_up_to_ckpt_changed": kept,
               "frames_after_ckpt_not_rewritten": redone, "crash_frame": crash_frame})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + CRASH_LIB + _DRIVER_BODY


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
