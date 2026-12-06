# File: scenarios/bl_run_ended_between_ticks_told.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A crash, then a run of the project started outside that ends before the
# server's monitor looks again (a notebook resume that saves and quits at
# once): no look sees it running, and its ended record, of a launch other
# than the crashed one, is all it leaves. The panel reads that run's end,
# not the crash, once it asks for the status.
#
#   A. crash_reported: killing the solver after its checkpoint reads FAILED,
#      with a crash cause, past frame 0.
#   B. later_run_end_told: once the session's status record is that of
#      another launch which saved and quit at the frame the crash reached,
#      Update Status reads RESUMABLE, with no crash cause and no error. The
#      record is written in place of the run, which no rig can make end
#      between two looks of a monitor that looks every quarter second.
#
# A 10-frame pinned plane, auto-save every 4 frames, as
# bl_crash_update_params_resume.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX
from .bl_crash_update_params_resume import CRASH_LIB


NEEDS_BLENDER = True

KNOBS = {"PPF_STEP_DELAY_MS": "300"}

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    import cbor2

    FRAME_COUNT = 10

    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="BetweenTicksMesh")
    dh.save_blend(PROBE_DIR, "between_ticks.blend")
    root = dh.configure_state(project_name="between_ticks", frame_count=FRAME_COUNT)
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
    dh.build_and_wait(data_bytes, param_bytes, message="between-ticks:build")
    project_root = dh.facade.engine.state.remote_root
    output_dir = os.path.join(project_root, "session", "output")

    crashed = run_until_crash(dh, output_dir)
    dh.record("crash_reported",
              crashed.solver.name == "FAILED" and bool(crashed.crash_kind) and crashed.frame > 0,
              {"crash_kind": crashed.crash_kind, "frame": crashed.frame})
    dh.settle_idle(timeout=15.0)

    # The record the later launch leaves: the crashed run's, as that launch
    # would write it, under its own launch id, ended by a save and quit at
    # the frame the crash reached.
    path = os.path.join(output_dir, "status.cbor")
    with open(path, "rb") as f:
        env = cbor2.loads(f.read())
    rec = env["payload"]
    rec.update({"outcome": {"kind": "saved_and_quit"}, "frame": crashed.frame,
                "resumable": True, "seq": 0, "pid": 0,
                "launch_id": "%012x" % (int(rec["launch_id"] or "0", 16) ^ 1)})
    tmp = path + ".rig"
    with open(tmp, "wb") as f:
        f.write(cbor2.dumps(env))
    os.replace(tmp, path)

    told = None
    pressed = 0
    deadline = time.time() + 15.0
    while time.time() < deadline:
        if dh.facade.engine.state.activity.name == "IDLE":
            bpy.ops.solver.update_status()
            pressed += 1
        poll_once(dh)
        s = dh.facade.engine.state
        if s.solver.name != "FAILED":
            told = (s.solver.name, s.frame, s.crash_kind, s.server_error)
            break
        time.sleep(0.1)
    s = dh.facade.engine.state
    dh.record("later_run_end_told",
              told is not None and told[0] == "RESUMABLE" and not told[2] and not told[3],
              {"told": told, "solver": s.solver.name, "frame": s.frame,
               "crash_kind": s.crash_kind, "update_status": pressed})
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
