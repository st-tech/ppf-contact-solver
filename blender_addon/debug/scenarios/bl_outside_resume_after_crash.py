# File: scenarios/bl_outside_resume_after_crash.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A crash, then a resume started outside the add-on and the server, the way a
# notebook or the session's run script resumes it: the server follows that
# run, and the panel shows it running and then ended, not the crash.
#
#   A. crash_reported: killing the solver after its checkpoint reads FAILED,
#      with a crash cause.
#   B. outside_run_followed: once the session's command.sh resumes from the
#      latest checkpoint, Update Status reads RUNNING with no crash cause and
#      no error. The solver is no descendant of the server, whose solver scan
#      the rig narrows to its own descendants.
#   C. outside_run_ended: the panel follows that run to its last frame and
#      reads it ended, and the run script exits cleanly.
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

# The session's run script is command.sh here; Windows writes command.bat.
PLATFORMS = ("linux", "darwin")


_DRIVER_BODY = r"""
import subprocess
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
outside = None

try:
    FRAME_COUNT = 10

    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="OutsideResumeMesh")
    dh.save_blend(PROBE_DIR, "outside_resume.blend")
    root = dh.configure_state(project_name="outside_resume", frame_count=FRAME_COUNT)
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
    dh.build_and_wait(data_bytes, param_bytes, message="outside-resume:build")
    project_root = dh.facade.engine.state.remote_root
    session_dir = os.path.join(project_root, "session")
    output_dir = os.path.join(session_dir, "output")

    crashed = run_until_crash(dh, output_dir)
    dh.record("crash_reported", crashed.solver.name == "FAILED" and bool(crashed.crash_kind),
              {"crash_kind": crashed.crash_kind, "frame": crashed.frame,
               "saved": dh.com.saved_state_frames()})
    dh.settle_idle(timeout=15.0)

    # The session's run script, as a notebook user runs it, from the latest
    # checkpoint, in a session of its own: no descendant of the server.
    env = dict(os.environ, PPF_STEP_DELAY_MS="600")
    with open(os.path.join(PROBE_DIR, "outside_stdout.log"), "wb") as so, \
            open(os.path.join(PROBE_DIR, "outside_stderr.log"), "wb") as se:
        outside = subprocess.Popen(
            ["bash", os.path.join(session_dir, "command.sh"), "--load=-1"],
            cwd=project_root, env=env, stdin=subprocess.DEVNULL, stdout=so, stderr=se,
            start_new_session=True)
    dh.log(f"outside run pid {outside.pid}")

    # The panel asks for the status at rest only when told to: Update Status
    # is pressed until it reads the run; from there it polls by itself.
    under_way = None
    ended = None
    pressed = 0
    deadline = time.time() + 120.0
    while time.time() < deadline:
        if under_way is None and dh.facade.engine.state.activity.name == "IDLE":
            bpy.ops.solver.update_status()
            pressed += 1
        poll_once(dh)
        s = dh.facade.engine.state
        if under_way is None and s.solver.name == "RUNNING":
            under_way = (s.frame, s.crash_kind, s.server_error)
        if under_way is not None and s.solver.name in ("READY", "RESUMABLE", "FAILED"):
            ended = (s.solver.name, s.frame, s.crash_kind)
            break
        if under_way is None and outside.poll() is not None:
            break
        time.sleep(0.05)
    s = dh.facade.engine.state
    dh.record("outside_run_followed",
              under_way is not None and not under_way[1] and not under_way[2],
              {"under_way": under_way, "solver": s.solver.name, "update_status": pressed,
               "crash_kind": s.crash_kind, "error": (s.server_error or "")[:300],
               "outside_rc": outside.poll()})
    try:
        rc = outside.wait(timeout=60.0)
    except subprocess.TimeoutExpired:
        rc = None
    dh.record("outside_run_ended",
              ended is not None and ended[0] in ("READY", "RESUMABLE") and not ended[2]
              and ended[1] == FRAME_COUNT - 1 and rc == 0,
              {"ended": ended, "rc": rc})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
finally:
    if outside is not None and outside.poll() is None:
        os.killpg(outside.pid, signal.SIGKILL)
        outside.wait()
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
