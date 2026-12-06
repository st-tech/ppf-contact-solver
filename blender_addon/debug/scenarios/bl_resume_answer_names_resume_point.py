# File: scenarios/bl_resume_answer_names_resume_point.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A resume from frame K reports frame K until the resumed run writes past it,
# and the add-on fetches none of the earlier run's frames after K.
#
# Background: the resumed solver discards every frame past K once its scene is
# initialized, and writes them again. Until then those files are the earlier
# run's. The server's answer to the resume named the earlier run's last frame,
# and the add-on, which fetches the frame an answer names while a run is on,
# downloaded that frame of the earlier run and recorded it as fetched. The
# solver's first status record of a resumed run also said frame 0, which the
# add-on reads as "count the frames on disk", and those were the earlier
# run's too.
#
#   A. answer_names_resume_point: the answer to the resume names frame K, not
#      the earlier run's last. The add-on fetches the frame each answer names
#      while the run is on, so the first live fetch after the resume asks for
#      the frame the answer named (several answers can land in one tick, so
#      the engine state alone may never show it).
#   B. live_fetches_follow_resumed_run: every live fetch made after the resume
#      asks for a frame at or before K, or one the resumed run has written.
#      A fetch for a later frame reads the earlier run's file, or none once
#      the solver has discarded it.
#
# A 10-frame pinned plane with auto-save every 2 frames (checkpoints at the odd
# frames) runs to its end once, then resumes from frame 3.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The resumed run must still be short of the earlier run's last frame when the
# add-on acts on the answer to the resume, or check B cannot tell a fetch of
# that frame from one of the resumed run's own: this scene, undelayed, runs
# its six resumed frames before the add-on's first fetch. 300 ms a step keeps
# frame 9 about two seconds away.
KNOBS = {"PPF_STEP_DELAY_MS": "300"}

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import glob
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>


try:
    FRAME_COUNT = 10
    RESUME_AT = 3

    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="ResumeAnswerMesh")
    dh.save_blend(PROBE_DIR, "resume_answer.blend")
    root = dh.configure_state(project_name="resume_answer", frame_count=FRAME_COUNT)
    root.state.auto_save = True
    root.state.auto_save_interval = 2
    root.state.keep_states = 0

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    pin = cloth.create_pin(plane.name, "AllPin")
    pin.move_by(delta=(0.5, 0.0, 0.0), frame_start=1, frame_end=8,
                transition="LINEAR")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="resume-answer:build")
    dh.run_and_wait(timeout=90.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=20.0)
    dh.settle_idle(timeout=15.0)
    last_frame = dh.facade.engine.state.frame
    saved = dh.com.saved_state_frames()
    dh.log(f"first run: frame={last_frame} saved={saved}")
    if RESUME_AT not in saved or last_frame <= RESUME_AT:
        raise RuntimeError(f"no checkpoint at {RESUME_AT} below the last frame: "
                           f"saved={saved} frame={last_frame}")

    output_dir = os.path.join(dh.facade.engine.state.remote_root, "session", "output")
    runner = dh.facade.runner
    reads = []
    original = runner._do_fetch_frames

    def watched(root_, frame_count, fetched, only_latest, *a, **kw):
        if only_latest:
            target = frame_count
            if target < 1:
                found = [int(os.path.basename(p)[5:-4])
                         for p in glob.glob(os.path.join(output_dir, "vert_*.bin"))]
                target = max(found, default=0)
            path = os.path.join(output_dir, f"vert_{target}.bin")
            mtime = os.path.getmtime(path) if os.path.isfile(path) else None
            reads.append((target, mtime))
        return original(root_, frame_count, fetched, only_latest, *a, **kw)

    runner._do_fetch_frames = watched
    resumed_at = time.time()
    time.sleep(0.05)
    dh.com.resume(context=bpy.context, from_frame=RESUME_AT)
    deadline = time.time() + 90.0
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = dh.facade.engine.state
        if s.starting_poll_guard == 0 and s.solver.name in ("READY", "RESUMABLE", "FAILED"):
            break
        time.sleep(0.05)
    dh.settle_idle(timeout=15.0)
    runner._do_fetch_frames = original

    dh.record(
        "answer_names_resume_point",
        bool(reads) and reads[0][0] == RESUME_AT,
        {"first_fetch": reads[0] if reads else None, "resume_at": RESUME_AT,
         "earlier_last_frame": last_frame},
    )
    ahead = [(f, m) for f, m in reads
             if f > RESUME_AT and (m is None or m < resumed_at)]
    dh.record(
        "live_fetches_follow_resumed_run",
        bool(reads) and not ahead,
        {"ahead_of_resumed_run": ahead[:10], "reads": reads[:20]},
    )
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
