# File: scenarios/bl_live_frame_end_tracking.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The timeline's Start and End are the user's. A run and Fetch All raise End to
# hold the fetched frames and never lower it (commit 92546e18 added the
# tracking), and never write Start.
#
# The buttons are pressed from a timer, so a run's live frames reach the scene
# through the frame pump and Fetch All runs as its modal operator.
#
# Subtests, over runs of 12 frames:
#   A. live_frames_keep_longer_end: End 40, Run. End reads 40 throughout.
#   B. fetch_all_keeps_longer_end: End 40, Fetch All. End reads 40.
#   C. live_frames_extend_shorter_end: Clear Local Animation, End 4, Run. End
#         never falls, ends at the last fetched frame, 12, and stays there.
#   D. fetch_all_extends_shorter_end: End 4, Fetch All. End reads 12.
#   E. start_is_kept: Start is 3, later than the Starting Frame, before each of
#         the four actions above, and reads 3 throughout each.
#   F. fetch_all_plays_from_start: Fetch All takes the playhead to Start 3, and
#         never to a frame before it.

from __future__ import annotations

import os

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# A step delay, so live frames arrive over several polls rather than all at
# once, and End is read while it can still move.
KNOBS = {"PPF_STEP_DELAY_MS": "300"}

BACKENDS = ("real",)

# The frame pump and the Fetch All modal need Blender's event loop.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 12
# One End past the run's last frame and one short of it.
LONG_END = 40
SHORT_END = 4
# The user's Start, later than the Starting Frame (1).
USER_START = 3
STARTS = []
BEGAN = []
PLAYED = []


def in_viewport():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(window=window, area=area, region=region)


def enabled(name):
    category, op = name.split(".")
    with in_viewport():
        return getattr(getattr(bpy.ops, category), op).poll()


def press(name):
    # A button press: refused here if the panel would draw it greyed out.
    category, op = name.split(".")
    if not enabled(name):
        raise RuntimeError(f"{name} is greyed out")
    with in_viewport():
        verdict = getattr(getattr(bpy.ops, category), op)("INVOKE_DEFAULT")
    if "CANCELLED" in verdict:
        raise RuntimeError(f"{name} was cancelled")
    dh.log(f"pressed {name}")


def until(what, done, timeout, ends=None):
    # Hand the main thread back until `done()` holds, noting End each time.
    deadline = time.monotonic() + timeout
    while not done():
        STARTS.append(int(bpy.context.scene.frame_start))
        if ends is not None:
            ends.append(int(bpy.context.scene.frame_end))
        if time.monotonic() > deadline:
            state = dh.facade.engine.state
            raise RuntimeError(
                f"waited {timeout}s for {what}: phase={state.phase.name} "
                f"solver={state.solver.name} frame={state.frame} "
                f"error={state.error!r} busy={dh.com.busy()} "
                f"arriving={dh.com.frames_arriving()} fetched="
                f"{sorted(dh.groups.get_addon_data(bpy.context.scene).state.convert_fetched_frames_to_list())}")
        yield 0.05
    STARTS.append(int(bpy.context.scene.frame_start))
    if ends is not None:
        ends.append(int(bpy.context.scene.frame_end))


def settled(root):
    # The run's last frame is on the scene and nothing is still applying. A
    # live fetch takes the newest frame each time, so a loaded host leaves
    # gaps before it, which Fetch All fills.
    fetched = root.state.convert_fetched_frames_to_list()
    return (FRAME_COUNT - 1 in fetched
            and dh.facade.engine.state.solver.name
            not in ("STARTING", "RUNNING", "SAVING")
            and not dh.com.busy() and not dh.com.frames_arriving())


def run_and_follow(root, ends):
    bpy.context.scene.frame_start = USER_START
    press("solver.run")
    yield from until("the run and its live frames", lambda: settled(root),
                     180.0, ends)


def fetch_all(root):
    scene = bpy.context.scene
    scene.frame_start = USER_START
    scene.frame_set(scene.frame_end)

    # The apply shows each batch's newest frame before playback starts, and
    # that may lie before Start, so only playback is read.
    def began(scene, *_args):
        BEGAN.append(int(scene.frame_current))

    def note(scene, *_args):
        if any(w.screen.is_animation_playing
               for w in bpy.context.window_manager.windows):
            PLAYED.append(int(scene.frame_current))

    bpy.app.handlers.animation_playback_pre.append(began)
    bpy.app.handlers.frame_change_post.append(note)
    press("solver.fetch_remote_data")
    # Fetch All starts playback once it has set the range.
    yield from until("Fetch All to finish",
                     lambda: bpy.context.screen.is_animation_playing
                     or any(w.screen.is_animation_playing
                            for w in bpy.context.window_manager.windows), 60.0)
    with in_viewport():
        bpy.ops.screen.animation_cancel(restore_frame=False)
    bpy.app.handlers.frame_change_post.remove(note)
    bpy.app.handlers.animation_playback_pre.remove(began)


def session():
    scene = bpy.context.scene
    plane = dh.reset_scene_to_pinned_plane(name="LiveFrameEndMesh")
    dh.save_blend(PROBE_DIR, "live_frame_end.blend")
    root = dh.configure_state(project_name="live_frame_end_tracking",
                              frame_count=FRAME_COUNT)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    pin = cloth.create_pin(plane.name, "AllPin")
    pin.move_by(delta=(0.1, 0.0, 0.0), frame_start=1, frame_end=FRAME_COUNT - 1,
                transition="LINEAR")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    yield from until("Transfer to be enabled",
                     lambda: enabled("solver.transfer"), 90.0)
    press("solver.transfer")
    yield from until("the build to end and Run to be enabled",
                     lambda: enabled("solver.run"), 120.0)

    scene.frame_end = LONG_END
    ends = []
    yield from run_and_follow(root, ends)
    dh.record("A_live_frames_keep_longer_end",
              set(ends) == {LONG_END},
              {"expected": LONG_END, "seen": sorted(set(ends))})

    scene.frame_end = LONG_END
    yield from fetch_all(root)
    dh.record("B_fetch_all_keeps_longer_end", scene.frame_end == LONG_END,
              {"expected": LONG_END, "frame_end": scene.frame_end})

    press("solver.clear_animation")
    yield from until("Run to be enabled again",
                     lambda: enabled("solver.run"), 60.0)
    assert not len(root.state.fetched_frame), "the animation was not cleared"
    scene.frame_end = SHORT_END
    ends = []
    yield from run_and_follow(root, ends)
    steps_up = all(a <= b for a, b in zip(ends, ends[1:]))
    dh.record("C_live_frames_extend_shorter_end",
              steps_up and ends[0] >= SHORT_END and ends[-1] == FRAME_COUNT,
              {"expected_last": FRAME_COUNT, "never_fell": steps_up,
               "first": ends[:1], "seen": sorted(set(ends))})

    scene.frame_end = SHORT_END
    yield from fetch_all(root)
    dh.record("D_fetch_all_extends_shorter_end",
              scene.frame_end == FRAME_COUNT,
              {"expected": FRAME_COUNT, "frame_end": scene.frame_end})

    dh.record("E_start_is_kept", set(STARTS[STARTS.index(USER_START):]) == {USER_START},
              {"expected": USER_START, "seen": sorted(set(STARTS))})
    dh.record("F_fetch_all_plays_from_start",
              bool(BEGAN) and set(BEGAN) == {USER_START}
              and all(f >= USER_START for f in PLAYED),
              {"expected_start": USER_START, "began_at": BEGAN,
               "least_played": min(PLAYED, default=None)})


def failed(exc):
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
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


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    repo_root = REPO_ROOT_POSIX
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", repo_root)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in ("A_live_frames_keep_longer_end",
                 "B_fetch_all_keeps_longer_end",
                 "C_live_frames_extend_shorter_end",
                 "D_fetch_all_extends_shorter_end",
                 "E_start_is_kept",
                 "F_fetch_all_plays_from_start"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
