# File: scenarios/bl_live_run_responsive.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A run watched the way an artist watches it: Blender's own event loop
# drives everything, and the driver only looks.
#
# Every other live scenario holds the main thread and pumps PollTick, tick
# and apply_animation by hand, so none of them can see what the add-on does
# to the interface while a run is going: the persistent poll timer, the Run
# operator's modal, the frame pump and the panel redraws never fire there.
# This one presses the Run button's own operator, hands the main thread
# back (DEFERRED in blender_harness) and samples from a timer until the run
# has ended and its frames are applied.
#
# Checks:
#   A. run_completes_under_the_event_loop
#         The Run operator starts the run and the event loop alone carries
#         it to its last frame.
#   B. interface_stays_responsive
#         The sampling timer asks to be called every 20 ms. A main thread
#         held by the add-on shows as a late call, so the gaps between
#         calls while the run is going measure what an artist feels as a
#         frozen interface: the longest one and the median are bounded.
#   C. status_is_refreshed_through_the_run
#         The status the panel draws (Realtime Statistics come with it)
#         keeps moving: the longest wait for the solver's frame to change
#         while it runs is bounded, and so is the median.
#   E. cache_files_are_opened_once_per_run
#         The cache files are opened on the main thread a fixed number of times
#         per object, however many frames the run applies.
#   D. mesh_follows_the_run
#         Frames are fetched and applied during the run, not after it. A
#         large scene cannot show every frame, so what is bounded is how
#         long a frame newer than the one on screen has been waiting.

from __future__ import annotations

import json

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# A window to watch: one step per frame, a quarter second each, so the run
# lasts long enough for cadences to be measured.
KNOBS = {"PPF_STEP_DELAY_MS": "250"}

BACKENDS = ("real",)

# The measurements are of time, so the scenario runs alone.
NOT_PARALLELIZABLE = True

# Everything it measures is Blender's event loop at work, so it is left out
# where Blender runs without one (PPF_BLENDER_HEADLESS=1, the Windows CI
# leg). What it guards is not platform code: the count of cache file opens
# and the frame pump's budget are the same Python on every platform.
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
FRAME_COUNT = 16
SAMPLE_S = 0.02
# Small on purpose: this runs in CI. Twenty objects are enough for a cache
# file reopened on every frame to show, in the count and in the gaps.
N_OBJECTS = 20
OPEN_COST_S = 0.005

# The bounds. The frame pump gives the interface back every tick, so the
# usual gap is well under a tick and its budget (0.15 s); the longest is
# the tick that also moves the scene to a new frame, which Blender
# evaluates in one piece. Measured here: 0.05 s usual, 0.18 s longest.
# With every cache file reopened and synced per frame, and frames applied
# back to back, the gaps on an artist's scene were seconds long.
MAX_GAP_S = 0.6
MEDIAN_GAP_S = 0.2
# A status a second old is not live. Nor is a mesh that
# trails the solver by more than a few seconds; the first frame of a run
# also creates every cache file and its modifier, so the worst case is
# allowed more than the usual one.
# A status is asked for four times a second, on a worker that also brings
# each live frame, so an answer usually lands every half second or so.
MAX_STATUS_WAIT_S = 2.0
MEDIAN_STATUS_WAIT_S = 1.0
MEDIAN_STALE_S = 0.5
MAX_STALE_S = 9.0
# Most frames are shown while the run goes. The first one creates every
# cache file, which costs the opens counted below, and the frames the
# solver writes meanwhile are passed over; after it, a fetch that finds the
# last frame still being applied goes out as soon as that apply is through.
# Measured on the GPU runners in two CI runs: 11 and 10 frames were shown live
# of 16, so a bound of FRAME_COUNT - 5 had no margin. FRAME_COUNT - 7 still
# fails a mesh that jumps to the end of the run (the staleness bounds below
# say how late each frame may be).
MIN_LIVE_FRAMES = FRAME_COUNT - 7
# A cache file and a statistics file per object, each created, closed and
# opened once when the run's first frame lands, and then kept. Not a count
# that grows with the frames: what does is one file for the whole scene
# (the statistics manifest, read once per frame).
OPENS_PER_OBJECT = 4
OPENS_PER_FRAME = 2


# THE BOX IS NOT THE ADD-ON'S TO ANSWER FOR. Every bound below is in seconds
# of a Blender that has the box to itself: 0.05 s is the usual gap between two
# calls of the 20 ms timer, and a run's frames reach the mesh a few tenths of
# a second after the solver reports them. On a box shared with other work (a
# gate runs the rig beside other test steps) the same Blender, running the
# same code, took 0.35 s for the median gap and showed one frame live of
# fifteen, and passed alone four times in four. So the same timer is sampled
# for BASELINE_S before the run is started, with every area redrawn at each call
# as a run redraws them and nothing of the add-on's at work, and the time bounds
# are multiplied by how many times slower than USUAL_GAP_S that gap is. The
# redraw is what counts: an idle Blender draws nothing, and on a loaded box its
# timer is still called on time (0.02 s) while a redraw by software GL takes
# 0.2 s and more. The factor is never less than 1, so an idle box keeps
# the bounds above). A main thread the add-on holds for seconds still fails
# them, and the factor is reported with every check.
BASELINE_S = 2.0
USUAL_GAP_S = 0.05


def percentile(xs, q):
    if not xs:
        return None
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def watch_run(dh, opens):
    facade = dh.facade
    runner = facade.runner
    com = dh.com
    window = bpy.context.window_manager.windows[0]
    ui_state = dh.groups.get_addon_data(bpy.context.scene).state
    st = {
        "t0": time.monotonic(), "last": None, "gaps": [],
        "frame": 0, "frame_t": None, "frame_waits": [], "stale": [],
        "seen": {}, "applied_t": {}, "applied_before_end": None,
        "saw_active": False, "ended_t": None, "max_frame": 0,
        "statuses": [], "baseline": [], "slow": 1.0, "verdict": [],
        "started": False,
    }

    def start_run(now):
        base = st["baseline"]
        st["slow"] = max(1.0, (percentile(base, 0.5) or 0.0) / USUAL_GAP_S)
        with bpy.context.temp_override(window=window):
            st["verdict"] = bpy.ops.solver.run()
        dh.log("run button: " + str(sorted(st["verdict"])))
        st["started"] = True
        st["t0"] = time.monotonic()
        st["last"] = None

    def finish(reason):
        slow = st["slow"]
        verdict = st["verdict"]
        gaps = st["gaps"]
        delays = [st["applied_t"][f] - st["seen"][f]
                  for f in st["applied_t"] if f in st["seen"]]
        waits = st["frame_waits"]
        s = facade.engine.state
        with runner._anim_lock:
            applied = runner._anim_applied
        dh.record(
            "A_run_completes_under_the_event_loop",
            reason == "done" and st["saw_active"]
            and st["max_frame"] >= FRAME_COUNT - 1,
            {"ended": reason, "solver": s.solver.name,
             "max_frame": st["max_frame"], "applied": applied,
             "objects": N_OBJECTS,
             "run_s": st["ended_t"] and round(st["ended_t"] - st["t0"], 2),
             "run_button": sorted(verdict), "statuses": st["statuses"],
             "error": s.error},
        )
        max_gap = max(gaps) if gaps else None
        p95 = percentile(gaps, 0.95)
        med_gap = percentile(gaps, 0.5)
        dh.record(
            "B_interface_stays_responsive",
            bool(gaps) and max_gap <= MAX_GAP_S * slow
            and med_gap <= MEDIAN_GAP_S * slow,
            {"samples": len(gaps), "asked_s": SAMPLE_S, "box_slowdown": slow,
             "max_gap_s": max_gap and round(max_gap, 3),
             "p95_gap_s": p95 and round(p95, 3),
             "median_gap_s": gaps and round(percentile(gaps, 0.5), 3),
             "gaps_over_200ms": sum(1 for g in gaps if g > 0.2),
             "bounds": [MAX_GAP_S * slow, MEDIAN_GAP_S * slow]},
        )
        max_wait = max(waits) if waits else None
        med_wait = percentile(waits, 0.5)
        dh.record(
            "C_status_is_refreshed_through_the_run",
            len(waits) >= 5 and max_wait <= MAX_STATUS_WAIT_S * slow
            and med_wait <= MEDIAN_STATUS_WAIT_S * slow,
            {"frame_changes": len(waits), "box_slowdown": slow,
             "max_wait_s": max_wait and round(max_wait, 3),
             "median_wait_s": med_wait and round(med_wait, 3),
             "bounds": [MAX_STATUS_WAIT_S * slow,
                        MEDIAN_STATUS_WAIT_S * slow]},
        )
        stale = st["stale"]
        med_stale = percentile(stale, 0.5)
        max_stale = max(stale) if stale else None
        live = st["applied_before_end"] or 0
        # The solver steps at its own pace (250 ms) while the box slows both
        # the first frame, which creates every cache file, and each apply
        # after it, so the frames shown live fall with the square of the
        # slowdown; a box five times slower shows none of a four-second run.
        # What the staleness bounds say of a mesh that jumps to the end of
        # the run is scaled with the box too, and still holds.
        min_live = int(MIN_LIVE_FRAMES / (slow * slow))
        dh.record(
            "D_mesh_follows_the_run",
            live >= min_live and bool(stale)
            and med_stale <= MEDIAN_STALE_S * slow
            and max_stale <= MAX_STALE_S * slow,
            {"frames_applied_live": live, "frames": st["max_frame"],
             "box_slowdown": slow,
             "median_stale_s": med_stale is not None and round(med_stale, 3),
             "max_stale_s": max_stale and round(max_stale, 3),
             "median_apply_delay_s": delays and round(percentile(delays, 0.5), 3),
             "bounds": [min_live, MEDIAN_STALE_S * slow, MAX_STALE_S * slow]},
        )
        dh.record(
            "E_cache_files_are_opened_once_per_run",
            0 < opens[0] <= (OPENS_PER_OBJECT * N_OBJECTS
                             + OPENS_PER_FRAME * FRAME_COUNT),
            {"opens_on_main_thread": opens[0], "objects": N_OBJECTS,
             "frames_applied": applied,
             "bound": (OPENS_PER_OBJECT * N_OBJECTS
                       + OPENS_PER_FRAME * FRAME_COUNT)},
        )
        return None

    def tick():
        now = time.monotonic()
        if not st["started"]:
            if st["last"] is not None:
                st["baseline"].append(now - st["last"])
            st["last"] = now
            for area in window.screen.areas:
                area.tag_redraw()
            if now - st["t0"] >= BASELINE_S:
                start_run(now)
            return SAMPLE_S
        s = facade.engine.state
        name = s.solver.name
        active = name in ("STARTING", "RUNNING", "SAVING")
        if active:
            st["saw_active"] = True
        status = com.info.status.name
        if not st["statuses"] or st["statuses"][-1] != status:
            st["statuses"].append(status)
        # B: only while the run is going, which is when an artist waits.
        if st["last"] is not None and active:
            st["gaps"].append(now - st["last"])
        st["last"] = now
        # C: the status the panel draws moves when the solver's frame does.
        frame = int(s.frame or 0)
        if frame != st["frame"]:
            if st["frame_t"] is not None and name == "RUNNING":
                st["frame_waits"].append(now - st["frame_t"])
            st["frame"], st["frame_t"] = frame, now
        # D: when each frame was first reported, and when it was applied.
        st["max_frame"] = max(st["max_frame"], frame)
        for f in range(1, frame + 1):
            st["seen"].setdefault(f, now)
        with runner._anim_lock:
            queued = len(runner._anim_frames)
        fetched = sorted(item.value for item in ui_state.fetched_frame)
        for f in fetched:
            st["applied_t"].setdefault(f, now)
        applied = len(fetched)
        newest = fetched[-1] if fetched else 0
        # How long a frame newer than the one on screen has been there.
        if active and newest + 1 in st["seen"]:
            st["stale"].append(now - st["seen"][newest + 1])
        ended = st["saw_active"] and name in ("READY", "RESUMABLE", "FAILED")
        if ended and st["ended_t"] is None:
            st["ended_t"] = now
            st["applied_before_end"] = applied
        if (ended and queued == 0 and not getattr(com, "applying", False)
                and now - st["ended_t"] > 1.0):
            return finish("done")
        if now - st["t0"] > 90.0:
            return finish("timeout")
        return SAMPLE_S

    return tick


try:
    dh = DriverHelpers(pkg, result)
    # MANY OBJECTS ON A DISK WHERE OPENING A FILE COSTS, which is where a
    # frozen interface shows. Applying a frame writes one cache file per
    # object (and one statistics file) on the main thread. On an artist's
    # Windows machine with an antivirus scanning on access, opening such a
    # file, writing a frame and closing it was measured at 1.8 ms, at 13 ms
    # while each write was also synced, and opening a statistics file again
    # only to read it at 24 ms; a write to a file already open cost
    # 0.02 ms. The rig's disk is fast, so that cost is put back on every
    # open of a cache file on the main thread, for reading or writing, and
    # the opens are counted: a file opened once per frame instead of once
    # per run is the regression this scenario is for.
    import threading
    opens = [0]

    def slow_open(path, mode="r", *a, **k):
        if threading.current_thread() is threading.main_thread():
            opens[0] += 1
            time.sleep(OPEN_COST_S)
        return open(path, mode, *a, **k)

    for name in ("cache_files", "pc2", "statistics_cache"):
        __import__(pkg + ".core." + name, fromlist=["open"]).open = slow_open

    dh.reset_scene_to_pinned_plane(name="Responsive000")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    planes = []
    for i in range(N_OBJECTS):
        bpy.ops.mesh.primitive_plane_add(
            size=0.08, location=(0.1 * (i % 5), 0.1 * (i // 5), 0.0))
        plane = bpy.context.active_object
        plane.name = "Responsive%03d" % i
        vg = plane.vertex_groups.new(name="AllPin")
        vg.add(list(range(len(plane.data.vertices))), 1.0, "REPLACE")
        planes.append(plane)
    dh.save_blend(PROBE_DIR, "live_run_responsive.blend")
    root = dh.configure_state(project_name="live_run_responsive",
                              frame_count=FRAME_COUNT)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for plane in planes:
        cloth.add(plane.name)
        pin = cloth.create_pin(plane.name, "AllPin")
        pin.move_by(delta=(0.0, 0.0, 0.2), frame_start=1,
                    frame_end=FRAME_COUNT - 1, transition="LINEAR")
    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="responsive:build")
    assert dh.facade.engine.state.solver.name in ("READY", "RESUMABLE"), (
        dh.facade.engine.state.solver.name, dh.facade.engine.state.error)
    DEFERRED = watch_run(dh, opens)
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 400.0))
    if err is not None:
        return err
    checks = result.get("checks", {})
    verdict = r.report_named_checks(checks)
    # The measurements are the point of this scenario, so they are reported
    # on a pass too: a cadence that drifts toward its bound shows here
    # before it fails.
    for name, info in sorted(checks.items()):
        verdict.setdefault("notes", []).append(
            f"  {name}: {json.dumps(info.get('details'))}")
    return verdict
