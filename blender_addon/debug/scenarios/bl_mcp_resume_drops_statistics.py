# File: scenarios/bl_mcp_resume_drops_statistics.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The statistics tools after a Resume, on a real run.
#
# A Resume rewrites the frames after its checkpoint, and the record of
# fetched frames drops them (get_fetch_status). The statistics cache is
# written along with the frames a fetch brings, so what it holds must be a
# subset of what the record holds, plus the starting frame (the solver's
# frame 0, the rest values, which no fetch lists). Before the fix the
# resumed run's manifest was the same as the earlier run's, so nothing
# cleared the cache: get_object_statistics_series listed every frame of the
# run before, those the resumed run had not reached or its live fetch had
# skipped among them, and get_object_statistics answered for them with the
# earlier run's values.
#
# A sheet pinned at two corners, slowed by PPF_STEP_DELAY_MS, a checkpoint at
# frame 6 of 14. Every verdict reads the series and the record in the same
# step, so a frame cannot land between the two reads.
#
#   A. complete_after_fetch -- after the run and a Fetch All, the series
#      lists every frame and the record every frame after the first.
#   B. resume_from_drops_the_tail -- as soon as resume_simulation_from(6) has
#      taken the run up and the record is trimmed, the series lists no frame
#      the record does not, and none past the checkpoint's.
#   C. plain_resume_drops_the_tail -- the same for resume_simulation after
#      the resumed run ended and a Fetch All filled the record again.
#   D. record_trims_drop_statistics -- the effects that trim the record
#      (DoKeepFetchedUpTo, which adopts a run resumed from the one the frames
#      are of) drop the statistics of the frames they drop, and
#      DoClearFetchedRecord (a run adopted from outside) drops them all,
#      and a Fetch All brings them back.
#   E. rename_drops_statistics -- a project renamed over MCP
#      (set_scene_parameters) moves the connection and clears the record,
#      and the statistics of the project left go with it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "60"}
# The frame pump and the engine's poll run on Blender's timers.
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_complete_after_fetch",
    "B_resume_from_drops_the_tail",
    "C_plain_resume_drops_the_tail",
    "D_record_trims_drop_statistics",
    "E_rename_drops_statistics",
)

_DRIVER_BODY = r"""
import importlib
import time
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "resume_drops_statistics"
FRAMES = 14
CHECKPOINT = 6
NAME = "StatSheet"


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    reg = importlib.import_module(pkg + ".mcp.decorators").get_handler_registry()
    facade = importlib.import_module(pkg + ".core.facade")
    effects = importlib.import_module(pkg + ".core.effects")
    com = importlib.import_module(pkg + ".core.client").communicator

    plane = dh.reset_scene_to_pinned_plane(name=NAME)
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "resume_drops_statistics.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                       frame_rate=25, gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def tool(name, args=None):
        try:
            reply = reg[name]["func"](dict(args or {}))
        except Exception as exc:
            return {"ok": False, "text": "EXCEPTION %s: %s" % (type(exc).__name__, exc),
                    "payload": {}}
        return {"ok": reply.get("status") != "error",
                "text": str(reply.get("message", reply))[:300], "payload": reply}

    def until(predicate, timeout):
        waited = 0.0
        while waited < timeout:
            if predicate():
                return True
            waited += 0.02
            yield 0.02
        return False

    def both():
        # The series and the record, read in one step.
        series = tool("get_object_statistics_series",
                      {"object_name": NAME, "channel": "SPEED"})
        fetch = tool("get_fetch_status")["payload"]
        frames = [s["frame"] for s in series["payload"].get("samples") or []]
        return frames, list(fetch.get("fetched_frames") or [])

    def subset(frames, fetched):
        return sorted(set(frames) - {1} - set(fetched))

    def idle():
        return (not com.busy() and not com.frames_arriving()
                and com.info.status.value in ("Ready to Run", "Resumable"))

    def fetch_all():
        sent = tool("fetch_animation")
        done = yield from until(
            lambda: sent["ok"] and idle() and len(both()[1]) == FRAMES - 1, 120.0)
        return sent, done

    def resume_check(sent):
        # The first step at which the record has been trimmed by the Resume.
        trimmed = yield from until(
            lambda: len(both()[1]) < FRAMES - 1, 60.0)
        frames, fetched = both()
        return trimmed, frames, fetched

    def session():
        tool("set_save_checkpoint_frames", {"frames": [CHECKPOINT]})
        sent = tool("transfer_data")
        built = yield from until(
            lambda: com.info.status.value == "Ready to Run" and not com.busy(), 240.0)
        started = tool("run_simulation")
        ended = yield from until(
            lambda: started["ok"] and idle() and (com.info.response or {}).get("frame", 0) >= FRAMES - 1,
            240.0)
        if not (sent["ok"] and built and started["ok"] and ended):
            raise RuntimeError("run: %r %r %r %r" % (sent, built, started, ended))
        yield 0.5
        fetch, fetched_all = yield from fetch_all()
        frames, record = both()
        dh.record("A_complete_after_fetch",
                  fetch["ok"] and fetched_all
                  and frames == list(range(1, FRAMES + 1))
                  and record == list(range(2, FRAMES + 1)),
                  {"fetch": fetch["text"], "series": frames, "record": record})

        # ---- B: resume from the checkpoint ---------------------------
        listed = tool("list_checkpoint_frames")["payload"].get("checkpoint_frames")
        resumed = tool("resume_simulation_from", {"frame": CHECKPOINT})
        trimmed, frames, record = yield from resume_check(resumed)
        extra = subset(frames, record)
        dh.record("B_resume_from_drops_the_tail",
                  listed == [CHECKPOINT] and resumed["ok"] and trimmed
                  and not extra and max(frames) <= max(record + [1]),
                  {"checkpoints": listed, "resume": resumed["text"],
                   "series": frames, "record": record,
                   "statistics_without_a_fetched_frame": extra})
        ended = yield from until(
            lambda: idle() and (com.info.response or {}).get("frame", 0) >= FRAMES - 1,
            240.0)
        yield 0.5
        fetch, fetched_all = yield from fetch_all()

        # ---- C: plain resume -----------------------------------------
        resumed = tool("resume_simulation")
        trimmed, frames, record = yield from resume_check(resumed)
        extra = subset(frames, record)
        dh.record("C_plain_resume_drops_the_tail",
                  ended and fetched_all and resumed["ok"] and trimmed
                  and not extra and max(frames) <= max(record + [1]),
                  {"resume": resumed["text"], "series": frames, "record": record,
                   "statistics_without_a_fetched_frame": extra})
        yield from until(
            lambda: idle() and (com.info.response or {}).get("frame", 0) >= FRAMES - 1,
            240.0)
        yield 0.5
        fetch, fetched_all = yield from fetch_all()

        # ---- D: the effects that trim the record ---------------------
        full_before, record_before = both()
        runner = facade.runner
        runner.execute(effects.DoKeepFetchedUpTo(frame=3, run="adopted"))
        kept_series, kept_record = both()
        runner.execute(effects.DoClearFetchedRecord())
        cleared = tool("get_object_statistics_series",
                       {"object_name": NAME, "channel": "SPEED"})
        cleared_frames = [s["frame"] for s in cleared["payload"].get("samples") or []]
        refetch, refetched = yield from fetch_all()
        again, again_record = both()
        dh.record("D_record_trims_drop_statistics",
                  full_before == list(range(1, FRAMES + 1))
                  and kept_record == [2, 3, 4]
                  and kept_series == [1, 2, 3, 4]
                  and cleared_frames == []
                  and refetch["ok"] and refetched
                  and again == list(range(1, FRAMES + 1)),
                  {"before": full_before, "kept_series": kept_series,
                   "kept_record": kept_record, "cleared": cleared_frames,
                   "cleared_text": cleared["text"], "refetch": refetch["text"],
                   "after": again})

        # ---- E: the project is renamed -------------------------------
        renamed = tool("set_scene_parameters", {"project_name": PROJECT + "_b"})
        record_after = tool("get_fetch_status")["payload"].get("fetched_frames")
        series_after = tool("get_object_statistics_series",
                            {"object_name": NAME, "channel": "SPEED"})
        samples_after = [s["frame"] for s in series_after["payload"].get("samples") or []]
        dh.record("E_rename_drops_statistics",
                  renamed["ok"] and com.project_name == PROJECT + "_b"
                  and record_after == [] and samples_after == [],
                  {"rename": renamed["text"], "project": com.project_name,
                   "record": record_after, "series": samples_after,
                   "series_text": series_after["text"]})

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


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
