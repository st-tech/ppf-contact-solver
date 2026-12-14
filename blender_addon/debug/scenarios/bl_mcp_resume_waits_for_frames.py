# File: scenarios/bl_mcp_resume_waits_for_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Resume is refused while the frames of the run it continues are still on
# their way onto the objects, and goes ahead once they have landed.
#
# Resume encodes the scene a slice per tick to check it has not drifted, and
# the end of that check refuses a scene that was edited between two slices.
# The frame pump writes each frame it applies (the cache files, the mesh
# cache modifier) between two such slices: a run that ended Resumable with
# frames still waiting to be applied, the normal state of a slow machine or
# a big scene, made the click end with "The scene was edited while
# preparing" (the gate's bl_mcp_real_solve_runtime, D, under load), and the
# tools that write the caches are documented as refused until
# frames_arriving is false.
#
# The pump is held (its apply does nothing) from the run's start, so the
# run's frames are certainly queued when it is saved and stopped; the hold is
# let go the moment an encode of the scene begins, so a Resume taken at that
# point has the pump write between its slices, whatever the machine's pace.
#
#   A. resume_refused_while_frames_arrive -- resume_simulation and
#      resume_simulation_from answer a refusal that names the frames, and
#      no encode starts.
#   B. resume_goes_ahead_once_frames_landed -- with the pump let go and
#      frames_arriving false, resume_simulation runs the solver past the
#      saved frame.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "120"}
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_resume_refused_while_frames_arrive",
    "B_resume_goes_ahead_once_frames_landed",
)

_DRIVER_BODY = r"""
import faulthandler
import importlib
import sys as _sys
import traceback

faulthandler.enable(file=_sys.stdout, all_threads=True)
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_resume_waits_for_frames"
FRAMES = 30


def mark(msg):
    print("[resume_waits_for_frames] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    plane = dh.reset_scene_to_pinned_plane(name="ResumeSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "mcp_resume_waits_for_frames.blend")
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                              frame_rate=25, gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def call(name, arguments=None, timeout=60.0):
        body, headers = mcp_build("tools/call",
                                  {"name": name, "arguments": arguments or {}},
                                  call.n)
        call.n += 1
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(resp=mcp_post(url, body, headers, timeout=timeout)),
            daemon=True)
        thread.start()
        waited = 0.0
        while thread.is_alive() and waited < timeout + 2.0:
            waited += 0.05
            yield 0.05
        envelope = mcp_parse(box.get("resp"))
        res = envelope.get("result") or {}
        return {"ok": "result" in envelope and not res.get("isError"),
                "answered": bool(envelope),
                "payload": mcp_tool_payload(envelope) if "result" in envelope else {},
                "text": ((res.get("content") or [{}])[0].get("text", "")
                         if res else str(envelope.get("error")))[:400]}
    call.n = 100

    def remote():
        st = yield from call("get_remote_status")
        p = st["payload"]
        return {"status": p.get("current_status"),
                "frame": (p.get("server_response") or {}).get("frame"),
                "error": p.get("error"), "server_error": p.get("server_error"),
                "start_refusal": p.get("start_refusal")}

    def wait_remote(predicate, timeout, every=0.2):
        waited, seen = 0.0, []
        while waited < timeout:
            st = yield from remote()
            if not seen or seen[-1] != st:
                seen.append(st)
            if predicate(st):
                return True, st, seen
            waited += every + 0.05
            yield every
        return False, st, seen

    RUNNING = ("Simulation Running...", "Initializing...", "Loading Solver...")
    ENDED = ("Ready to Run", "Resumable")

    def frames_arriving():
        st = yield from call("get_fetch_status")
        return bool(st["payload"].get("frames_arriving"))

    client = importlib.import_module(pkg + ".core.client")
    progress = importlib.import_module(pkg + ".core.encode_progress")
    real_apply = client.apply_animation
    hold = {"on": True, "encodes": 0, "applied_in_encode": 0}

    def held_apply(*args, **kwargs):
        # The pump's apply: nothing is written while the hold is on, which
        # an encode of the scene lifts, so the frames land between its slices.
        if hold["on"] and not progress.is_active():
            return None
        if progress.is_active():
            hold["encodes"] += 1
        return real_apply(*args, **kwargs)

    def session():
        sent = yield from call("transfer_data")
        built, st, seen = yield from wait_remote(
            lambda s: s["status"] == "Ready to Run" or s["error"], 240.0)
        if not built or st["error"]:
            raise RuntimeError("build: %r %r" % (sent, seen[-5:]))
        client.apply_animation = held_apply
        try:
            yield from session_held()
        finally:
            client.apply_animation = real_apply

    def session_held():
        started = yield from call("run_simulation")
        going, st, seen = yield from wait_remote(
            lambda s: s["status"] in RUNNING and (s["frame"] or 0) >= 4, 120.0)
        if not going:
            raise RuntimeError("run: %r %r" % (started, seen[-5:]))
        saved = yield from call("save_and_quit_simulation")
        quit_, st, seen_q = yield from wait_remote(
            lambda s: s["status"] in ENDED, 120.0)
        frame_saved = st["frame"] or 0
        arriving = yield from frames_arriving()
        checkpoints = yield from call("list_checkpoint_frames")

        # ---- A: refused while the frames are still arriving -------------
        hold["encodes"] = 0
        refused = yield from call("resume_simulation")
        checkpoint = (checkpoints["payload"].get("checkpoint_frames") or [0])[-1]
        refused_from = yield from call("resume_simulation_from",
                                       {"frame": checkpoint})
        after = yield from remote()
        dh.record("A_resume_refused_while_frames_arrive",
                  quit_ and saved["ok"] and arriving
                  and (checkpoints["payload"].get("count") or 0) > 0
                  and refused["answered"] and not refused["ok"]
                  and "frames" in refused["text"]
                  and refused_from["answered"] and not refused_from["ok"]
                  and "frames" in refused_from["text"]
                  and after["status"] in ENDED and hold["encodes"] == 0,
                  {"saved": saved["text"][:200], "arriving": arriving,
                   "frame_saved": frame_saved,
                   "checkpoints": checkpoints["payload"],
                   "resume": refused["text"], "resume_from": refused_from["text"],
                   "after": after, "encodes": hold["encodes"]})

        # ---- B: the frames land, then Resume goes ahead -----------------
        hold["on"] = False
        waited = 0.0
        while waited < 120.0:
            if not (yield from frames_arriving()):
                break
            waited += 0.25
            yield 0.2
        landed = not (yield from frames_arriving())
        resumed = yield from call("resume_simulation")
        on, st, seen_r = yield from wait_remote(
            lambda s: s["status"] in RUNNING and (s["frame"] or 0) > frame_saved,
            120.0)
        stop = yield from call("terminate_simulation")
        stopped, st2, _ = yield from wait_remote(
            lambda s: s["status"] not in RUNNING, 120.0)
        dh.record("B_resume_goes_ahead_once_frames_landed",
                  landed and resumed["ok"] and on and stop["ok"] and stopped,
                  {"landed": landed, "resumed": resumed["text"], "seen": seen_r[-6:],
                   "terminate": stop["text"], "end": st2})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            importlib.import_module(pkg + ".mcp.mcp_server").stop_mcp_server()
        except Exception:
            pass
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + (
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
