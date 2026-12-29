# File: scenarios/bl_mcp_staged_jobs_with_frames_queued.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Update Params, Transfer and Run, admitted while the frames of the run just
# ended are still queued (they replace that run), are not ended by the frame
# pump's own writes.
#
# Each of them encodes the scene a slice per tick and ends, sending nothing,
# with "The scene was edited while preparing" when the scene changes between
# two slices. The pump writes every frame it applies (the cache files, the
# mesh cache modifier) between two slices, so a run that ended with frames
# still waiting made the click end with that message, as Resume did (see
# bl_mcp_resume_waits_for_frames). Resume is refused meanwhile; these three
# stay admitted, so the pump holds its writes until the encode is over.
#
# The pump is held (its apply does nothing) from the run's start, so the
# run's frames are certainly queued when it is saved and stopped; the hold is
# let go the moment an encode of the scene begins, so whatever the pump
# writes while the encode runs falls between its slices at any pace.
#
#   A. update_params_with_frames_queued -- goes ahead, the pump wrote nothing
#      during its encode.
#   B. transfer_with_frames_queued -- the same, and the build completes.
#   C. run_with_frames_queued -- the same, and the solver runs.
#   D. other_jobs_with_frames_queued -- fetch_animation, bake_all_animation,
#      clear_local_animation and terminate_simulation are each refused with
#      a reason, and the pump's frames stay queued (nothing is written).
#   E. the_same_job_from_two_clients -- two run_simulation calls at once:
#      exactly one is accepted, the other is refused with the panel's reason.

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
    "A_update_params_with_frames_queued",
    "B_transfer_with_frames_queued",
    "C_run_with_frames_queued",
    "D_other_jobs_with_frames_queued",
    "E_the_same_job_from_two_clients",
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
PROJECT = "mcp_staged_jobs_frames_queued"
FRAMES = 30


def mark(msg):
    print("[staged_jobs_frames_queued] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    plane = dh.reset_scene_to_pinned_plane(name="ResumeSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "mcp_staged_jobs_frames_queued.blend")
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

    def call_together(name, count, arguments=None, timeout=60.0):
        # *count* calls of one tool posted at the same moment, by as many
        # clients (threads, each its own request).
        boxes, threads = [], []
        for _ in range(count):
            body, headers = mcp_build("tools/call",
                                      {"name": name, "arguments": arguments or {}},
                                      call.n)
            call.n += 1
            box = {}
            boxes.append(box)
            threads.append(threading.Thread(
                target=lambda b=body, h=headers, x=box: x.update(
                    resp=mcp_post(url, b, h, timeout=timeout)), daemon=True))
        for t in threads:
            t.start()
        waited = 0.0
        while any(t.is_alive() for t in threads) and waited < timeout + 2.0:
            waited += 0.05
            yield 0.05
        rows = []
        for box in boxes:
            envelope = mcp_parse(box.get("resp"))
            res = envelope.get("result") or {}
            rows.append({"ok": "result" in envelope and not res.get("isError"),
                         "answered": bool(envelope),
                         "text": ((res.get("content") or [{}])[0].get("text", "")
                                  if res else str(envelope.get("error")))[:400]})
        return rows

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
        def ended_with_frames_queued():
            # Run with the pump held, save and stop: frames wait. A phase
            # that ended badly (the old pump wrote frames into the scene)
            # must not decide the next one's premise: settle, clear what was
            # applied, then start again.
            hold["on"] = True
            settled, st, seen = yield from wait_remote(
                lambda s: s["status"] in ENDED or s["error"], 240.0)
            cleared = yield from call("clear_local_animation")
            started = yield from call("run_simulation")
            if not (settled and started["ok"]):
                return False, {"settled": settled, "seen": seen[-3:],
                               "cleared": cleared["text"][:150],
                               "run": started["text"][:300]}
            going, st, seen = yield from wait_remote(
                lambda s: s["status"] in RUNNING and (s["frame"] or 0) >= 4, 120.0)
            if not going:
                return False, {"run_seen": seen[-5:]}
            # The frames the run produced reach the pump's queue on the add-on's
            # own fetch cadence, which a loaded box slows: stop only once some
            # are IN THE QUEUE (held, so they stay), not at a frame count the
            # server alone reached, and not while one is merely downloading.
            # frames_arriving() also counts a live fetch in flight, which ends
            # with nothing queued once the server is gone: run 49711495299 saw
            # it true before the save and false after the quit, and the
            # premise of check E failed with no frame waiting.
            queued = False
            waited = 0.0
            while waited < 60.0:
                queued = bool(dh.com.has_pending_animation_frames())
                if queued:
                    break
                yield 0.5
                waited += 0.55
            if not queued:
                return False, {"no_frames_reached_the_pump_in_60s": True}
            saved = yield from call("save_and_quit_simulation")
            quit_, st, seen_q = yield from wait_remote(
                lambda s: s["status"] in ENDED, 120.0)
            arriving = yield from frames_arriving()
            hold["encodes"] = 0
            return bool(saved["ok"] and quit_ and arriving), {
                "saved": saved["text"][:200], "end": st, "arriving": arriving}

        def settle_remote(predicate, what):
            ok, st, seen = yield from wait_remote(
                lambda s: predicate(s) or s["error"], 240.0)
            return ok and not st["error"], {"what": what, "end": st,
                                            "seen": seen[-5:]}

        # ---- A: update_params ------------------------------------------
        ready, why = yield from ended_with_frames_queued()
        updated = yield from call("update_params")
        after_a = yield from remote()
        writes = hold["encodes"]
        dh.record("A_update_params_with_frames_queued",
                  ready and updated["ok"] and not after_a["error"]
                  and writes == 0,
                  {"premise": why, "update": updated["text"],
                   "after": after_a, "pump_calls_during_encode": writes})

        # ---- B: transfer_data ------------------------------------------
        ready, why = yield from ended_with_frames_queued()
        sent = yield from call("transfer_data")
        writes = hold["encodes"]
        built, detail = yield from settle_remote(
            lambda s: s["status"] == "Ready to Run", "transfer")
        dh.record("B_transfer_with_frames_queued",
                  ready and sent["ok"] and built and writes == 0,
                  {"premise": why, "transfer": sent["text"], "build": detail,
                   "pump_calls_during_encode": writes})

        # ---- C: run_simulation -----------------------------------------
        ready, why = yield from ended_with_frames_queued()
        started = yield from call("run_simulation")
        writes = hold["encodes"]
        going, st, seen_r = yield from wait_remote(
            lambda s: (s["status"] in RUNNING and s["frame"] is not None)
            or s["error"], 120.0)
        stop = yield from call("terminate_simulation")
        stopped, st2, _ = yield from wait_remote(
            lambda s: s["status"] not in RUNNING, 120.0)
        dh.record("C_run_with_frames_queued",
                  ready and started["ok"] and going and not st["error"]
                  and writes == 0 and stop["ok"] and stopped,
                  {"premise": why, "run": started["text"], "seen": seen_r[-6:],
                   "terminate": stop["text"], "end": st2,
                   "pump_calls_during_encode": writes})

        # ---- D: other jobs refused while the frames wait ----------------
        ready, why = yield from ended_with_frames_queued()
        refusals = {}
        for tool in ("fetch_animation", "bake_all_animation",
                     "clear_local_animation", "terminate_simulation"):
            refusals[tool] = yield from call(tool)
        still = yield from frames_arriving()
        dh.record("D_other_jobs_with_frames_queued",
                  ready and still and hold["encodes"] == 0
                  and all(r_["answered"] and not r_["ok"]
                          for r_ in refusals.values()),
                  {"premise": why, "still_arriving": still,
                   "refusals": {k: v["text"][:240] for k, v in refusals.items()},
                   "pump_calls_during_encode": hold["encodes"]})

        # ---- E: the same job from two clients at once --------------------
        ready, why = yield from ended_with_frames_queued()
        both = yield from call_together("run_simulation", 2)
        going, st, seen_e = yield from wait_remote(
            lambda s: (s["status"] in RUNNING and s["frame"] is not None)
            or s["error"], 120.0)
        stop = yield from call("terminate_simulation")
        stopped, st2, _ = yield from wait_remote(
            lambda s: s["status"] not in RUNNING, 120.0)
        accepted = [b for b in both if b["ok"]]
        refused_ = [b for b in both if not b["ok"]]
        dh.record("E_the_same_job_from_two_clients",
                  ready and len(accepted) == 1 and len(refused_) == 1
                  and refused_[0]["answered"] and going and not st["error"]
                  and stop["ok"] and stopped,
                  {"premise": why, "replies": both, "seen": seen_e[-4:],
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
