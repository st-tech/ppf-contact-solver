# File: scenarios/bl_mcp_real_solve_runtime.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A real run driven over MCP through an add-on reload, a save, a resume and a
# termination, with Blender's own event loop running the operators and timers
# as it does for an artist. Every request goes over HTTP; every verdict is
# read back from Blender or from the solver's own status.
#
# A pinned sheet, slowed by PPF_STEP_DELAY_MS so each phase can be acted on
# while the run goes.
#
#   A. reload_mid_run_keeps_the_mcp_url -- the add-on is reloaded while the
#      run goes (the debug panel's full reload); afterwards the MCP server
#      answers on the same URL.
#   B. reload_mid_run_reports_offline -- right after the reload,
#      get_remote_status and get_connection_info say the connection is gone,
#      not that a run is ready, and get_fetch_status still lists the frames
#      applied before it (and any the live fetch applied while the reload
#      was under way), each with its cache on disk.
#   C. reconnect_finds_the_same_run -- connect over MCP: the run the reload
#      left going is reported again, it reaches its last frame, and
#      fetch_animation brings every frame.
#   D. save_quit_then_resume -- after clear_local_animation and a new run,
#      save_and_quit_simulation ends it with a checkpoint
#      list_checkpoint_frames names, and resume_simulation runs on past it.
#   E. update_params_refused_while_running_then_terminate -- update_params is
#      refused during the resumed run, which terminate_simulation then ends
#      short of its last frame.
#   F. update_params_after_the_run -- taken once the run has ended, and the
#      upload ends with no error.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "120"}
# Its subject is the event loop running the add-on's timers and modals
# across a reload, so it is left out where Blender runs --background (the
# Windows CI leg).
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_reload_mid_run_keeps_the_mcp_url",
    "B_reload_mid_run_reports_offline",
    "C_reconnect_finds_the_same_run",
    "D_save_quit_then_resume",
    "E_update_params_refused_while_running_then_terminate",
    "F_update_params_after_the_run",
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
PROJECT = "mcp_real_solve_runtime"
FRAMES = 30


def mark(msg):
    print("[real_solve_runtime] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    plane = dh.reset_scene_to_pinned_plane(name="RuntimeSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "mcp_real_solve_runtime.blend")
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
                         if res else str(envelope.get("error")
                                         or (box.get("resp") or {}).get("error")))[:400]}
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

    def wait_fetch(timeout=120.0):
        waited = 0.0
        while waited < timeout:
            st = yield from call("get_fetch_status")
            p = st["payload"]
            if p.get("last_fetch") is not None:
                return p
            waited += 0.25
            yield 0.2
        return p

    def wait_frames_landed(timeout=120.0):
        waited = 0.0
        while waited < timeout:
            st = yield from call("get_fetch_status")
            if not st["payload"].get("frames_arriving"):
                return True
            waited += 0.25
            yield 0.2
        return False

    def stop_playback():
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen and screen.is_animation_playing:
                with bpy.context.temp_override(window=window, screen=screen):
                    bpy.ops.screen.animation_cancel(restore_frame=False)

    def kept_and_on_disk(frames_before, fetch_after, caches_after):
        # The frames applied before the reload are still listed. The live
        # fetch goes on until the reload unregisters the add-on, so a frame
        # or two more may land in between; any listed frame must have its
        # cache on disk.
        after = fetch_after["payload"].get("fetched_frames") or []
        if not after:
            return frames_before == []
        # The live fetch takes the newest frame on its own cadence, so on a
        # loaded box it skips some, before the reload is asked for and
        # between then and the unregister (2, 3, 4, 6). The list only has
        # to keep what it had and grow in frame order.
        return (after[:len(frames_before)] == frames_before
                and after == sorted(set(after))
                and caches_after["payload"].get("missing_pc2_paths") == [])

    def session():
        sent = yield from call("transfer_data")
        built, st, seen = yield from wait_remote(
            lambda s: s["status"] == "Ready to Run" or s["error"], 240.0)
        if not built or st["error"]:
            raise RuntimeError("build: %r %r" % (sent, seen[-5:]))
        started = yield from call("run_simulation")
        going, st, seen = yield from wait_remote(
            lambda s: s["status"] in RUNNING and (s["frame"] or 0) >= 3, 120.0)
        if not going:
            raise RuntimeError("run: %r %r" % (started, seen[-5:]))
        before_fetch = yield from call("get_fetch_status")
        frames_before = before_fetch["payload"].get("fetched_frames") or []

        # ---- A, B: reload while the run goes ---------------------------
        mark("reload")
        reload_mod = importlib.import_module(pkg + ".core.reload_server")
        outcome = {}
        reload_mod.ReloadServer().perform_full_reload(
            on_success=lambda: outcome.update(done=True),
            on_error=lambda phase, exc: outcome.update(error="%s: %s" % (phase, exc)))
        waited = 0.0
        while not outcome and waited < 30.0:
            waited += 0.1
            yield 0.1

        # The main thread is held past the server restart register() put off,
        # so this driver's next tick finds both due: the worst order, taken
        # every time and not only on a loaded box.
        def hold_main_thread():
            time.sleep(1.5)
            return None

        bpy.app.timers.register(hold_main_thread, first_interval=0.0)
        yield 1.0
        yield from mcp_wait_reload_settled(pkg)
        # Asked on the main thread, in the tick the wait ended on: a restart
        # still to run cannot run before this answers.
        try:
            socket.create_connection(("127.0.0.1", port), timeout=5.0).close()
            listening = True
        except OSError:
            listening = False
        mark("reloaded %r" % (outcome,))
        after = yield from remote()
        info = yield from call("get_connection_info")
        fetch_after = yield from call("get_fetch_status")
        caches_after = yield from call("get_cache_status")
        dh.record("A_reload_mid_run_keeps_the_mcp_url",
                  outcome.get("done") and listening
                  and info["answered"] and info["ok"],
                  {"outcome": outcome, "listening": listening,
                   "info": info["text"][:300]})
        connected = (info["payload"].get("connection_status") or {}).get("connected")
        dh.record("B_reload_mid_run_reports_offline",
                  after["status"] not in ENDED + RUNNING and connected is False
                  and kept_and_on_disk(frames_before, fetch_after, caches_after),
                  {"remote": after, "connected": connected,
                   "missing_pc2": caches_after["payload"].get("missing_pc2_paths"),
                   "connection": info["payload"].get("connection_status"),
                   "fetched_before": frames_before,
                   "fetched_after": fetch_after["payload"].get("fetched_frames")})

        # ---- C: connect again over MCP ---------------------------------
        joined = yield from call("connect")
        back, st, seen = yield from wait_remote(
            lambda s: s["status"] in RUNNING + ENDED, 60.0)
        ended, last, seen2 = yield from wait_remote(
            lambda s: s["status"] in ENDED and (s["frame"] or 0) >= FRAMES - 1, 240.0)
        yield 1.0
        fetch = yield from call("fetch_animation")
        status = yield from wait_fetch()
        stop_playback()
        start = status.get("fetched_frames") or [0]
        dh.record("C_reconnect_finds_the_same_run",
                  joined["ok"] and back and ended and fetch["ok"]
                  and (status.get("last_fetch") or {}).get("level") == "INFO"
                  and status.get("fetched_count") == FRAMES - 1
                  and status.get("unfetched_count") == 0,
                  {"connect": joined["text"][:200], "seen": (seen + seen2)[-8:],
                   "fetch": fetch["text"][:200],
                   "status": {k: status.get(k) for k in
                              ("fetched_count", "unfetched_count", "last_fetch")}})

        # ---- D: save and quit, then resume -----------------------------
        cleared = yield from call("clear_local_animation")
        restarted = yield from call("run_simulation")
        going, st, seen = yield from wait_remote(
            lambda s: s["status"] in RUNNING and (s["frame"] or 0) >= 4, 120.0)
        saved = yield from call("save_and_quit_simulation")
        quit_, st, seen_q = yield from wait_remote(
            lambda s: s["status"] in ENDED, 120.0)
        frame_saved = st["frame"] or 0
        # The run's last frames land after it has ended; Resume is refused
        # while they do, so it waits for get_fetch_status to say they have.
        landed = yield from wait_frames_landed()
        checkpoints = yield from call("list_checkpoint_frames")
        resumed = yield from call("resume_simulation")
        on, st, seen_r = yield from wait_remote(
            lambda s: s["status"] in RUNNING and (s["frame"] or 0) > frame_saved, 120.0)
        dh.record("D_save_quit_then_resume",
                  cleared["ok"] and restarted["ok"] and going and saved["ok"] and quit_
                  and landed and frame_saved < FRAMES - 1
                  and (checkpoints["payload"].get("count") or 0) > 0
                  and resumed["ok"] and on,
                  {"cleared": cleared["text"][:200], "restarted": restarted["text"][:200],
                   "saved": saved["text"][:200], "frame_saved": frame_saved,
                   "checkpoints": checkpoints["payload"], "resumed": resumed["text"][:200],
                   "seen": (seen_q + seen_r)[-8:]})

        # ---- E: refused while running, then terminate -------------------
        refused = yield from call("update_params")
        still, st, _ = yield from wait_remote(lambda s: s["status"] in RUNNING, 10.0)
        stop = yield from call("terminate_simulation")
        stopped, st, seen_t = yield from wait_remote(
            lambda s: s["status"] not in RUNNING, 120.0)
        dh.record("E_update_params_refused_while_running_then_terminate",
                  not refused["ok"] and refused["answered"] and still
                  and stop["ok"] and stopped and (st["frame"] or 0) < FRAMES - 1,
                  {"update": refused["text"][:300], "terminate": stop["text"][:200],
                   "end": st, "seen": seen_t[-6:]})

        # ---- F: update_params once the run has ended --------------------
        yield 1.0
        updated = yield from call("update_params")
        done, st, seen_u = yield from wait_remote(
            lambda s: s["status"] in ENDED + ("Waiting for Build", "Waiting for Data")
            or s["error"], 120.0)
        dh.record("F_update_params_after_the_run",
                  updated["ok"] and done and not st["error"] and not st["server_error"],
                  {"update": updated["text"][:300], "end": st, "seen": seen_u[-6:]})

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
