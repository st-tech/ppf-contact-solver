# File: scenarios/bl_mcp_server_actions_vs_buttons.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel's server actions against the MCP tool that does the same, each
# run for real against the rig's own server, from the same state, with the
# state after each compared.
#
# ``bl_mcp_button_parity`` holds where a tool must refuse; here both are
# ACCEPTED, so a tool that drifts from its button (a missing step, an extra
# write, another status) is seen. Every pair starts from the state the other
# started from: the button first, then the tool after the same preparation.
#
#   A. status_and_gpus_and_kill_other -- Update Status, Refresh GPUs and Stop
#      Other Solvers (refused with no other solver) against update_remote_status,
#      refresh_solver_gpus and kill_other_solvers: same status, same error
#      state, nothing written to the scene.
#   B. fetch -- Fetch All Animation against fetch_animation: the same frames
#      fetched and the same caches.
#   C. update_params -- the button against update_params: the same status and
#      no error.
#   D. save_quit_resume_terminate -- Save and Quit, Resume and Terminate
#      against their tools, over a run slowed by PPF_STEP_DELAY_MS: the same
#      status after each, a checkpoint saved, the run ended short of its last
#      frame.
#   E. resume_from -- resume_simulation_from the latest checkpoint ends in the
#      state resume_simulation does.
#   F. delete_remote_data -- the button against delete_remote_data: the server
#      holds no data afterwards ("Waiting for Data") either way.
#
# A pinned plane keeps it small.

from __future__ import annotations

import re

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "150"}
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_status_and_gpus_and_kill_other",
    "B_fetch",
    "C_update_params",
    "D_save_quit_resume_terminate",
    "E_resume_from",
    "F_delete_remote_data",
)

# Registered as three scenarios (this one, ``_part2`` and ``_part3``), each
# building and running the scene once and then running its own sections, which
# do not use each other's results.
SECTIONS = (
    ("A", "B", "C"),
    ("D",),
    ("E", "F"),
)

# The run's length per share. Each frame costs about 0.6 s here (the 150 ms
# step delay and the solve), and a share needs only enough frames to stop a
# run past its third frame and still have frames left to run after it: D
# quits at frame 3 and checks the run ended short of its last; E resumes from
# the quit and runs to the end.
FRAMES_BY_SHARD = (24, 20, 14)

_DRIVER_BODY = r"""
import importlib
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_server_actions"
FRAMES = <<FRAMES>>
RUNNING = ("Simulation Running...", "Initializing...", "Loading Solver...")
ENDED = ("Ready to Run", "Resumable")


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    com = __import__(pkg + ".core.facade", fromlist=["communicator"]).communicator
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])

    plane = dh.reset_scene_to_pinned_plane(name="ActionSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "mcp_server_actions.blend")
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                       frame_rate=25, gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def tool(name, **arguments):
        # The registry answers an accepted call with a dict and a refusal
        # with status "error".
        try:
            answer = registry[name]["func"](dict(arguments))
        except Exception as exc:
            return {"ok": False, "text": type(exc).__name__ + ": " + str(exc)[:300]}
        if isinstance(answer, dict) and answer.get("status") == "error":
            return {"ok": False, "text": str(answer.get("message"))[:300]}
        return {"ok": True, "text": str(answer)[:300], "payload": answer}

    def button(op, **kwargs):
        try:
            res = op(**kwargs)
        except Exception as exc:
            return {"ok": False, "text": type(exc).__name__ + ": " + str(exc)[:300]}
        return {"ok": "CANCELLED" not in res, "text": str(res)}

    def payload(name):
        got = tool(name)
        return got.get("payload") if isinstance(got.get("payload"), dict) else {}

    def wait(predicate, timeout, step=0.2):
        waited = 0.0
        while waited < timeout:
            if predicate():
                return True
            waited += step
            yield step
        return predicate()

    def status():
        return com.info.status.value

    def snap():
        fetch = payload("get_fetch_status")
        remote = payload("get_remote_status")
        ckpt = payload("list_checkpoint_frames")
        caches = sorted(o.name for o in bpy.data.objects
                        if "ContactSolverCache" in o.modifiers)
        return {
            "status": status(),
            "error": bool(remote.get("error")),
            "server_error": bool(remote.get("server_error")),
            "fetched": fetch.get("fetched_count"),
            "unfetched": fetch.get("unfetched_count"),
            "caches": caches,
            "checkpoints": (ckpt.get("count") or 0) > 0,
        }

    def timeless(state):
        # How many frames had arrived when a run was stopped depends on when
        # the stop landed, not on how it was asked for.
        return {k: v for k, v in state.items() if k not in ("fetched", "unfetched")}

    def pair_check(name, first, second, extra=True, notes=None):
        ok = first == second and extra
        dh.record(name, ok, {"button": first, "tool": second, "notes": notes})

    def session():
        sent = tool("transfer_data")
        built = yield from wait(lambda: status() == "Ready to Run", 240.0)
        if not (sent["ok"] and built):
            raise RuntimeError("build: %r %s" % (sent, status()))
        started = tool("run_simulation")
        done = yield from wait(lambda: status() == "Ready to Run"
                               and (com.info.response or {}).get("frame", 0) >= FRAMES - 1, 240.0)
        if not (started["ok"] and done):
            raise RuntimeError("run: %r %s %r" % (started, status(), com.info.response))
        yield 1.0

        def run_slow():
            # Clear is refused while frames of the last run still arrive, so
            # it is asked again until it is taken.
            waited = 0.0
            cleared = tool("clear_local_animation")
            while not cleared["ok"] and waited < 30.0:
                waited += 0.5
                yield 0.5
                cleared = tool("clear_local_animation")
            yield 0.5
            return tool("run_simulation")

        def at_frame(n):
            # The response keeps the last run's frame until this run answers,
            # so only a status that says it is simulating counts.
            return (status() == "Simulation Running..."
                    and (com.info.response or {}).get("frame", 0) >= n)

        # ---- A: read-only actions ---------------------------------------
        before = snap()
        b1 = button(bpy.ops.solver.update_status)
        yield 1.0
        s_b = snap()
        t1 = tool("update_remote_status")
        yield 1.0
        s_t = snap()
        b2 = button(bpy.ops.ssh.refresh_gpu_devices)
        yield 1.5
        s_b2 = snap()
        t2 = tool("refresh_solver_gpus")
        yield 1.5
        s_t2 = snap()
        b3 = button(bpy.ops.solver.kill_other_solvers)
        t3 = tool("kill_other_solvers")
        dh.record("A_status_and_gpus_and_kill_other",
                  b1["ok"] == t1["ok"] and b2["ok"] == t2["ok"]
                  and b3["ok"] == t3["ok"] and not b3["ok"]
                  and before == s_b == s_t == s_b2 == s_t2,
                  {"before": before, "after_button": s_b, "after_tool": s_t,
                   "gpu_button": s_b2, "gpu_tool": s_t2,
                   "ok": [b1["ok"], t1["ok"], b2["ok"], t2["ok"], b3["ok"], t3["ok"]],
                   "kill": [b3["text"][:160], t3["text"][:160]]})

        # ---- B: fetch ---------------------------------------------------
        def fetched():
            p = payload("get_fetch_status")
            return p.get("last_fetch") is not None and (p.get("unfetched_count") == 0)

        bf = button(bpy.ops.solver.fetch_remote_data)
        ok1 = yield from wait(fetched, 120.0)
        yield 1.0
        for window in bpy.context.window_manager.windows:
            if window.screen and window.screen.is_animation_playing:
                with bpy.context.temp_override(window=window, screen=window.screen):
                    bpy.ops.screen.animation_cancel(restore_frame=False)
        s_fb = snap()
        cleared = tool("clear_local_animation")
        yield 0.5
        tf = tool("fetch_animation")
        ok2 = yield from wait(fetched, 120.0)
        yield 1.0
        for window in bpy.context.window_manager.windows:
            if window.screen and window.screen.is_animation_playing:
                with bpy.context.temp_override(window=window, screen=window.screen):
                    bpy.ops.screen.animation_cancel(restore_frame=False)
        s_ft = snap()
        pair_check("B_fetch", s_fb, s_ft,
                   extra=bf["ok"] and tf["ok"] and ok1 and ok2 and cleared["ok"]
                   and s_fb["fetched"] == FRAMES - 1,
                   notes={"button": bf["text"], "tool": tf["text"], "clear": cleared["text"]})

        # ---- C: update_params -------------------------------------------
        bu = button(bpy.ops.solver.update_params)
        yield 0.5
        okb = yield from wait(lambda: status() in ENDED, 60.0)
        s_ub = snap()
        tu = tool("update_params")
        yield 0.5
        okt = yield from wait(lambda: status() in ENDED, 60.0)
        s_ut = snap()
        pair_check("C_update_params", s_ub, s_ut,
                   extra=bu["ok"] and tu["ok"] and okb and okt and not s_ub["error"],
                   notes={"button": bu["text"], "tool": tu["text"]})

        # ---- D: save and quit, resume, terminate -------------------------
        trail = {}
        for who in ("button", "tool"):
            started = yield from run_slow()
            going = yield from wait(lambda: at_frame(3), 90.0)
            if who == "button":
                q = button(bpy.ops.solver.save_quit)
            else:
                q = tool("save_and_quit_simulation")
            quit_ = yield from wait(
                lambda: status() in ENDED and not com.frames_arriving(), 120.0)
            s_q = snap()
            frame_q = (com.info.response or {}).get("frame", 0)
            if who == "button":
                rs = button(bpy.ops.solver.resume)
            else:
                rs = tool("resume_simulation")
            on = yield from wait(lambda: at_frame(frame_q + 1), 90.0)
            if who == "button":
                tm = button(bpy.ops.solver.terminate)
            else:
                tm = tool("terminate_simulation")
            stopped = yield from wait(lambda: status() in ENDED, 120.0)
            s_t = snap()
            trail[who] = {
                "ok": all([started["ok"], going, q["ok"], quit_, rs["ok"], on,
                           tm["ok"], stopped]) and s_q["checkpoints"]
                      and frame_q < FRAMES - 1
                      and (com.info.response or {}).get("frame", 0) < FRAMES - 1,
                "quit": s_q, "end": s_t,
                "texts": [started["text"], q["text"], rs["text"], tm["text"]]}
        dh.record("D_save_quit_resume_terminate",
                  trail["button"]["ok"] and trail["tool"]["ok"]
                  and timeless(trail["button"]["quit"]) == timeless(trail["tool"]["quit"])
                  and timeless(trail["button"]["end"]) == timeless(trail["tool"]["end"]),
                  trail)

        # ---- E: resume_from the latest checkpoint -------------------------
        ends = {}
        for who in ("resume", "resume_from"):
            started = yield from run_slow()
            going = yield from wait(lambda: at_frame(3), 90.0)
            q = tool("save_and_quit_simulation")
            quit_ = yield from wait(
                lambda: status() in ENDED and not com.frames_arriving(), 120.0)
            frames = payload("list_checkpoint_frames").get("checkpoint_frames") or []
            frame_q = (com.info.response or {}).get("frame", 0)
            if who == "resume":
                rs = tool("resume_simulation")
            else:
                rs = tool("resume_simulation_from", frame=frames[-1] if frames else 1)
            on = yield from wait(lambda: at_frame(frame_q + 1), 90.0)
            done = yield from wait(lambda: status() in ENDED
                                   and (com.info.response or {}).get("frame", 0) >= FRAMES - 1, 180.0)
            flags = [started["ok"], going, q["ok"], quit_, rs["ok"], on, done]
            ends[who] = {"ok": all(flags), "flags": flags,
                         "end": snap(), "frames": frames, "text": rs["text"][:160],
                         "frame": (com.info.response or {}).get("frame")}
        dh.record("E_resume_from",
                  ends["resume"]["ok"] and ends["resume_from"]["ok"]
                  and timeless(ends["resume"]["end"]) == timeless(ends["resume_from"]["end"]), ends)

        # ---- F: delete_remote_data ----------------------------------------
        gone = {}
        for who in ("button", "tool"):
            if who == "tool":
                resent = tool("transfer_data")
                built = yield from wait(lambda: status() == "Ready to Run", 240.0)
                if not (resent["ok"] and built):
                    raise RuntimeError("rebuild: %r %s" % (resent, status()))
            if who == "button":
                d = button(bpy.ops.solver.delete_remote_data)
            else:
                d = tool("delete_remote_data")
            emptied = yield from wait(lambda: status() == "Waiting for Data", 60.0)
            gone[who] = {"ok": d["ok"] and emptied, "end": snap(), "text": d["text"][:160]}
        dh.record("F_delete_remote_data",
                  gone["button"]["ok"] and gone["tool"]["ok"]
                  and gone["button"]["end"] == gone["tool"]["end"], gone)

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            return None
        except Exception as exc:
            failed(exc)
            return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def _body(sections: tuple) -> str:
    """The driver body with only the sections in *sections*: each runs from its
    ``# ---- X:`` line to the next such line, or to the end of the session."""
    marks = list(re.finditer(r"^        # ---- ([A-F]):.*\n", _DRIVER_BODY, re.MULTILINE))
    end = _DRIVER_BODY.index("\n    steps = session()")
    out = _DRIVER_BODY[:marks[0].start()]
    for k, m in enumerate(marks):
        stop = marks[k + 1].start() if k + 1 < len(marks) else end
        if m.group(1) in sections:
            out += _DRIVER_BODY[m.start():stop]
    return out + _DRIVER_BODY[end:]


def build_driver(ctx: r.ScenarioContext, shard: int = 0) -> str:
    return dl.DRIVER_LIB + (
        _body(SECTIONS[shard])
        .replace("<<FRAMES>>", str(FRAMES_BY_SHARD[shard]))
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext, shard: int = 0) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        if name[0] not in SECTIONS[shard]:
            continue
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
