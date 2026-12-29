# File: scenarios/bl_mcp_queued_frames_guards_undo_reload.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Frames of a run that ended wait in the frame pump's queue (the pump is held,
# as in bl_mcp_staged_jobs_with_frames_queued). Meanwhile:
#
#   A. guards_refuse_and_write_nothing -- fetch, bake, clear, migrate, the
#      captures and the re-capture are refused, and the scene and the cache
#      folder are exactly as they were.
#   B. undo_with_frames_queued -- an undo leaves the queue alone, and the
#      frames land afterwards.
#   C. accept_after_landing -- Clear Local Animation is accepted once they did.
#   D. fetch_with_frames_queued_then_undo -- a Fetch All whose frames wait to
#      be applied, an undo, then the frames: the fetch ends as finished
#      (it held the scene struct the undo frees: "StructRNA of type Scene has
#      been removed"), and a second fetch is refused meanwhile.
#   E. fetch_with_frames_queued_then_open_mainfile -- opening a file drops the
#      frames of the scene left and writes none into the file opened.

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
    "A_guards_refuse_and_write_nothing",
    "B_undo_with_frames_queued",
    "C_accept_after_landing",
    "D_fetch_with_frames_queued_then_undo",
    "E_fetch_with_frames_queued_then_open_mainfile",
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
PROJECT = "mcp_queued_frames_guards"
FRAMES = 30


def mark(msg):
    print("[queued_frames_guards] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    plane = dh.reset_scene_to_pinned_plane(name="ResumeSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.save_blend(PROBE_DIR, "mcp_queued_frames_guards.blend")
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

    def remote():
        st = yield from call("get_remote_status")
        p = st["payload"]
        return {"status": p.get("current_status"),
                "frame": (p.get("server_response") or {}).get("frame"),
                "error": p.get("error")}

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

    def snapshot():
        # What the scene and the cache folder hold, read from Blender itself.
        import os
        scene = bpy.context.scene
        rows = []
        for obj in bpy.data.objects:
            for mod in obj.modifiers:
                rows.append((obj.name, mod.name, mod.type,
                             getattr(mod, "filepath", None),
                             getattr(mod, "frame_start", None)))
        files = {}
        base = os.path.dirname(bpy.data.filepath)
        for root_dir, _dirs, names in os.walk(base):
            for n in names:
                if n.endswith(".pc2"):
                    p = os.path.join(root_dir, n)
                    files[os.path.relpath(p, base)] = os.path.getsize(p)
        state = dh.groups.get_addon_data(scene).state
        return {"mods": sorted(rows, key=repr), "files": files,
                "fetched": list(state.convert_fetched_frames_to_list()),
                "frame": scene.frame_current, "start": scene.frame_start,
                "end": scene.frame_end}

    client = importlib.import_module(pkg + ".core.client")
    progress = importlib.import_module(pkg + ".core.encode_progress")
    real_apply = client.apply_animation
    hold = {"on": True}

    def held_apply(*args, **kwargs):
        if hold["on"] and not progress.is_active():
            return None
        return real_apply(*args, **kwargs)

    def in_window():
        return bpy.context.temp_override(
            window=bpy.context.window_manager.windows[0])

    def undo():
        with in_window():
            if bpy.ops.ed.undo.poll():
                bpy.ops.ed.undo()
                return True
        return False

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
            hold["on"] = True
            settled, st, seen = yield from wait_remote(
                lambda s: s["status"] in ENDED or s["error"], 240.0)
            started = yield from call("run_simulation")
            if not (settled and started["ok"]):
                return False, {"settled": settled, "seen": seen[-3:],
                               "run": started["text"][:300]}
            going, st, seen = yield from wait_remote(
                lambda s: s["status"] in RUNNING and (s["frame"] or 0) >= 4, 120.0)
            if not going:
                return False, {"run_seen": seen[-5:]}
            queued, waited = False, 0.0
            while waited < 60.0:
                queued = yield from frames_arriving()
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
            return bool(saved["ok"] and quit_ and arriving), {
                "saved": saved["text"][:200], "end": st, "arriving": arriving}

        def landed(timeout=60.0):
            # The pump is let go; the queue empties and the fetch ends.
            hold["on"] = False
            waited = 0.0
            while waited < timeout:
                if not (yield from frames_arriving()):
                    return True
                yield 0.3
                waited += 0.35
            return False

        # ---- A: the guards refuse and write nothing ---------------------
        ready, why = yield from ended_with_frames_queued()
        before = snapshot()
        uuid = {g["name"]: g["uuid"] for g in
                (yield from call("get_active_groups"))["payload"]["groups"]}
        refusals = {}
        for tool, args in (
                ("fetch_animation", {}), ("bake_all_animation", {}),
                ("clear_local_animation", {}), ("migrate_pc2_cache", {}),
                ("remove_stale_caches", {}),
                ("capture_static_deformation",
                 {"group_uuid": uuid["Cloth"], "object_name": plane.name}),
                ("recapture_all_deformations", {})):
            refusals[tool] = yield from call(tool, args)
        after = snapshot()
        still = yield from frames_arriving()
        dh.record("A_guards_refuse_and_write_nothing",
                  ready and still and before == after
                  and all(r_["answered"] and not r_["ok"]
                          for k, r_ in refusals.items()
                          if k != "remove_stale_caches"),
                  {"premise": why, "same": before == after,
                   "refusals": {k: (v["ok"], v["text"][:160])
                                for k, v in refusals.items()}})

        # ---- B: an undo with frames queued -----------------------------
        with in_window():
            bpy.ops.ed.undo_push(message="probe")
        extra = dh.api.solver.create_group("Extra", "SHELL")
        with in_window():
            bpy.ops.ed.undo_push(message="probe2")
        did = undo()
        did2 = undo()
        mid = yield from frames_arriving()
        ok_land = yield from landed()
        snap_b = snapshot()
        fs = yield from call("get_fetch_status")
        mods = [m for m in snap_b["mods"] if m[2] in ("MESH_CACHE",)
                or "Cache" in m[1]]
        dh.record("B_undo_with_frames_queued",
                  ready and did and mid and ok_land and bool(snap_b["fetched"])
                  and bool(mods) and bool(snap_b["files"]),
                  {"undone": [did, did2], "still_queued": mid,
                   "landed": ok_land, "snap": snap_b,
                   "fetch_status": fs["payload"]})

        # ---- C: the guards accept once the frames landed ----------------
        cleared = yield from call("clear_local_animation")
        snap_c = snapshot()
        dh.record("C_accept_after_landing",
                  cleared["ok"] and not snap_c["fetched"]
                  and not snap_c["files"],
                  {"clear": cleared["text"], "snap": snap_c})

        def fetch_with_frames_queued():
            # Fetch All (the run's frames are on the server) with the pump
            # held: its frames queue, the fetch waits for them to be applied.
            hold["on"] = True
            started = yield from call("fetch_animation")
            queued, waited = False, 0.0
            while waited < 60.0:
                st = yield from call("get_fetch_status")
                p = st["payload"]
                queued = bool(p.get("frames_arriving"))
                if queued and p.get("last_fetch") is None:
                    yield 1.0
                    break
                yield 0.4
                waited += 0.5
            return bool(started["ok"] and queued), {
                "fetch": started["text"][:200], "queued": queued}

        # ---- D: a Fetch All with its frames queued, then an undo ---------
        ready, why = yield from fetch_with_frames_queued()
        before = snapshot()
        with in_window():
            bpy.ops.ed.undo_push(message="probe")
        dh.api.solver.create_group("Extra2", "SHELL")
        with in_window():
            bpy.ops.ed.undo_push(message="probe2")
        undone = undo()
        refused = yield from call("fetch_animation")
        mid = yield from frames_arriving()
        ok_land = yield from landed()
        snap_d = snapshot()
        fs = yield from call("get_fetch_status")
        last = fs["payload"].get("last_fetch") or {}
        dh.record("D_fetch_with_frames_queued_then_undo",
                  ready and undone and mid and not refused["ok"] and ok_land
                  and len(snap_d["fetched"]) >= 3 and bool(snap_d["files"])
                  and last.get("level") == "INFO",
                  {"premise": why, "undone": undone, "queued": mid,
                   "second_fetch": refused["text"][:200], "snap": snap_d,
                   "fetch_status": fs["payload"]})

        # ---- E: a Fetch All with its frames queued, then a file load -----
        cleared = yield from call("clear_local_animation")
        ready, why = yield from fetch_with_frames_queued()
        blend = bpy.data.filepath
        bpy.ops.wm.open_mainfile(filepath=blend)
        ok_land = yield from landed(40.0)
        snap_e = snapshot()
        fs = yield from call("get_fetch_status")
        rs = yield from remote()
        dh.record("E_fetch_with_frames_queued_then_open_mainfile",
                  cleared["ok"] and ready and ok_land and not snap_e["fetched"]
                  and not snap_e["files"] and not snap_e["mods"],
                  {"premise": why, "landed": ok_land, "snap": snap_e,
                   "fetch_status": fs["payload"], "remote": rs})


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
