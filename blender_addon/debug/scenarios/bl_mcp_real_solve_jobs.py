# File: scenarios/bl_mcp_real_solve_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The add-on's timer jobs over a real solve, driven over MCP while other
# calls and edits land between their ticks: Clear Local Animation, undo,
# leaving the group, a rename, Save As, a scene switch and an object delete.
# Every verdict is read back from Blender (modifiers, PC2 files on disk,
# shape keys, group membership, the fetched-frame record, the job status).
#
# One scene holds four pinned SHELL sheets, each in a group of its own (a bake
# takes its object out of its group, so each bake check has a sheet to
# spend), a STATIC floor and a STATIC paddle whose shape key is animated, so
# that it has a deformation to capture.
#
#   A. solve_fetched -- capture the paddle, transfer, run and fetch: every
#      sheet moves and has its PC2 file on disk.
#   B. clear_waits_for_render -- clear_local_animation while Render Animation
#      plays the caches is refused, naming the render, and every sheet keeps
#      its cache and the fetched record; Run stays greyed by the animation
#      (local_animation_blocks_run) while the Clear button is greyed by the
#      render, and so are clear_solver and the scripting API's solver.clear(),
#      with every group kept. The render then finishes every frame. Before
#      the fix all three were accepted and the render went on over a scene
#      with no solve.
#   C. clear_waits_for_capture -- the same during a STATIC capture.
#   D. bake_then_undo -- a bake of S1 refuses clear_local_animation; an undo
#      ends it: S1 has no shape key, keeps its cache and stays in its group.
#   E. bake_then_left_group -- S2 taken out of its group over MCP while it
#      bakes: the bake stops naming it and writes no shape key.
#   F. bake_then_scene_switch -- another scene made active while S4 bakes:
#      the bake finishes on the scene it started on, and the other scene's
#      add-on data is left alone.
#   G. render_then_undo -- an undo between two rendered frames: the render
#      ends (finished or failed, never left running) and the scene keeps its
#      output path and returns to its frame.
#   H. clear_accepted_when_idle -- with no job left, clear_local_animation
#      removes S1's modifier and PC2 file, empties the fetched record and
#      puts the timeline on the starting frame.
#   I. fetch_then_scene_switch -- fetch_animation refuses
#      clear_local_animation while it fetches; another scene made active
#      meanwhile receives nothing, and the fetch completes once the first
#      scene is back.
#   J. bake_all_then_delete -- the object being baked by bake_all_animation
#      is deleted between two ticks: the job ends, its outcome is recorded,
#      and no group lists the deleted object.
#   K. bake_then_rename_and_save_as -- S3 renamed and the file saved under a
#      new name in another folder while it bakes: the bake finishes on the
#      renamed object (a shape key per frame, cache gone, out of its group).
#      Last, since the caches then stay with the file left.
#   L. left_group_during_fetch -- S5 taken out of its group (the scripting
#      API's group.remove, which runs the MCP tool's handler) while I's fetch
#      is part way through writing a frame, after S1's cache file and before
#      S5's: once the fetch ends S5 has no ContactSolverCache and no PC2
#      file, and get_cache_status lists no stale cache. Before the fix the
#      rest of that frame was written to S5, which got a new cache while no
#      group held it.
#   M. remove_waits_for_render -- while B's Render Animation plays the
#      caches, remove_object_from_group and remove_all_objects_from_group on
#      S3's group, the API's group.remove and the Remove button's poll are
#      all refused naming the render, and S3 keeps its group and its cache;
#      fetch_animation and the Fetch All, Run and Resume polls are refused
#      the same way. Before the fix the removal deleted S3's cache and the
#      render finished, reporting "finished", without that solve.
#   N. frames_refuse_render_and_capture -- while I's fetch brings frames,
#      render_animation and capture_static_deformation are refused, naming
#      the fetch. Before the fix both started beside it.
#   O. groups_change_between_encode_stages -- a Transfer pressed in the
#      panel (staged across timer ticks) whose groups change between its
#      geometry and parameter stages (P1 taken out of its group after the
#      geometry is encoded) stops with the reason and uploads nothing.
#      Before the fix it uploaded geometry holding P1 with parameters that
#      did not.
#
# Each frame of a bake and of a capture is given 80 ms of cost, and each
# rendered frame 250 ms, so a call made after the tool returns lands while
# the job runs. A fetch applies one cache file per frame pump tick
# (PUMP_BUDGET_S is 0), so L can land between two files of one frame.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The timer jobs, the undo history and the window's scene need Blender's
# event loop, which --background (the Windows CI leg) does not run.
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_solve_fetched",
    "B_clear_waits_for_render",
    "C_clear_waits_for_capture",
    "D_bake_then_undo",
    "E_bake_then_left_group",
    "F_bake_then_scene_switch",
    "G_render_then_undo",
    "H_clear_accepted_when_idle",
    "I_fetch_then_scene_switch",
    "J_bake_all_then_delete",
    "K_bake_then_rename_and_save_as",
    "L_left_group_during_fetch",
    "M_remove_waits_for_render",
    "N_frames_refuse_render_and_capture",
    "O_groups_change_between_encode_stages",
)

_DRIVER_BODY = r"""
import faulthandler
import importlib
import os
import sys as _sys
import tempfile
import time
import traceback
import numpy as np

faulthandler.enable(file=_sys.stdout, all_threads=True)
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_real_solve_jobs"
FRAMES = 8
SHEETS = ("S1", "S2", "S3", "S4", "S5")


def mark(msg):
    print("[real_solve_jobs] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    pc2 = importlib.import_module(pkg + ".core.pc2")
    solver_ui = importlib.import_module(pkg + ".ui.solver")
    bake_ops = importlib.import_module(pkg + ".ui.dynamics.bake_ops")
    static_ops = importlib.import_module(pkg + ".ui.dynamics.static_deform_ops")

    # Each frame of a bake and of a capture is made to cost 80 ms, so that a
    # call or an edit made after the tool returns lands while the job still
    # runs, without a scene large enough to take that long by itself.
    def _slowed(fn):
        def slow(*a, **kw):
            time.sleep(0.08)
            return fn(*a, **kw)
        return slow
    bake_ops._process_one_frame = _slowed(bake_ops._process_one_frame)
    static_ops._process_one_frame = _slowed(static_ops._process_one_frame)
    debug_ops = importlib.import_module(pkg + ".ui.debug_ops")
    _render_step = debug_ops._render_anim_step

    def _slow_render_step():
        time.sleep(0.25)
        return _render_step()
    debug_ops._render_anim_step = _slow_render_step
    client = importlib.import_module(pkg + ".core.client")
    group_ops = importlib.import_module(pkg + ".ui.dynamics.group_ops")
    api = importlib.import_module(pkg + ".ops.api")
    # The last object a frame being applied wrote a cache file for.
    written = {"last": None}
    _write_frame = client._write_mesh_frame_to_pc2

    def _noted_write(obj, *a, **kw):
        written["last"] = obj.name
        return _write_frame(obj, *a, **kw)
    client._write_mesh_frame_to_pc2 = _noted_write

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, -1.0))
    bpy.context.active_object.name = "Floor"
    for i, name in enumerate(SHEETS):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                        size=0.3, location=(-1.5 + i, 0.0, 0.5))
        bpy.context.active_object.name = name
    bpy.ops.mesh.primitive_plane_add(size=0.3, location=(0.0, 2.5, 0.0))
    paddle = bpy.context.active_object
    paddle.name = "Paddle"
    paddle.shape_key_add(name="Basis")
    lift = paddle.shape_key_add(name="Lift")
    for v in lift.data:
        v.co.z += 0.05
    viewer = bpy.data.objects.new("JobsCam", bpy.data.cameras.new("JobsCam"))
    viewer.location = (0.0, -6.0, 1.0)
    viewer.rotation_euler = (1.4, 0.0, 0.0)
    bpy.context.collection.objects.link(viewer)
    bpy.context.scene.camera = viewer
    dh.save_blend(PROBE_DIR, "mcp_real_solve_jobs.blend")
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                              frame_rate=25, gravity=(0.0, 0.0, -9.8))
    START = __import__(pkg + ".core.encoder", fromlist=["resolve_start_frame"]) \
        .resolve_start_frame(root.state)
    LAST = START + FRAMES - 1
    for frame, value in ((START, 0.0), (LAST, 1.0)):
        lift.value = value
        lift.keyframe_insert("value", frame=frame)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = START, LAST
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.render.resolution_percentage = 100
    render_dir = tempfile.mkdtemp(prefix="mcp_jobs_render_")
    scene.render.filepath = os.path.join(render_dir, "f_")

    def sync_tool(name, arguments=None):
        payload, raw = mcp_tool(pkg, url, name, arguments or {}, timeout=30.0)
        if raw.get("isError"):
            raise RuntimeError("setup %s refused: %r" % (name, payload or raw))
        return payload

    def group(kind, names, title):
        uuid = sync_tool("create_group", {"name": title, "type": kind})["group_uuid"]
        sync_tool("add_objects_to_group", {"group_uuid": uuid, "object_names": names})
        return uuid

    sheet_g = {}
    for name in SHEETS:
        sheet_g[name] = group("SHELL", [name], "G" + name)
        sync_tool("create_vertex_group", {"object_name": name, "name": "Edge",
                                          "indices": [0, 1]})
        sync_tool("add_pin_vertex_group", {"group_uuid": sheet_g[name],
                                           "vertex_group_identifier": name + "::Edge"})
    static_g = group("STATIC", ["Floor", "Paddle"], "Ground")
    MAIN = scene.name
    OTHER = bpy.data.scenes.new("JobsOther").name
    bpy.context.scene.frame_set(START)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def ob(name):
        return bpy.data.objects.get(name)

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
                "error": p.get("error")}

    def wait_remote(predicate, timeout):
        waited, seen = 0.0, []
        while waited < timeout:
            st = yield from remote()
            if not seen or seen[-1] != st:
                seen.append(st)
            if predicate(st):
                return True, seen
            waited += 0.25
            yield 0.2
        return False, seen

    def wait_fetch(timeout=120.0):
        waited, p = 0.0, {}
        while waited < timeout:
            st = yield from call("get_fetch_status")
            p = st["payload"]
            if p.get("last_fetch") is not None and not dh.com.busy() \
                    and not dh.com.animation.frame:
                return p
            waited += 0.25
            yield 0.2
        return p

    def wait_jobs(timeout=120.0):
        waited, job = 0.0, {}
        while waited < timeout:
            j = yield from call("get_modal_job_status")
            job = j["payload"]
            if not job.get("running_jobs"):
                return job
            waited += 0.3
            yield 0.25
        return job

    def wait_render(timeout=120.0):
        waited, st = 0.0, {}
        while waited < timeout:
            s = yield from call("get_render_animation_status")
            st = s["payload"]
            if not st.get("running"):
                return st
            waited += 0.3
            yield 0.25
        return st

    def stop_playback():
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen and screen.is_animation_playing:
                with bpy.context.temp_override(window=window, screen=screen):
                    bpy.ops.screen.animation_cancel(restore_frame=False)

    def window():
        return bpy.context.window_manager.windows[0]

    def ui(op_name, **kw):
        w = window()
        with bpy.context.temp_override(window=w, screen=w.screen):
            op = eval("bpy.ops." + op_name)
            return op.poll() and op(**kw)

    def cache_of(name):
        # (modifier present, PC2 file on disk) for one sheet: the file the
        # modifier plays, or the one the object's key names without it.
        o = ob(name)
        if o is None:
            return None
        mod = o.modifiers.get(pc2.MODIFIER_NAME)
        path = (bpy.path.abspath(mod.filepath) if mod is not None
                else pc2.get_pc2_path(pc2.object_pc2_key(o)))
        return (mod is not None, os.path.exists(path))

    def fetched():
        return list(dh.groups.get_addon_data(bpy.data.scenes[MAIN]).state
                    .convert_fetched_frames_to_list())

    def in_group(name):
        listed = yield from call("get_group_objects", {"group_uuid": sheet_g[name]})
        return name in [o.get("name") for o in (listed["payload"].get("objects") or [])]

    def in_group_uuid(uuid, name):
        listed = yield from call("get_group_objects", {"group_uuid": uuid})
        return name in [o.get("name") for o in (listed["payload"].get("objects") or [])]

    def shape_keys(name):
        o = ob(name)
        if o is None or o.data.shape_keys is None:
            return 0
        return len(o.data.shape_keys.key_blocks)

    def gates():
        ctx = bpy.context
        return {"run_blocked_by_animation": solver_ui.local_animation_blocks_run(ctx),
                "clear_poll": solver_ui.SOLVER_OT_ClearAnimation.poll(ctx)}

    def session():
        # ---- A ---------------------------------------------------------
        mark("A: capture, transfer, run, fetch")
        cap = yield from call("capture_static_deformation",
                              {"group_uuid": static_g, "object_name": "Paddle"})
        job = yield from wait_jobs(60.0)
        sent = yield from call("transfer_data")
        ok, seen = yield from wait_remote(
            lambda s: s["status"] == "Ready to Run" or s["error"], 240.0)
        if not ok or seen[-1].get("error"):
            raise RuntimeError("build: %r %r %r" % (cap, sent, seen[-5:]))
        started = yield from call("run_simulation")
        ended, seen = yield from wait_remote(
            lambda s: s["status"] in ("Ready to Run", "Resumable")
            and (s["frame"] or 0) >= FRAMES - 1, 240.0)
        yield 1.0
        fetch = yield from call("fetch_animation")
        status = yield from wait_fetch()
        stop_playback()
        caches = {n: cache_of(n) for n in SHEETS}
        # The samples each PC2 file holds, which a bake makes one shape key of.
        samples = dh.read_pc2(pc2.get_pc2_path(pc2.object_pc2_key(ob("S1")))).shape[0]
        N = status.get("fetched_count")
        dh.record("A_solve_fetched",
                  cap["ok"] and started["ok"] and ended and fetch["ok"]
                  and N is not None and N >= FRAMES - 1 and samples == N + 1
                  and all(c == (True, True) for c in caches.values()),
                  {"caches": caches, "seen": seen[-3:], "capture": cap["text"][:200],
                   "capture_outcome": (job.get("last_outcomes") or {}).get(
                       "static_deformation_capture"),
                   "fetched": N, "samples": samples})

        # ---- B ---------------------------------------------------------
        mark("B: clear during render")
        before = fetched()
        rendering = yield from call("render_animation", {"overwrite": True})
        running = bpy.app.timers.is_registered(
            importlib.import_module(pkg + ".ui.debug_ops")._render_anim_tick)
        gate = gates()
        clear = yield from call("clear_local_animation")
        reset = yield from call("clear_solver")
        api_error = None
        try:
            importlib.import_module(pkg + ".ops.api").solver.clear()
        except RuntimeError as exc:
            api_error = str(exc)
        groups_kept = [g.uuid for g in dh.groups.iterate_active_object_groups(
            bpy.data.scenes[MAIN])]
        held = {n: cache_of(n) for n in SHEETS}
        held_record = fetched()
        # ---- M (while B's render runs) -----------------------------------
        mark("M: removal and frames during render")
        rm = yield from call("remove_object_from_group",
                             {"group_uuid": sheet_g["S3"], "object_name": "S3"})
        rm_all = yield from call("remove_all_objects_from_group",
                                 {"group_uuid": sheet_g["S3"]})
        api_rm = None
        try:
            api.solver.get_group(sheet_g["S3"]).remove("S3")
        except RuntimeError as exc:
            api_rm = str(exc)
        ctx = bpy.context
        polls_m = {
            # An operator with no poll of its own is always pressable.
            "remove": getattr(group_ops.OBJECT_OT_RemoveObjectFromGroup, "poll",
                              lambda _c: True)(ctx),
            "fetch": solver_ui.SOLVER_OT_FetchData.poll(ctx),
            "run": solver_ui.SOLVER_OT_Run.poll(ctx),
            "resume": solver_ui.SOLVER_OT_Resume.poll(ctx),
            "resume_from": solver_ui.SOLVER_OT_ResumeFrom.poll(ctx),
        }
        fetch_m = yield from call("fetch_animation")
        still_rendering = debug_ops.is_render_anim_running()
        kept_m = yield from in_group("S3")
        cache_m = cache_of("S3")
        rend = yield from wait_render()
        run = rend.get("last_run") or {}
        dh.record("M_remove_waits_for_render",
                  still_rendering and not rm["ok"] and "Render Animation" in rm["text"]
                  and not rm_all["ok"] and "Render Animation" in rm_all["text"]
                  and api_rm is not None and "Render Animation" in api_rm
                  and not any(polls_m.values())
                  and not fetch_m["ok"] and "Render Animation" in fetch_m["text"]
                  and kept_m and cache_m == (True, True)
                  and cache_of("S3") == (True, True)
                  and run.get("outcome") == "finished",
                  {"remove": rm["text"][:300], "remove_all": rm_all["text"][:300],
                   "api_remove": api_rm, "polls": polls_m,
                   "fetch": fetch_m["text"][:300], "rendering": still_rendering,
                   "in_group": kept_m, "cache": cache_m, "last_run": run})
        dh.record("B_clear_waits_for_render",
                  rendering["ok"] and running and not clear["ok"]
                  and "Render Animation" in clear["text"]
                  and not reset["ok"] and "Render Animation" in reset["text"]
                  and api_error is not None and "Render Animation" in api_error
                  and len(groups_kept) == len(SHEETS) + 1
                  and gate == {"run_blocked_by_animation": True, "clear_poll": False}
                  and all(c == (True, True) for c in held.values())
                  and held_record == before and len(before) == N
                  and run.get("outcome") == "finished"
                  and run.get("frames_done") == run.get("frames_total") == N + 1,
                  {"render": rendering["text"][:200], "clear": clear["text"][:300],
                   "clear_solver": reset["text"][:300], "api_clear": api_error,
                   "groups_kept": len(groups_kept),
                   "gates": gate, "caches": held, "record": held_record,
                   "last_run": run})

        # ---- C ---------------------------------------------------------
        mark("C: clear during capture")
        recap = yield from call("capture_static_deformation",
                                {"group_uuid": static_g, "object_name": "Paddle"})
        gate = gates()
        capturing = static_ops.is_capture_running()
        clear = yield from call("clear_local_animation")
        held = {n: cache_of(n) for n in SHEETS}
        held_record = fetched()
        job = yield from wait_jobs(60.0)
        outcome = (job.get("last_outcomes") or {}).get("static_deformation_capture") or {}
        dh.record("C_clear_waits_for_capture",
                  recap["ok"] and capturing and not clear["ok"]
                  and "capture" in clear["text"].lower()
                  and gate == {"run_blocked_by_animation": True, "clear_poll": False}
                  and all(c == (True, True) for c in held.values())
                  and held_record == before and outcome.get("level") == "INFO",
                  {"capture": recap["text"][:200], "clear": clear["text"][:300],
                   "capturing": capturing, "gates": gate, "caches": held,
                   "outcome": outcome})

        # ---- D ---------------------------------------------------------
        mark("D: bake then undo")
        ui("ed.undo_push", message="before the bake of S1")
        bake = yield from call("bake_group_animation",
                               {"group_uuid": sheet_g["S1"], "object_name": "S1"})
        clear = yield from call("clear_local_animation")
        baking = bake_ops.is_bake_running()
        undone = ui("ed.undo")
        yield 0.5
        job = yield from wait_jobs(60.0)
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        kept = yield from in_group("S1")
        dh.record("D_bake_then_undo",
                  bake["ok"] and baking and not clear["ok"] and bool(undone)
                  and outcome.get("level") == "ERROR"
                  and "undo" in outcome.get("message", "")
                  and shape_keys("S1") == 0 and cache_of("S1") == (True, True)
                  and kept,
                  {"bake": bake["text"][:200], "clear": clear["text"][:200],
                   "baking": baking, "undo": str(undone), "outcome": outcome,
                   "shape_keys": shape_keys("S1"), "cache": cache_of("S1"),
                   "in_group": kept})

        # ---- E ---------------------------------------------------------
        mark("E: bake then leave the group")
        bake = yield from call("bake_group_animation",
                               {"group_uuid": sheet_g["S2"], "object_name": "S2"})
        baking = bake_ops.is_bake_running()
        left = yield from call("remove_object_from_group",
                               {"group_uuid": sheet_g["S2"], "object_name": "S2"})
        job = yield from wait_jobs(60.0)
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        still = yield from in_group("S2")
        dh.record("E_bake_then_left_group",
                  bake["ok"] and baking and left["ok"] and not still
                  and outcome.get("level") == "ERROR"
                  and "'S2'" in outcome.get("message", "")
                  and shape_keys("S2") == 0,
                  {"bake": bake["text"][:200], "baking": baking, "left": left["text"][:200],
                   "outcome": outcome, "shape_keys": shape_keys("S2"),
                   "cache": cache_of("S2")})

        # ---- F ---------------------------------------------------------
        mark("F: bake then scene switch")
        def other_groups():
            return [(g.name, [a.uuid for a in g.assigned_objects])
                    for g in dh.groups.iterate_active_object_groups(bpy.data.scenes[OTHER])]
        other_before = other_groups()
        bake = yield from call("bake_group_animation",
                               {"group_uuid": sheet_g["S4"], "object_name": "S4"})
        baking_g = bake_ops.is_bake_running()
        window().scene = bpy.data.scenes[OTHER]
        yield 0.3
        job = yield from wait_jobs(60.0)
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        other_after = other_groups()
        window().scene = bpy.data.scenes[MAIN]
        yield 0.5
        # The bake's own undo step was made with the other scene active; one
        # made here is what G's undo returns to.
        ui("ed.undo_push", message="back on the main scene")
        still = yield from in_group("S4")
        dh.record("F_bake_then_scene_switch",
                  bake["ok"] and baking_g and outcome.get("level") == "INFO"
                  and shape_keys("S4") == samples and not still
                  and cache_of("S4") == (False, False) and other_after == other_before,
                  {"bake": bake["text"][:200], "baking": baking_g, "outcome": outcome,
                   "shape_keys": shape_keys("S4"), "in_group": still,
                   "other_before": other_before, "other_after": other_after})

        # ---- G ---------------------------------------------------------
        mark("G: render then undo")
        scene_h = bpy.data.scenes[MAIN]
        path_h = scene_h.render.filepath
        scene_h.frame_set(START + 2)
        pushed = ui("ed.undo_push", message="before the render")
        active_before = window().scene.name
        rendering = yield from call("render_animation", {"overwrite": True})
        yield 0.2
        undone = ui("ed.undo")
        active_after = window().scene.name
        rend = yield from wait_render()
        run = rend.get("last_run") or {}
        scene_h = bpy.data.scenes[MAIN]
        dh.record("G_render_then_undo",
                  rendering["ok"] and not rend.get("running")
                  and active_before == active_after == MAIN
                  and run.get("outcome") == "finished"
                  and scene_h.render.filepath == path_h
                  and scene_h.frame_current == START + 2,
                  {"render": rendering["text"][:200], "pushed": str(pushed),
                   "undo": str(undone), "active": [active_before, active_after],
                   "last_run": run, "filepath": scene_h.render.filepath,
                   "expected_path": path_h, "frame": scene_h.frame_current})
        if window().scene.name != MAIN:
            window().scene = bpy.data.scenes[MAIN]
            yield 0.5

        # ---- H ---------------------------------------------------------
        mark("H: clear when idle")
        bpy.data.scenes[MAIN].frame_set(START + 3)
        before_i = cache_of("S1")
        path_i = pc2.get_pc2_path(pc2.object_pc2_key(ob("S1")))
        clear = yield from call("clear_local_animation")
        status = yield from call("get_fetch_status")
        dh.record("H_clear_accepted_when_idle",
                  before_i == (True, True) and clear["ok"]
                  and cache_of("S1") == (False, False) and not os.path.exists(path_i)
                  and fetched() == [] and status["payload"].get("fetched_count") == 0
                  and bpy.data.scenes[MAIN].frame_current == START,
                  {"clear": clear["text"][:200], "before": before_i,
                   "after": cache_of("S1"), "record": fetched(),
                   "frame": bpy.data.scenes[MAIN].frame_current})

        # ---- I ---------------------------------------------------------
        mark("I: fetch then scene switch")
        other = bpy.data.scenes[OTHER]
        other_range = (other.frame_start, other.frame_end, other.frame_current)
        # One cache file per frame pump tick, so that a frame is part way
        # through between two ticks.
        budget = client.PUMP_BUDGET_S
        client.PUMP_BUDGET_S = 0.0
        fetch = yield from call("fetch_animation")
        clear = yield from call("clear_local_animation")
        fetching = bool(dh.com.busy() or dh.com.animation.frame)
        # ---- N (while I's fetch runs) -------------------------------------
        capture_n = yield from call("capture_static_deformation",
                                    {"group_uuid": static_g, "object_name": "Paddle"})
        render_n = yield from call("render_animation", {"overwrite": True})
        fetching_n = bool(dh.com.busy() or dh.com.animation.frame or dh.com.applying)
        dh.record("N_frames_refuse_render_and_capture",
                  fetching_n and not render_n["ok"] and "fetching" in render_n["text"]
                  and not capture_n["ok"] and "fetching" in capture_n["text"],
                  {"render": render_n["text"][:300], "capture": capture_n["text"][:300],
                   "fetching": fetching_n})
        # ---- L: S5 leaves between S1's cache file and S5's ----------------
        mid_frame, waited = False, 0.0
        while waited < 60.0:
            if dh.com.applying and written["last"] == "S1":
                mid_frame = True
                break
            waited += 0.005
            yield 0.005
        left = {"ok": False, "text": "no frame was caught part way"}
        if mid_frame:
            try:
                api.solver.get_group(sheet_g["S5"]).remove("S5")
                left = {"ok": True, "text": "removed mid-frame"}
            except RuntimeError as exc:
                left = {"ok": False, "text": str(exc)}
        window().scene = other
        yield 1.5
        other_record = list(dh.groups.get_addon_data(other).state
                            .convert_fetched_frames_to_list())
        other_after = (other.frame_start, other.frame_end, other.frame_current)
        window().scene = bpy.data.scenes[MAIN]
        status = yield from wait_fetch()
        client.PUMP_BUDGET_S = budget
        stop_playback()
        dh.record("I_fetch_then_scene_switch",
                  fetch["ok"] and not clear["ok"]
                  and other_record == [] and other_after == other_range
                  and status.get("fetched_count") == N
                  and cache_of("S1") == (True, True),
                  {"fetch": fetch["text"][:200], "clear": clear["text"][:200],
                   "other_record": other_record, "other_range": other_range,
                   "other_after": other_after,
                   "fetched": status.get("fetched_count"), "cache": cache_of("S1")})
        s5 = ob("S5")
        s5_file = pc2.get_pc2_path(pc2.object_pc2_key(s5))
        caches_i = yield from call("get_cache_status")
        still_i = yield from in_group("S5")
        dh.record("L_left_group_during_fetch",
                  fetching and mid_frame and left["ok"] and not still_i
                  and s5.modifiers.get(pc2.MODIFIER_NAME) is None
                  and not os.path.exists(s5_file)
                  and "S5" not in (caches_i["payload"].get("stale_caches") or []),
                  {"fetching": fetching, "left": left["text"][:200],
                   "mid_frame": mid_frame, "in_group": still_i,
                   "modifiers": [m.name for m in s5.modifiers],
                   "file": [s5_file, os.path.exists(s5_file)],
                   "cache_status": caches_i["payload"]})

        # ---- J ---------------------------------------------------------
        mark("J: bake all then delete")
        # The paddle's own shape key would refuse Bake All; it has served.
        yield from call("remove_object_from_group",
                        {"group_uuid": static_g, "object_name": "Paddle"})
        bake = yield from call("bake_all_animation")
        baking_k = bake_ops.is_bake_running()
        doomed = ob("S1")
        bpy.data.objects.remove(doomed)
        yield 0.5
        job = yield from wait_jobs(60.0)
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        listed = yield from call("get_group_objects", {"group_uuid": sheet_g["S1"]})
        names = [o.get("name") for o in (listed["payload"].get("objects") or [])]
        dh.record("J_bake_all_then_delete",
                  bake["ok"] and baking_k and not job.get("running_jobs")
                  and outcome.get("level") in ("INFO", "ERROR")
                  and listed["ok"] and names == [],
                  {"bake": bake["text"][:200], "baking": baking_k, "outcome": outcome,
                   "jobs": job.get("running_jobs"), "listed": listed["text"][:300]})

        # ---- K ---------------------------------------------------------
        mark("K: bake then rename and Save As")
        bake = yield from call("bake_group_animation",
                               {"group_uuid": sheet_g["S3"], "object_name": "S3"})
        baking_f = bake_ops.is_bake_running()
        ob("S3").name = "S3r"
        saved_dir = tempfile.mkdtemp(prefix="mcp_jobs_saveas_")
        saved = os.path.join(saved_dir, "jobs_copy.blend")
        save_error = None
        try:
            bpy.ops.wm.save_as_mainfile(filepath=saved)
        except Exception as exc:
            save_error = "%s: %s" % (type(exc).__name__, exc)
        job = yield from wait_jobs(60.0)
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        listed = yield from call("get_group_objects", {"group_uuid": sheet_g["S3"]})
        names = [o.get("name") for o in (listed["payload"].get("objects") or [])]
        dh.record("K_bake_then_rename_and_save_as",
                  bake["ok"] and baking_f and save_error is None and os.path.exists(saved)
                  and outcome.get("level") == "INFO"
                  and shape_keys("S3r") == samples
                  and cache_of("S3r") == (False, False) and names == [],
                  {"bake": bake["text"][:200], "baking": baking_f, "save_error": save_error,
                   "outcome": outcome, "shape_keys": shape_keys("S3r"),
                   "cache": cache_of("S3r"), "group_objects": names,
                   "blend": bpy.data.filepath})

        # ---- O ---------------------------------------------------------
        mark("O: groups change between encode stages")
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                        size=0.3, location=(0.0, 0.0, 0.5))
        bpy.context.active_object.name = "P1"
        p1_g = group("SHELL", ["P1"], "GP1")
        stages = {"geometry": 0, "upload": 0, "removed": None}
        transfer_cls = solver_ui.SOLVER_OT_Transfer
        _geometry = transfer_cls._stage_encode_geometry
        _upload = transfer_cls._stage_upload

        def geometry_then_leave(self, context):
            _geometry(self, context)
            stages["geometry"] += 1
            # P1 leaves its group after its geometry is encoded and before
            # the parameters are, as a click or an MCP call landing between
            # the two timer ticks would take it out.
            try:
                api.solver.get_group(p1_g).remove("P1")
                stages["removed"] = True
            except RuntimeError as exc:
                stages["removed"] = str(exc)

        def noted_upload(self, context):
            stages["upload"] += 1
            return _upload(self, context)
        transfer_cls._stage_encode_geometry = geometry_then_leave
        transfer_cls._stage_upload = noted_upload
        enc = importlib.import_module(pkg + ".core.encode_progress")
        pressed = None
        try:
            pressed = ui("solver.transfer")
            waited = 0.0
            while waited < 20.0 and (enc.is_active() or stages["geometry"] == 0):
                waited += 0.05
                yield 0.05
            yield 0.5
        finally:
            transfer_cls._stage_encode_geometry = _geometry
            transfer_cls._stage_upload = _upload
        p1_in = yield from in_group_uuid(p1_g, "P1")
        dh.record("O_groups_change_between_encode_stages",
                  bool(pressed) and stages["geometry"] == 1
                  and stages["removed"] is True and not p1_in
                  and stages["upload"] == 0 and not enc.is_active(),
                  {"pressed": str(pressed), "stages": stages, "p1_in_group": p1_in,
                   "encoding": enc.is_active(), "status": (yield from remote())})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            __import__(pkg + ".mcp.mcp_server", fromlist=["stop_mcp_server"]).stop_mcp_server()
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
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
