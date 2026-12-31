# File: scenarios/bl_job_matrix_real_jobs.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The refusal matrix of the job layer's model (_job_matrix.json) held
# by the REAL jobs over a real solve, where bl_job_refusal_matrix holds it
# by stand-ins (the flag or the engine state set by hand), and a Full Copy of
# the scene made while four of them run.
#
# The session captures and pins a deformation, transfers (a staged encode
# pressed in the panel), runs, fetches (one cache file per frame pump tick,
# so frames wait to be applied), bakes, renders and resolves intersections
# (the button's run in a child process). At every step between timer ticks
# it measures the job layer's signature (_job_lib.job_signature) against
# the last idle one.
#
#   A. real_jobs_set_what_their_standins_set -- every signature change seen
#      is made up exactly of _job_lib.STANDIN_DELTAS entries (the table
#      bl_job_refusal_matrix holds each stand-in to), or is a server
#      operation outside the matrix (an upload or a build, whose refusals
#      are recorded); and each of bake, static_capture, pin_capture, render,
#      encode, resolve, fetching or applying, frames_waiting, frame_in_hand,
#      run_start and running was seen.
#   B. real_jobs_refuse_as_the_matrix_says -- at the first stable sight of
#      each job, every entry's poll (and the MCP tool of every entry the
#      matrix refuses) answers as the matrix row of the jobs seen: refused
#      naming one of them, or open when it was open with no job. Read in one
#      main-thread step, the signature unchanged across it.
#   C-F. full_copy_under_{bake,fetch,render,resolve} -- Scene > Full Copy
#      made while the job runs: the job ends as it would have, on the first
#      scene's objects (a render ends saying the active scene changed, as it
#      renders the scene it started on); those keep their UUIDs; every copy has a UUID of its
#      own; nothing of the copy (its meshes, shape keys, modifiers, groups
#      and fetched-frame record) is written by the job; and removing the
#      copy leaves the first scene's caches on disk.
#

from __future__ import annotations

import json
from pathlib import Path

from . import _driver_lib as dl
from . import _job_lib as jl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The timer jobs, the modal Resolve run, the window's scene and Full Copy
# need Blender's event loop, which --background does not run.
NEEDS_EVENT_LOOP = True
# A run of this scene's ~50 steps can finish on a GPU between two status
# polls, so the engine never reads it as running. Each step waits this long,
# so the run lasts several polls.
KNOBS = {"PPF_STEP_DELAY_MS": "50"}

MATRIX = Path(__file__).with_name("_job_matrix.json")

_CHECKS = (
    "A_real_jobs_set_what_their_standins_set",
    "B_real_jobs_refuse_as_the_matrix_says",
    "C_full_copy_under_bake",
    "D_full_copy_under_fetch",
    "E_full_copy_under_render",
    "F_full_copy_under_resolve",
)

_DRIVER_BODY = r"""
import faulthandler
import hashlib
import importlib
import os
import sys as _sys
import tempfile
import time
import traceback

faulthandler.enable(file=_sys.stdout, all_threads=True)
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "job_matrix_real"
FRAMES = 14
SHEETS = ("S1", "S2", "S3")

# Every entry by its button's poll (operator, the entry it is one of).
POLLS = [
    ("EBake", "solver.bake_all_animation"),
    ("EBakeFrame", "solver.bake_all_single_frame"),
    ("EStaticCap", "object.capture_static_deformation"),
    ("EPinCap", "object.capture_pin_deformation"),
    ("ERecapture", "solver.recapture_all_deformations"),
    ("ERender", "debug.render_animation"),
    ("EResolve", "object.resolve_intersections"),
    ("EResolve", "object.resolve_all_intersections"),
    ("ETransfer", "solver.transfer"),
    ("ETransfer", "debug.transfer_without_build"),
    ("EUpdateParams", "solver.update_params"),
    ("ERun", "solver.run"),
    ("EResume", "solver.resume"),
    ("EResume", "solver.resume_from"),
    ("EFetch", "solver.fetch_remote_data"),
    ("EDeleteRemote", "solver.delete_remote_data"),
    ("EBuild", "debug.build"),
    ("EMeshEdit", "object.merge_by_distance"),
    ("EMeshEdit", "object.symmetric_triangulate"),
    ("ESnap", "object.snap_to_vertices"),
    ("EClearAnim", "solver.clear_animation"),
    ("EClearCapture", "solver.clear_all_deformations"),
    ("EClearCapture", "object.clear_static_deformation"),
    ("EMigrate", "solver.migrate_pc2_folder"),
    ("ERemoveMember", "object.remove_object_from_group"),
    ("ERemoveStale", "solver.remove_stale_caches"),
    ("EFrameKey", "scene.add_save_checkpoint"),
]


def mark(msg):
    print("[job_matrix_real] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    def imp(name):
        return importlib.import_module(pkg + name)

    pc2 = imp(".core.pc2")
    client = imp(".core.client")
    com = client.communicator
    reg = imp(".mcp.decorators").get_handler_registry()
    groups = imp(".models.groups")
    uuids = imp(".core.uuid_registry")
    solver_ui = imp(".ui.solver")
    enc = imp(".core.encode_progress")
    bake_ops = imp(".ui.dynamics.bake_ops")
    iso = imp(".mesh_ops.intersection_ops")
    dbg = imp(".ui.debug_ops")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=6.0, location=(0.0, 0.0, -1.0))
    bpy.context.active_object.name = "Floor"
    for i, name in enumerate(SHEETS):
        # Fine enough that the run lasts a few seconds.
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=16, y_subdivisions=16,
                                        size=0.3, location=(-1.0 + i, 0.0, 0.5))
        bpy.context.active_object.name = name
    bpy.ops.mesh.primitive_plane_add(size=0.3, location=(0.0, 2.5, 0.0))
    paddle = bpy.context.active_object
    paddle.name = "Paddle"
    paddle.shape_key_add(name="Basis")
    lift = paddle.shape_key_add(name="Lift")
    for v in lift.data:
        v.co.z += 0.05
    # A pin moved by a modifier, for the pin capture; it leaves its group
    # once captured, so the solve is the sheets' alone.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                    size=0.3, location=(3.0, 0.0, 0.5))
    pin_sheet = bpy.context.active_object
    pin_sheet.name = "PinSheet"
    pin_sheet.vertex_groups.new(name="PinVG").add([0, 1], 1.0, "REPLACE")
    hook_target = bpy.data.objects.new("PinMover", None)
    bpy.context.collection.objects.link(hook_target)
    hook = pin_sheet.modifiers.new("Hook", "HOOK")
    hook.object = hook_target
    hook.vertex_group = "PinVG"
    viewer = bpy.data.objects.new("JobsCam", bpy.data.cameras.new("JobsCam"))
    viewer.location = (0.0, -6.0, 1.0)
    viewer.rotation_euler = (1.4, 0.0, 0.0)
    bpy.context.collection.objects.link(viewer)
    bpy.context.scene.camera = viewer
    dh.save_blend(PROBE_DIR, "job_matrix_real.blend")
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                              frame_rate=25, gravity=(0.0, 0.0, -9.8))
    START = imp(".core.encoder").resolve_start_frame(root.state)
    LAST = START + FRAMES - 1
    for frame, value in ((START, 0.0), (LAST, 1.0)):
        lift.value = value
        lift.keyframe_insert("value", frame=frame)
    hook_target.location = (0.0, 0.0, 0.0)
    hook_target.keyframe_insert("location", frame=START)
    hook_target.location = (0.0, 0.0, 0.2)
    hook_target.keyframe_insert("location", frame=LAST)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = START, LAST
    scene.render.engine = "BLENDER_WORKBENCH"
    scene.render.resolution_x = scene.render.resolution_y = 8
    scene.render.resolution_percentage = 100
    scene.render.filepath = os.path.join(tempfile.mkdtemp(prefix="job_matrix_render_"), "f_")
    MAIN = scene.name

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
    pin_g = group("SHELL", ["PinSheet"], "GPin")
    sync_tool("add_pin_vertex_group", {"group_uuid": pin_g,
                                       "vertex_group_identifier": "PinSheet::PinVG"})
    state = groups.get_addon_data(scene).state
    state.snap_object_a = uuids.get_or_create_object_uuid(bpy.data.objects["S2"])
    state.snap_object_b = uuids.get_or_create_object_uuid(bpy.data.objects["Floor"])
    bpy.context.scene.frame_set(START)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def window():
        return bpy.context.window_manager.windows[0]

    def view3d():
        w = window()
        for area in w.screen.areas:
            if area.type == "VIEW_3D":
                region = next(r for r in area.regions if r.type == "WINDOW")
                return dict(window=w, screen=w.screen, area=area, region=region)
        return dict(window=w, screen=w.screen)

    def ui(op_name, how="EXEC_DEFAULT", **kw):
        with bpy.context.temp_override(**view3d()):
            cat, name = op_name.split(".", 1)
            op = getattr(getattr(bpy.ops, cat), name)
            return op.poll() and op(how, **kw)

    def call(name, arguments=None, timeout=60.0):
        body, headers = mcp_build("tools/call",
                                  {"name": name, "arguments": arguments or {}}, call.n)
        call.n += 1
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(resp=mcp_post(url, body, headers, timeout=timeout)),
            daemon=True)
        thread.start()
        waited = 0.0
        while thread.is_alive() and waited < timeout + 2.0:
            waited += 0.02
            yield 0.02
            observe()
        envelope = mcp_parse(box.get("resp"))
        res = envelope.get("result") or {}
        return {"ok": "result" in envelope and not res.get("isError"),
                "payload": mcp_tool_payload(envelope) if "result" in envelope else {},
                "text": ((res.get("content") or [{}])[0].get("text", "")
                         if res else str(envelope.get("error")))[:400]}
    call.n = 100

    # ---------------------------------------------------------------
    # The observer: the signature at every step, probed at each new job.

    IDLE_FALSE = ("bake", "static_capture", "pin_capture", "render", "encode", "resolve",
                  "run_clears_record", "frames_queued", "applying", "response_running")
    MODEL_KEYS = set()
    for _d in STANDIN_DELTAS.values():
        MODEL_KEYS |= set(_d)
    obs = {"base": None, "open_idle": {}, "idle_at": -1.0, "seen": {}, "outside": {},
           "unfaithful": {}, "probes": {}, "unstable": 0, "labels": set()}

    def is_idle(sig):
        return (not any(sig[k] for k in IDLE_FALSE) and sig["activity"] == "IDLE"
                and sig["solver"] not in ("STARTING", "RUNNING"))

    def poll_route(idname):
        cat, name = idname.split(".", 1)
        op = getattr(getattr(bpy.ops, cat), name)
        if op.poll():
            return False, ""
        try:
            op("EXEC_DEFAULT")
        except (RuntimeError, TypeError) as exc:
            return True, str(exc)
        return True, "<poll false but the call ran>"

    def poll_all():
        with bpy.context.temp_override(**view3d()):
            return {idname: poll_route(idname) for _e, idname in POLLS}

    def fresh_cube():
        bpy.ops.mesh.primitive_cube_add(size=0.4, location=(8.0, 0.0, 0.0))
        obj = bpy.context.active_object
        obj.name = "ProbeCube"
        return obj

    # The MCP tool of every entry, called only where the matrix refuses it.
    def mcp_routes():
        return [
            ("EBake", "bake_all_animation", {}),
            ("EBakeFrame", "bake_all_single_frame", {}),
            ("EStaticCap", "capture_static_deformation",
             {"group_uuid": static_g, "object_name": "Paddle"}),
            ("ERecapture", "recapture_all_deformations", {}),
            ("ERender", "render_animation", {"overwrite": True}),
            ("EResolve", "resolve_intersections", {}),
            ("ETransfer", "transfer_data", {}),
            ("EUpdateParams", "update_params", {}),
            ("ERun", "run_simulation", {}),
            ("EResume", "resume_simulation", {}),
            ("EFetch", "fetch_animation", {}),
            ("EDeleteRemote", "delete_remote_data", {}),
            ("EBuild", "build_remote_scene", {}),
            ("EMeshEdit", "symmetric_triangulate", None),
            ("EClearAnim", "clear_local_animation", {}),
            ("EClearCapture", "clear_all_deformations", {}),
            ("EMigrate", "migrate_pc2_cache", {}),
            ("ERemoveMember", "remove_object_from_group",
             {"group_uuid": sheet_g["S3"], "object_name": "S3"}),
            ("ERemoveStale", "remove_stale_caches", {}),
        ]

    def local_tool(tool, args=None):
        reply = reg[tool]["func"](dict(args or {}))
        return {"ok": reply.get("status") != "error", "text": str(reply)[:400]}

    def mcp_route(tool, args):
        cube = None
        if args is None:
            cube = fresh_cube()
            args = {"object_names": [cube.name]}
        try:
            reply = reg[tool]["func"](dict(args))
            return reply.get("status") == "error", str(reply.get("message", reply))
        except Exception as exc:
            return True, "EXCEPTION %s: %s" % (type(exc).__name__, exc)
        finally:
            if cube is not None and cube.name in bpy.data.objects:
                bpy.data.objects.remove(cube, do_unlink=True)

    def probe(labels, sig):
        jobs = sorted({STANDIN_JOB[l] for l in labels})
        refuses = set()
        for j in jobs:
            refuses |= set(MATRIX["refuses"][j])
        phrases = [p for j in jobs for p in JOB_PHRASES[j]]
        status = com.info.status.value.lower()
        solverish = any(j in ("Fetch", "RunStart", "Sim") for j in jobs)
        bad, rows = [], []

        def named(text):
            low = text.lower()
            return any(p in low for p in phrases) or (solverish and status in low)

        polled = poll_all()
        for entry, idname in POLLS:
            refused, text = polled[idname]
            want = entry in refuses
            idle_open = obs["open_idle"].get(idname)
            if want and refused and not idle_open and not named(text):
                rows.append((entry, idname, "unjudged: closed with no job", text[:120]))
                continue
            if want:
                ok = refused and (bool(idle_open) or named(text))
            elif not refused:
                ok = True
            elif any(p in text.lower() for ps in JOB_PHRASES.values() for p in ps):
                # Refused naming a job the matrix does not refuse it under.
                ok = False
            else:
                # Closed for something of the scene's, not a job's.
                rows.append((entry, idname, "unjudged: closed, no job named", text[:120]))
                continue
            rows.append((entry, idname, "ok" if ok else "WRONG", text[:120]))
            if not ok:
                bad.append((entry, "poll " + idname, "refuse" if want else "admit", text[:200]))
        for entry, tool, args in mcp_routes():
            if entry not in refuses:
                continue
            refused, text = mcp_route(tool, args)
            ok = refused and named(text)
            rows.append((entry, tool, "ok" if ok else "WRONG", text[:120]))
            if not ok:
                bad.append((entry, "mcp " + tool, "refuse", text[:200]))
        return jobs, bad, rows

    def observe(force_idle=False):
        if window().scene.name != MAIN:
            # The polls and tools read the active scene: a copy's is not the
            # one the job runs on.
            return None
        sig = job_signature(pkg)
        now = time.monotonic()
        if is_idle(sig):
            if force_idle or obs["base"] != sig or now - obs["idle_at"] > 2.0:
                obs["base"] = sig
                obs["open_idle"] = {k: not v[0] for k, v in poll_all().items()}
                obs["idle_at"] = now
            return None
        if obs["base"] is None:
            return None
        delta = job_delta(sig, obs["base"])
        key = repr(sorted(delta.items()))
        cover = job_cover(delta)
        if cover is None:
            if delta.get("activity") not in (None, "FETCHING", "APPLYING"):
                # A server operation the matrix has no job for (an upload, a
                # build): what refuses under it is recorded, not judged.
                if key not in obs["outside"]:
                    with bpy.context.temp_override(**view3d()):
                        texts = {i: t[:160] for i, (refused, t) in poll_all().items()
                                 if refused and not obs["open_idle"].get(i) is False}
                    obs["outside"][key] = {"delta": delta, "refused": texts}
            else:
                obs["unfaithful"].setdefault(key, delta)
            return None
        obs["seen"].setdefault(key, cover)
        obs["labels"] |= set(cover)
        ck = tuple(sorted(cover))
        if ck in obs["probes"]:
            return ck
        jobs, bad, rows = probe(cover, sig)
        after = job_signature(pkg)
        if after != sig:
            obs["unstable"] += 1
            return None
        obs["probes"][ck] = {"jobs": jobs, "delta": delta, "bad": bad, "rows": rows}
        mark("probed %s: %d wrong" % (",".join(ck), len(bad)))
        return ck

    def pause(seconds):
        waited = 0.0
        while waited < seconds:
            waited += 0.02
            yield 0.02
            observe()

    def until(predicate, timeout):
        waited = 0.0
        while waited < timeout:
            observe()
            if predicate():
                return True
            waited += 0.01
            yield 0.01
        return False

    def remote_status():
        return com.info.status.value

    def jobs_idle():
        sig = job_signature(pkg)
        return not any(sig[k] for k in ("bake", "static_capture", "pin_capture",
                                         "render", "encode", "resolve"))

    # ---------------------------------------------------------------
    # Full Copy under a job.

    def ids_of(objs):
        return {o.name: str(o.get("_solver_uuid", "")) for o in objs}

    def mesh_hash(obj):
        h = hashlib.sha1()
        for v in obj.data.vertices:
            h.update(("%.6f,%.6f,%.6f;" % tuple(v.co)).encode())
        return h.hexdigest()

    def copy_state(sc):
        out = {}
        for o in sc.objects:
            if o.type != "MESH":
                continue
            keys = o.data.shape_keys
            out[o.name] = {
                "mesh": mesh_hash(o),
                "keys": len(keys.key_blocks) if keys else 0,
                "mods": [(m.name, m.type, getattr(m, "filepath", "")) for m in o.modifiers],
            }
        root = groups.get_addon_data(sc)
        out["__groups__"] = sorted((g.name, sorted(a.uuid for a in g.assigned_objects))
                                   for g in groups.iterate_active_object_groups(sc))
        out["__fetched__"] = list(root.state.convert_fetched_frames_to_list())
        return out

    def full_copy_start():
        main = bpy.data.scenes[MAIN]
        originals = [o for o in main.objects]
        before = ids_of(originals)
        with bpy.context.temp_override(window=window()):
            bpy.ops.scene.new(type="FULL_COPY")
        copy = window().scene
        copies = [o for o in copy.objects]
        # A tool call settles the copies' UUIDs first.
        yield from call("get_group", {"group_uuid": sheet_g["S2"]})
        snap = copy_state(copy)
        return {"main_before": before, "originals": originals, "copy": copy,
                "copies": copies, "copy_state": snap}

    def full_copy_end(fc):
        main = bpy.data.scenes[MAIN]
        copy = fc["copy"]
        copy_now = copy_state(copy)
        main_ids = ids_of([o for o in fc["originals"] if o.name in bpy.data.objects])
        copy_ids = ids_of([o for o in fc["copies"] if o.name in bpy.data.objects])
        orig_set = set(fc["main_before"].values())
        held = [u for u in copy_ids.values() if u]
        verdict = {
            "originals_kept": all(fc["main_before"].get(n) == u for n, u in main_ids.items()),
            # A copy holds a UUID of its own, or none when its original is
            # in no group; never its original's.
            "copies_new": bool(held) and not (set(held) & orig_set),
            "copies_unique": len(set(held)) == len(held),
            "copy_untouched": copy_now == fc["copy_state"],
        }
        detail = {"main_ids": main_ids, "copy_ids": copy_ids,
                  "copy_changed": {k: [fc["copy_state"].get(k), copy_now.get(k)]
                                   for k in set(copy_now) | set(fc["copy_state"])
                                   if copy_now.get(k) != fc["copy_state"].get(k)}}
        if window().scene != main:
            window().scene = main
        for o in fc["copies"]:
            if o.name in bpy.data.objects and o.name not in main.objects:
                bpy.data.objects.remove(o, do_unlink=True)
        bpy.data.scenes.remove(copy)
        return verdict, detail

    def caches_on_disk():
        out = {}
        for name in SHEETS:
            o = bpy.data.objects.get(name)
            if o is None:
                continue
            mod = o.modifiers.get(pc2.MODIFIER_NAME)
            if mod is not None:
                out[name] = os.path.exists(bpy.path.abspath(mod.filepath))
        return out

    def wait_job_end(timeout=120.0):
        ok = yield from until(jobs_idle, timeout)
        return ok

    def session():
        observe(force_idle=True)
        # ---- static and pin captures ----------------------------------
        mark("captures")
        # Pressed in this step and looked at in it, as Run, the bake and the
        # render below are: a capture this small records every frame in its
        # first timer tick, so it can start and end between two steps of
        # this driver, and a capture started over HTTP from a thread was
        # seen only when a loaded machine slowed that tick (pass 29 found it
        # never seen in 3 of 3 runs alone). A client misses nothing by that:
        # get_modal_job_status keeps the outcome once the job has ended, which
        # bl_mcp_capture_outcome_reaches_client holds.
        cap = local_tool("capture_static_deformation",
                         {"group_uuid": static_g, "object_name": "Paddle"})
        observe()
        yield from wait_job_end(60.0)
        pin = local_tool("capture_pin_deformation",
                         {"group_uuid": pin_g, "vertex_group_identifier": "PinSheet::PinVG"})
        observe()
        yield from wait_job_end(60.0)
        yield from call("remove_object_from_group",
                        {"group_uuid": pin_g, "object_name": "PinSheet"})
        result["phases"].append({"capture": cap["text"][:200], "pin": pin["text"][:200]})
        # ---- encode, build, run ----------------------------------------
        mark("transfer")
        pressed = ui("solver.transfer")
        observe()
        ok = yield from until(lambda: remote_status() == "Ready to Run"
                              and not enc.is_active() and not com.busy(), 240.0)
        if not ok:
            raise RuntimeError("build: %r %r" % (pressed, remote_status()))
        yield from pause(0.3)
        mark("run")
        # One cache file per pump tick from here on, so frames wait and a
        # frame is held part written between ticks.
        budget = client.PUMP_BUDGET_S
        client.PUMP_BUDGET_S = 0.0
        # Pressed in this step and looked at in it: the engine moves on only
        # in a later main-thread tick, so the Run is seen before the server
        # takes it up.
        started = local_tool("run_simulation")
        observe()
        ok = yield from until(lambda: remote_status() in ("Ready to Run", "Resumable")
                              and (com.info.response or {}).get("frame", 0) >= FRAMES - 1
                              and not com.busy() and not com.animation.frame
                              and not com.applying, 240.0)
        result["phases"].append({"run": started["text"][:200], "ended": ok})
        yield from pause(0.5)
        # ---- fetch, one cache file per pump tick ----------------------
        mark("fetch")
        # The run's last live frames may still come in: the fetch is
        # pressed once nothing does.
        fetch = local_tool("fetch_animation")
        tries = 0
        while not fetch["ok"] and "fetching or applying" in fetch["text"] and tries < 100:
            tries += 1
            yield from pause(0.2)
            fetch = local_tool("fetch_animation")
        observe()
        # The copy is made in the step that pressed Fetch All, so the fetch
        # downloads, drops the earlier upload's artifacts and applies its
        # first frame with the copy active. Before the fix that first apply
        # bound the frames to the copy: they were recorded in its scene, and
        # once the first scene was back they waited for the copy until the
        # watchdog failed the fetch.
        fc = None
        arrived = fetch["ok"]
        if arrived:
            fc = yield from full_copy_start()
            yield from pause(1.0)
            window().scene = bpy.data.scenes[MAIN]
        done = yield from until(lambda: not com.busy() and not com.animation.frame
                                and not com.applying, 120.0)
        client.PUMP_BUDGET_S = budget
        fstatus = yield from call("get_fetch_status")
        last_fetch = fstatus["payload"].get("last_fetch") or {}
        fetched_main = list(groups.get_addon_data(bpy.data.scenes[MAIN]).state
                            .convert_fetched_frames_to_list())
        caches = caches_on_disk()
        if fc is not None:
            verdict, detail = full_copy_end(fc)
            caches_after = caches_on_disk()
            dh.record("D_full_copy_under_fetch",
                      fetch["ok"] and done and all(verdict.values())
                      and last_fetch.get("level") == "INFO"
                      and len(fetched_main) >= FRAMES - 1
                      and caches == caches_after and all(caches_after.values())
                      and len(caches_after) == len(SHEETS),
                      {"verdict": verdict, "detail": detail, "fetched": len(fetched_main),
                       "last_fetch": last_fetch,
                       "caches": caches, "caches_after": caches_after})
        else:
            dh.record("D_full_copy_under_fetch", False, {"fetch": fetch["text"][:300],
                                                         "arrived": arrived})
        yield from pause(0.3)
        # ---- bake ------------------------------------------------------
        mark("bake")
        # Started and copied in one step, so the copy is made while it runs.
        bake = local_tool("bake_group_animation",
                          {"group_uuid": sheet_g["S1"], "object_name": "S1"})
        observe()
        fc = None
        if bake_ops.is_bake_running():
            fc = yield from full_copy_start()
            yield from pause(0.5)
            window().scene = bpy.data.scenes[MAIN]
        yield from wait_job_end(60.0)
        outcome = ((yield from call("get_modal_job_status"))["payload"]
                   .get("last_outcomes") or {}).get("bake") or {}
        s1 = bpy.data.objects.get("S1")
        keys = len(s1.data.shape_keys.key_blocks) if s1 and s1.data.shape_keys else 0
        if fc is not None:
            verdict, detail = full_copy_end(fc)
            dh.record("C_full_copy_under_bake",
                      bake["ok"] and outcome.get("level") == "INFO" and keys > 1
                      and all(verdict.values()) and all(caches_on_disk().values()),
                      {"verdict": verdict, "detail": detail, "outcome": outcome,
                       "keys": keys, "caches": caches_on_disk()})
        else:
            dh.record("C_full_copy_under_bake", False, {"bake": bake["text"][:300]})
        # ---- render ----------------------------------------------------
        mark("render")
        rendering = local_tool("render_animation", {"overwrite": True})
        observe()
        fc = None
        if dbg.is_render_anim_running():
            fc = yield from full_copy_start()
            yield from pause(0.3)
            window().scene = bpy.data.scenes[MAIN]
        yield from wait_job_end(120.0)
        run = dbg.last_render_run() or {}
        if fc is not None:
            verdict, detail = full_copy_end(fc)
            dh.record("E_full_copy_under_render",
                      # The render is of the scene it started on: the copy
                      # made active ends it, saying so.
                      rendering["ok"] and run.get("outcome") == "failed"
                      and "active scene changed" in str(run.get("error"))
                      and all(verdict.values()) and all(caches_on_disk().values()),
                      {"verdict": verdict, "detail": detail, "last_run": run,
                       "caches": caches_on_disk()})
        else:
            dh.record("E_full_copy_under_render", False, {"render": rendering["text"][:300]})
        # ---- resolve (the button: a child process under a modal) -------
        mark("resolve")
        # Two sheets closer than their contact offsets: Resolve opens them.
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.6,
                                        location=(0.0, -2.0, 0.5))
        t1 = bpy.context.active_object
        t1.name = "Tangle1"
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=6, y_subdivisions=6, size=0.6,
                                        location=(0.05, -2.0, 0.5002))
        t2 = bpy.context.active_object
        t2.name = "Tangle2"
        group("SHELL", ["Tangle1", "Tangle2"], "GTangle")
        before_t = (mesh_hash(t1), mesh_hash(t2))
        for o in bpy.context.view_layer.objects:
            o.select_set(o.name in ("Tangle1", "Tangle2"))
        bpy.context.view_layer.objects.active = t1
        started_r = ui("object.resolve_all_intersections", "INVOKE_DEFAULT", selected_only=True)
        observe()
        fc = None
        if iso.get_busy() is not None:
            fc = yield from full_copy_start()
            yield from pause(0.3)
            window().scene = bpy.data.scenes[MAIN]
        yield from wait_job_end(120.0)
        report = imp(".mesh_ops.shell_intersection_ops").get_last_report()
        after_t = (mesh_hash(t1), mesh_hash(t2))
        if fc is not None:
            verdict, detail = full_copy_end(fc)
            dh.record("F_full_copy_under_resolve",
                      report is not None and after_t != before_t
                      and all(verdict.values()),
                      {"verdict": verdict, "detail": detail, "started": str(started_r),
                       "report": str(report)[:300], "moved": after_t != before_t})
        else:
            dh.record("F_full_copy_under_resolve", False,
                      {"started": str(started_r), "report": str(report)[:300]})
        yield from pause(0.3)

        # ---- the verdicts ----------------------------------------------
        need = {"bake", "static_capture", "pin_capture", "render", "encode", "resolve",
                "frames_waiting", "frame_in_hand", "run_start", "running"}
        fetch_seen = bool({"fetching", "applying"} & obs["labels"])
        missing = sorted(need - obs["labels"]) + ([] if fetch_seen else ["fetching|applying"])
        dh.record("A_real_jobs_set_what_their_standins_set",
                  not obs["unfaithful"] and not missing,
                  {"unfaithful": list(obs["unfaithful"].values()),
                   "missing": missing,
                   "seen": [list(v) for v in obs["seen"].values()],
                   "outside": list(obs["outside"].values())[:20]})
        wrong = {",".join(k): v["bad"] for k, v in obs["probes"].items() if v["bad"]}
        result["probes"] = {",".join(k): v for k, v in obs["probes"].items()}
        dh.record("B_real_jobs_refuse_as_the_matrix_says",
                  not wrong and len(obs["probes"]) >= 8,
                  {"wrong": wrong, "probed": [",".join(k) for k in obs["probes"]],
                   "unstable": obs["unstable"]})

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
    matrix = json.loads(MATRIX.read_text(encoding="utf-8"))
    return dl.DRIVER_LIB + ml.MCP_LIB + jl.JOB_LIB + "\nMATRIX = " + repr(matrix) + "\n" + (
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
