# File: scenarios/bl_mcp_real_solve_object_types.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The whole MCP flow over a real solve, for every kind of object at once, with
# Blender's own event loop running the operators and timers as it does for an
# artist. Every request goes over HTTP to the add-on's MCP server; every
# verdict is read back from Blender, not from the tool's reply.
#
# One scene holds a pinned SHELL sheet, a free SOLID cube, a ROD Bezier curve
# pinned at one end, a ROD Hair Curves object held at its roots, a SAND cloud
# and a STATIC floor. Gravity pulls every dynamic one down.
#
#   A. transfer_builds -- transfer_data, and get_remote_status reaches the
#      ready state with no error.
#   B. status_moves_while_running -- run_simulation, and get_remote_status
#      read while the run goes reports it running at more than one frame.
#   C. update_params_refused_while_running -- refused during the run, and
#      the run still ends with every frame.
#   D. fetch_brings_every_type -- fetch_animation and get_fetch_status: every
#      frame fetched, none unfetched, and each dynamic object shows a pose at
#      the last frame that differs from its first, the floor does not move.
#   E. statistics_for_every_dynamic_object -- get_object_statistics answers
#      for each dynamic object, and its SPEED equals what the panel's CSV
#      export writes for the same frame.
#   F. fetch_status_agrees_after_undo -- after a real fetch, an undo: what
#      get_fetch_status reports agrees with what the objects carry.
#   G. clear_then_fetch_again -- clear_local_animation takes every cache
#      away and the record of fetched frames; fetch_animation brings them
#      back.
#   H. bake_keeps_the_pose -- bake_all_animation, polled through
#      get_modal_job_status: each baked object shows at a middle frame the
#      pose the cache showed there, and the Hair Curves object, which keeps
#      its cache, is named.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# Long enough per step that the run can be watched while it goes.
KNOBS = {"PPF_STEP_DELAY_MS": "60"}
# Its subject is the event loop running the operators' modals and the
# add-on's poll timer, and the undo history, so it is left out where Blender
# runs --background (the Windows CI leg).
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_transfer_builds",
    "B_status_moves_while_running",
    "C_update_params_refused_while_running",
    "D_fetch_brings_every_type",
    "E_statistics_for_every_dynamic_object",
    "F_fetch_status_agrees_after_undo",
    "G_clear_then_fetch_again",
    "H_bake_keeps_the_pose",
)

_DRIVER_BODY = r"""
import csv
import os
import tempfile
import traceback
import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_real_solve_object_types"
# The panel's minimum. The run writes FRAMES - 1 frames after the starting
# one, which is the objects' own pose.
FRAMES = 10


import faulthandler
import sys as _sys
faulthandler.enable(file=_sys.stdout, all_threads=True)


def mark(msg):
    # Printed as it happens: a crash leaves no result file to read.
    print("[real_solve_types] " + msg, flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


def positions(obj):
    # What the viewport shows for the object at the current frame.
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    if obj.type == "MESH":
        # A Sand cloud draws its grains through a Particle Mesh modifier that
        # replaces the points with spheres; the points are what is compared.
        hidden = [m for m in obj.modifiers
                  if m.type == "NODES" and m.show_viewport]
        for m in hidden:
            m.show_viewport = False
        try:
            deps.update()
            ev = obj.evaluated_get(deps)
            mesh = ev.to_mesh()
            out = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
            mesh.vertices.foreach_get("co", out)
            ev.to_mesh_clear()
        finally:
            for m in hidden:
                m.show_viewport = True
        return out.reshape(-1, 3)
    if obj.type == "CURVE":
        pts = [tuple(bp.co) for sp in obj.data.splines for bp in sp.bezier_points]
        return np.array(pts, dtype=np.float64)
    if obj.type == "CURVES":
        data = obj.evaluated_get(deps).data
        out = np.empty(len(data.points) * 3, dtype=np.float32)
        data.attributes["position"].data.foreach_get("vector", out)
        return out.reshape(-1, 3).astype(np.float64)
    raise RuntimeError("no positions for " + obj.type)


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    process_tasks = __import__(pkg + ".mcp.task_system",
                               fromlist=["process_mcp_tasks"]).process_mcp_tasks

    # ---- the scene, built as an artist would ---------------------------
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, -1.0))
    floor = bpy.context.active_object
    floor.name = "Floor"
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                    size=0.4, location=(-1.0, 0.0, 0.5))
    sheet = bpy.context.active_object
    sheet.name = "Sheet"
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(1.0, 0.0, 0.5))
    block = bpy.context.active_object
    block.name = "Block"
    curve_data = bpy.data.curves.new(name="Rod", type="CURVE")
    curve_data.dimensions = "3D"
    spline = curve_data.splines.new(type="BEZIER")
    spline.bezier_points.add(count=3)
    for i, bp in enumerate(spline.bezier_points):
        bp.co = (0.15 * i, 0.0, 0.0)
        bp.handle_left = (0.15 * i - 0.05, 0.0, 0.0)
        bp.handle_right = (0.15 * i + 0.05, 0.0, 0.0)
    rod = bpy.data.objects.new("Rod", curve_data)
    rod.location = (0.0, 1.0, 0.5)
    bpy.context.collection.objects.link(rod)
    hair_data = bpy.data.hair_curves.new("Hair")
    hair_data.add_curves([5, 5])
    groom = np.array([[0.06 * i, 0.1 * s, 0.0] for s in range(2) for i in range(5)],
                     dtype=np.float32)
    hair_data.attributes["position"].data.foreach_set("vector", groom.ravel())
    hair = bpy.data.objects.new("Hair", hair_data)
    hair.location = (0.0, -1.0, 0.5)
    bpy.context.collection.objects.link(hair)
    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=0.15,
                                          location=(1.0, 1.0, 0.5))
    sand = bpy.context.active_object
    sand.name = "Sand"
    dh.save_blend(PROBE_DIR, "mcp_real_solve_object_types.blend")
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                              frame_rate=25, gravity=(0.0, 0.0, -9.8))

    def sync_tool(name, arguments=None):
        payload, raw = mcp_tool(pkg, url, name, arguments or {}, timeout=30.0)
        if raw.get("isError"):
            raise RuntimeError("setup %s refused: %r" % (name, payload or raw))
        return payload

    def group(kind, names):
        uuid = sync_tool("create_group", {"name": kind.title(), "type": kind})["group_uuid"]
        sync_tool("add_objects_to_group", {"group_uuid": uuid, "object_names": names})
        return uuid

    sheet_g = group("SHELL", ["Sheet"])
    sync_tool("create_vertex_group", {"object_name": "Sheet", "name": "Edge",
                                      "indices": [0, 1, 2, 3]})
    sync_tool("add_pin_vertex_group", {"group_uuid": sheet_g,
                                       "vertex_group_identifier": "Sheet::Edge"})
    group("SOLID", ["Block"])
    rod_g = group("ROD", ["Rod"])
    sync_tool("add_pin_vertex_group", {"group_uuid": rod_g,
                                       "vertex_group_identifier": "Rod::Root",
                                       "indices": [0]})
    hair_g = group("ROD", ["Hair"])
    if not any(p.get("vertex_group_identifier", p.get("identifier", "")).endswith("Roots")
               for p in (sync_tool("list_pins", {"group_uuid": hair_g}).get("pins") or [])):
        sync_tool("add_pin_vertex_group", {"group_uuid": hair_g,
                                           "vertex_group_identifier": "Hair::Roots"})
    converted = sync_tool("convert_to_particle_mesh",
                          {"object_name": "Sand", "grain_radius": 0.04})
    group("SAND", ["Sand"])
    group("STATIC", ["Floor"])
    dh.log("setup: sand %r" % (converted,))
    # Held by name: an undo frees the ID blocks, so a reference kept across
    # one points at freed memory.
    DYNAMIC = ("Sheet", "Block", "Rod", "Hair", "Sand")
    MESHES = ("Sheet", "Block", "Sand")
    ALL = DYNAMIC + ("Floor",)

    def ob(name):
        return bpy.data.objects[name]
    START = __import__(pkg + ".core.encoder", fromlist=["resolve_start_frame"]) \
        .resolve_start_frame(root.state)
    bpy.context.scene.frame_set(START)
    rest = {n: positions(ob(n)) for n in ALL}
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)

    def call(name, arguments=None, timeout=60.0):
        # One request on a worker; the event loop runs while it waits, and
        # the add-on's own timer drains the task queue.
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
                "payload": mcp_tool_payload(envelope) if "result" in envelope else {},
                "text": ((res.get("content") or [{}])[0].get("text", "")
                         if res else str(envelope.get("error")))[:400]}
    call.n = 100

    def solver():
        return dh.facade.engine.state.solver.name

    def wait_status(predicate, timeout, every=0.2):
        # get_remote_status over MCP until *predicate* holds on it.
        seen = []
        waited = 0.0
        while waited < timeout:
            st = yield from call("get_remote_status")
            p = st["payload"]
            seen.append((p.get("current_status"), (p.get("server_response") or {}).get("frame")))
            if predicate(p):
                return True, p, seen
            waited += every + 0.05
            yield every
        return False, p, seen

    def wait_fetch(timeout=90.0):
        waited = 0.0
        while waited < timeout:
            st = yield from call("get_fetch_status")
            p = st["payload"]
            if p.get("last_fetch") is not None and not dh.com.busy():
                return p
            waited += 0.25
            yield 0.2
        return p

    def stop_playback():
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen and screen.is_animation_playing:
                with bpy.context.temp_override(window=window, screen=screen):
                    bpy.ops.screen.animation_cancel(restore_frame=False)

    def poses(frame):
        bpy.context.scene.frame_set(frame)
        return {n: positions(ob(n)) for n in ALL}

    def moved(a, b):
        # The largest coordinate change, or None when the two do not hold
        # the same points (an empty one included).
        if a.shape != b.shape or a.size == 0:
            return None
        return float(np.max(np.abs(a - b)))

    def session():
        # ---- A ---------------------------------------------------------
        sent = yield from call("transfer_data")
        ok, last, seen = yield from wait_status(
            lambda p: p.get("current_status") == "Ready to Run" or p.get("error"), 240.0)
        dh.record("A_transfer_builds",
                  sent["ok"] and ok and not last.get("error") and solver() == "READY",
                  {"sent": sent, "last": {k: last.get(k) for k in
                                          ("current_status", "error", "server_error",
                                           "violations")},
                   "solver": solver(), "seen": seen[-8:]})
        if solver() != "READY":
            return

        # ---- B, C ------------------------------------------------------
        started = yield from call("run_simulation")
        frames_seen = set()
        statuses = set()
        refused_update = None
        waited = 0.0
        while waited < 240.0:
            st = yield from call("get_remote_status")
            p = st["payload"]
            statuses.add(p.get("current_status"))
            running = solver() in ("STARTING", "RUNNING")
            if running:
                frames_seen.add((p.get("server_response") or {}).get("frame"))
                if refused_update is None and len(frames_seen) >= 2:
                    refused_update = yield from call("update_params")
            if solver() in ("READY", "RESUMABLE", "FAILED") and frames_seen:
                break
            waited += 0.15
            yield 0.1
        frames_seen.discard(None)
        dh.record("B_status_moves_while_running",
                  started["ok"] and len(frames_seen) >= 2,
                  {"started": started, "frames_seen": sorted(frames_seen),
                   "statuses": sorted(s for s in statuses if s), "solver": solver()})
        # The run ends with every frame on the server.
        ok, last, seen = yield from wait_status(
            lambda p: (p.get("server_response") or {}).get("frame", 0) >= FRAMES - 1
            and solver() in ("READY", "RESUMABLE"), 60.0)
        dh.record("C_update_params_refused_while_running",
                  refused_update is not None and not refused_update["ok"] and ok,
                  {"update": refused_update, "end": seen[-4:], "solver": solver()})

        # ---- D ---------------------------------------------------------
        yield 1.0
        mark("D: fetch")
        fetch = yield from call("fetch_animation")
        status = yield from wait_fetch()
        mark("D: fetched")
        stop_playback()
        timeline = (bpy.context.scene.frame_start, bpy.context.scene.frame_end)
        last_pose = poses(START + FRAMES - 1)
        first_pose = poses(START)
        movement = {n: moved(last_pose[n], first_pose[n]) for n in last_pose}
        matches_rest = {n: moved(first_pose[n], rest[n]) for n in first_pose}
        dh.record("D_fetch_brings_every_type",
                  fetch["ok"] and (status.get("last_fetch") or {}).get("level") == "INFO"
                  and status.get("fetched_count") == FRAMES - 1
                  and status.get("fetched_frames") == list(range(START + 1, START + FRAMES))
                  # Blender's default End, past the run, is left alone.
                  and timeline[1] == 250
                  and status.get("unfetched_count") == 0
                  and all((movement[n] or 0.0) > 1e-3 for n in DYNAMIC)
                  and movement["Floor"] == 0.0,
                  {"fetch": fetch, "timeline": timeline, "start": START,
                   "status": {k: status.get(k) for k in
                                              ("fetched_frames", "fetched_count",
                                               "unfetched_count", "last_fetch")},
                   "movement": movement, "first_vs_rest": matches_rest,
                   "points": {n: [list(first_pose[n].shape), list(last_pose[n].shape),
                                  list(rest[n].shape)] for n in first_pose}})

        # ---- E ---------------------------------------------------------
        tmp = tempfile.mkdtemp(prefix="mcp_types_stats_")
        stats = {}
        stats_ok = True
        listed = yield from call("list_statistics_objects")
        for name in DYNAMIC:
            o = ob(name)
            one = yield from call("get_object_statistics",
                                  {"object_name": o.name, "frame": 4})
            speed = next((c.get("value") for c in one["payload"].get("channels", [])
                          if c.get("id") == "SPEED"), None)
            uuid = one["payload"].get("object_uuid")
            path = os.path.join(tmp, o.name + ".csv")
            panel = None
            try:
                bpy.ops.solver.export_statistics_csv(
                    "EXEC_DEFAULT", filepath=path, object_uuid=uuid or "",
                    channel="SPEED")
                with open(path, newline="", encoding="utf-8") as f:
                    rows = list(csv.reader(f))
                panel = next((float(r_[2]) for r_ in rows[1:] if r_[0] == "4"), None)
            except Exception as exc:
                panel = "error: %s" % exc
            stats[o.name] = {"ok": one["ok"], "speed": speed, "panel": panel,
                             "text": one["text"] if not one["ok"] else ""}
            stats_ok = (stats_ok and one["ok"] and speed is not None
                        and isinstance(panel, float)
                        and abs(panel - speed) <= 1e-5 * max(1.0, abs(speed)))
        dh.record("E_statistics_for_every_dynamic_object", stats_ok,
                  {"stats": stats, "listed": listed["payload"]})

        # ---- F ---------------------------------------------------------
        # An undo after a real fetch, and a redo: Blender crashed reading the
        # Hair Curves object's cache modifier afterwards, since the step had
        # freed the node group it ran. What a step does not rewind is what
        # the files on disk hold, so every object goes on showing the solve.
        window = bpy.context.window_manager.windows[0]
        before = yield from call("get_fetch_status")
        shown = poses(START + FRAMES - 1)
        rounds = {}
        # First with the fetch in no step, as it is right after one; then
        # across a step pushed after it, as any edit of the artist's makes.
        for step in ("undo", "redo", "push", "undo_pushed", "redo_pushed"):
            if step == "push":
                with bpy.context.temp_override(window=window):
                    bpy.ops.ed.undo_push(message="an edit after the fetch")
                continue
            mark("F: " + step)
            op = getattr(bpy.ops.ed, step.split("_")[0])
            with bpy.context.temp_override(window=window):
                taken = op.poll() and op()
            mark("F: %s %r" % (step, taken))
            # The modal pump binds what the step took off on its next ticks.
            yield 1.0
            status = yield from call("get_fetch_status")
            caches = yield from call("get_cache_status")
            hair = ob("Hair") if "Hair" in bpy.data.objects else None
            groups = {n: (ob(n).modifiers.get("ContactSolverCache").node_group.name
                          if ob(n).modifiers.get("ContactSolverCache") is not None
                          and ob(n).modifiers.get("ContactSolverCache").type == "NODES"
                          else None)
                      for n in DYNAMIC if ob(n).type == "CURVES"}
            again = poses(START + FRAMES - 1)
            rounds[step] = {
                "taken": str(taken),
                "fetched": status["payload"].get("fetched_count"),
                "unfetched": status["payload"].get("unfetched_count"),
                "missing": caches["payload"].get("missing_pc2_paths"),
                "hair_groups": groups,
                "drift": {n: moved(again[n], shown[n]) for n in again},
            }
        dh.record("F_fetch_status_agrees_after_undo",
                  all(r_["taken"] == "{'FINISHED'}" and r_["fetched"] == before["payload"].get("fetched_count")
                      and r_["unfetched"] == 0 and r_["missing"] == []
                      and all(v is not None and v < 1e-5 for v in r_["drift"].values())
                      for r_ in rounds.values()),
                  {"before": before["payload"].get("fetched_count"), "rounds": rounds})
        mark("G: clear")

        # ---- G ---------------------------------------------------------
        cleared = yield from call("clear_local_animation")
        after_clear = yield from call("get_fetch_status")
        cache_left = {n: [m.name for m in ob(n).modifiers] for n in MESHES}
        clear_pose = poses(START + FRAMES - 1)
        still = {n: moved(clear_pose[n], rest[n]) for n in clear_pose}
        mark("G: refetch")
        refetch = yield from call("fetch_animation")
        status2 = yield from wait_fetch()
        stop_playback()
        again = poses(START + FRAMES - 1)
        same = {n: moved(again[n], last_pose[n]) for n in again}
        dh.record("G_clear_then_fetch_again",
                  cleared["ok"] and after_clear["payload"].get("fetched_count") == 0
                  and all(v is not None and v < 1e-6 for v in still.values())
                  and refetch["ok"] and status2.get("fetched_count") == FRAMES - 1
                  and all(v is not None and v < 1e-5 for v in same.values()),
                  {"cleared": cleared, "after_clear": after_clear["payload"].get("fetched_count"),
                   "modifiers_after_clear": cache_left, "pose_vs_rest_after_clear": still,
                   "refetch": refetch, "fetched_again": status2.get("fetched_count"),
                   "pose_vs_first_fetch": same})

        # ---- H ---------------------------------------------------------
        mark("H: bake")
        mid = poses(START + 4)
        baked = yield from call("bake_all_animation")
        waited = 0.0
        job = {}
        while waited < 120.0:
            j = yield from call("get_modal_job_status")
            job = j["payload"]
            if not job.get("running_jobs"):
                break
            waited += 0.3
            yield 0.25
        after_bake = poses(START + 4)
        drift = {n: moved(after_bake[n], mid[n]) for n in after_bake}
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        dh.record("H_bake_keeps_the_pose",
                  baked["ok"] and outcome.get("level") in ("INFO", "WARNING")
                  and all(v is not None and v < 1e-4 for v in drift.values())
                  and outcome.get("unbaked_hair_curves") == ["Hair"],
                  {"baked": baked, "outcome": outcome, "drift": drift,
                   "modifiers": {n: [m.name for m in ob(n).modifiers]
                                 for n in MESHES}})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            mcp_mod.stop_mcp_server()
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
