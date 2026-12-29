# File: scenarios/bl_mcp_real_solve_bakes.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What follows a real multi-type solve over MCP: the exports, the three bakes
# bl_mcp_real_solve_object_types does not run, an add-on reload in the middle
# of a fetch and of a bake, an undo across two scenes, and the panel's
# statistics box against get_remote_status. Blender's own event loop runs the
# operators and timers; every verdict is read back from Blender.
#
# One scene holds a pinned SHELL sheet, a free SOLID block, a PDRD body, a
# ROD curve pinned at one end and a STATIC floor; gravity pulls them down.
# The block and the body are cubes of one mesh, which is how this scene found
# that a mesh was shared across group types (the PDRD body was handed the
# block's tetrahedralized asset and the build failed); the small test of
# that is bl_shared_mesh_across_group_types.
#
#   A. solve_moves_every_type -- transfer, run and fetch: every dynamic
#      object, the PDRD body included, shows a last pose that differs from
#      its first, and the floor does not move.
#   B. statistics_box_matches_status -- the Backend Communicator panel,
#      drawn into a recording layout, shows the statistics box
#      get_remote_status reports: the same title and every row, key and
#      value, as text.
#   C. exports_after_the_solve -- export_alembic and export_usd write their
#      files, and name the rod as left out.
#   D. reload_during_fetch -- clear_local_animation, fetch_animation and an
#      add-on reload right after it: the MCP server answers afterwards,
#      get_fetch_status lists only frames whose cache is on disk, no job is
#      left running, and after connect a fetch brings every frame.
#   E. undo_across_two_scenes_after_fetch -- a second scene made active and
#      an undo step pushed there, then undo and redo across the switch back:
#      get_fetch_status agrees before and after and the poses still show the
#      solve.
#   F. bake_group_single_frame -- the block takes the cached pose at the
#      current frame and leaves its group.
#   G. reload_during_bake -- bake_group_animation on the sheet, then an
#      add-on reload: get_modal_job_status shows the bake not running and
#      its outcome as cut short (or done), and a second bake completes with
#      keyframes that reproduce the cached pose.
#   H. bake_all_single_frame -- the PDRD body and the rod take their cached
#      poses at the current frame and leave their groups.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
# Its subject is the event loop running the operators' modals, the add-on's
# timers across a reload and the undo history, so it is left out where
# Blender runs --background (the Windows CI leg).
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_solve_moves_every_type",
    "B_statistics_box_matches_status",
    "C_exports_after_the_solve",
    "D_reload_during_fetch",
    "E_undo_across_two_scenes_after_fetch",
    "F_bake_group_single_frame",
    "G_reload_during_bake",
    "H_bake_all_single_frame",
)

# The scenario is registered as three (this one, ``_part2`` and ``_part3``) so
# that each takes a third of the time on a CI runner. Each one builds the
# scene and solves and fetches it (A), then runs its own sections, in the
# order they have here; the sections do not use each other's results, except
# F, G and H, which stay together because Bake All in H takes whatever F and G
# left in a group.
SECTIONS = (
    ("A", "B", "C"),
    ("A", "D", "E"),
    ("A", "F", "G", "H"),
)

_DRIVER_BODY = r"""
import faulthandler
import importlib
import os
import sys as _sys
import tempfile
import traceback
import numpy as np

faulthandler.enable(file=_sys.stdout, all_threads=True)
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_real_solve_bakes"
FRAMES = 12


_T0 = __import__("time").monotonic()


def mark(msg):
    # With the seconds since the driver began: where a long run spends its time.
    print("[real_solve_bakes] +%.1fs %s" % (__import__("time").monotonic() - _T0, msg), flush=True)


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


def positions(obj):
    deps = bpy.context.evaluated_depsgraph_get()
    deps.update()
    if obj.type == "MESH":
        ev = obj.evaluated_get(deps)
        mesh = ev.to_mesh()
        out = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", out)
        ev.to_mesh_clear()
        return (np.array(obj.matrix_world)[:3, :3] @ out.reshape(-1, 3).T).T \
            + np.array(obj.matrix_world)[:3, 3]
    if obj.type == "CURVE":
        ev = obj.evaluated_get(deps)
        pts = [tuple(bp.co) for sp in ev.data.splines for bp in sp.bezier_points]
        return np.array(pts, dtype=np.float64)
    raise RuntimeError("no positions for " + obj.type)


class Recorder:
    # A UILayout stand-in that keeps the text the panel draws, in order. A
    # label takes text only as a str, as Blender's does.
    def __init__(self, out):
        self._out = out

    def label(self, text="", **_kw):
        if not isinstance(text, str):
            raise TypeError("label text must be str, not %s" % type(text).__name__)
        self._out.append(("label", text))
        return self

    def prop(self, owner, name, text=None, **_kw):
        self._out.append(("prop", text if text is not None else name))
        return self

    def __getattr__(self, name):
        def method(*_a, **_kw):
            return Recorder(self._out)
        return method

    def __setattr__(self, name, value):
        object.__setattr__(self, name, value)


try:
    dh = DriverHelpers(pkg, result)
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, -1.0))
    bpy.context.active_object.name = "Floor"
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                    size=0.4, location=(-1.0, 0.0, 0.5))
    bpy.context.active_object.name = "Sheet"
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(1.0, 0.0, 0.5))
    bpy.context.active_object.name = "Block"
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(1.0, 1.0, 0.5))
    bpy.context.active_object.name = "Body"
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
    dh.save_blend(PROBE_DIR, "mcp_real_solve_bakes.blend")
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
    block_g = group("SOLID", ["Block"])
    body_g = group("PDRD", ["Body"])
    rod_g = group("ROD", ["Rod"])
    sync_tool("add_pin_vertex_group", {"group_uuid": rod_g,
                                       "vertex_group_identifier": "Rod::Root",
                                       "indices": [0]})
    group("STATIC", ["Floor"])
    DYNAMIC = ("Sheet", "Block", "Body", "Rod")
    ALL = DYNAMIC + ("Floor",)

    def ob(name):
        return bpy.data.objects[name]
    START = __import__(pkg + ".core.encoder", fromlist=["resolve_start_frame"]) \
        .resolve_start_frame(root.state)
    LAST = START + FRAMES - 1
    MID = START + FRAMES // 2
    bpy.context.scene.frame_set(START)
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
        return p, {"status": p.get("current_status"),
                   "frame": (p.get("server_response") or {}).get("frame"),
                   "error": p.get("error")}

    def wait_remote(predicate, timeout, every=0.2):
        waited, seen = 0.0, []
        while waited < timeout:
            p, st = yield from remote()
            if not seen or seen[-1] != st:
                seen.append(st)
            if predicate(st):
                return True, p, seen
            waited += every + 0.05
            yield every
        return False, p, seen

    def com_busy():
        # The communicator of the add-on as it is now: a reload replaces the
        # module, and the helper's handle keeps pointing at the old one, which
        # stays busy for good, so a wait on it ran its whole timeout.
        return __import__(pkg + ".core.facade", fromlist=["communicator"]).communicator.busy()

    def wait_fetch(timeout=120.0):
        waited = 0.0
        p = {}
        while waited < timeout:
            st = yield from call("get_fetch_status")
            p = st["payload"]
            if p.get("last_fetch") is not None and not com_busy():
                return p
            waited += 0.25
            yield 0.2
        return p

    def wait_jobs(timeout=120.0):
        waited = 0.0
        job = {}
        while waited < timeout:
            j = yield from call("get_modal_job_status")
            job = j["payload"]
            if not job.get("running_jobs"):
                return job
            waited += 0.3
            yield 0.25
        return job

    def reload_addon():
        reload_mod = importlib.import_module(pkg + ".core.reload_server")
        outcome = {}
        reload_mod.ReloadServer().perform_full_reload(
            on_success=lambda: outcome.update(done=True),
            on_error=lambda phase, exc: outcome.update(error="%s: %s" % (phase, exc)))
        waited = 0.0
        while not outcome and waited < 30.0:
            waited += 0.1
            yield 0.1
        yield from mcp_wait_reload_settled(pkg)
        return outcome

    def stop_playback():
        for window in bpy.context.window_manager.windows:
            screen = window.screen
            if screen and screen.is_animation_playing:
                with bpy.context.temp_override(window=window, screen=screen):
                    bpy.ops.screen.animation_cancel(restore_frame=False)

    def poses(frame):
        bpy.context.scene.frame_set(frame)
        return {n: positions(ob(n)) for n in ALL if n in bpy.data.objects}

    def moved(a, b):
        if a is None or b is None or a.shape != b.shape or a.size == 0:
            return None
        return float(np.max(np.abs(a - b)))

    def cache_files_ok(status):
        # Every frame listed as fetched has its cache on disk, for every
        # dynamic object that still carries one.
        caches = yield from call("get_cache_status")
        return caches["payload"].get("missing_pc2_paths") == [], caches["payload"]

    def session():
        # ---- A ---------------------------------------------------------
        mark("A: start")
        sent = yield from call("transfer_data")
        ok, last, seen = yield from wait_remote(
            lambda s: s["status"] == "Ready to Run" or s["error"], 240.0)
        if not ok or last.get("error"):
            raise RuntimeError("build: %r %r" % (sent, seen[-5:]))
        mark("A: built")
        started = yield from call("run_simulation")
        ended, last, seen = yield from wait_remote(
            lambda s: s["status"] in ("Ready to Run", "Resumable")
            and (s["frame"] or 0) >= FRAMES - 1, 240.0)
        mark("A: run ended")
        yield 1.0
        fetch = yield from call("fetch_animation")
        status = yield from wait_fetch()
        mark("A: fetched")
        stop_playback()
        last_pose = poses(LAST)
        first_pose = poses(START)
        movement = {n: moved(last_pose[n], first_pose[n]) for n in ALL}
        dh.record("A_solve_moves_every_type",
                  started["ok"] and ended and fetch["ok"]
                  and status.get("fetched_count") == FRAMES - 1
                  and all((movement[n] or 0.0) > 1e-3 for n in DYNAMIC)
                  and movement["Floor"] == 0.0,
                  {"movement": movement, "seen": seen[-4:],
                   "status": {k: status.get(k) for k in ("fetched_count", "last_fetch")}})

        # ---- B ---------------------------------------------------------
        root.state.show_statistics = True
        p, _ = yield from remote()
        reported = p.get("statistics")
        drawn = []
        panel_cls = getattr(bpy.types, "MAIN_PT_RemotePanel")
        fake = type("FakePanel", (), {})()
        fake.layout = Recorder(drawn)
        draw_error = None
        try:
            panel_cls.draw(fake, bpy.context)
        except Exception as exc:
            draw_error = "%s: %s" % (type(exc).__name__, exc)
        texts = [t for _k, t in drawn]
        title_at = texts.index(reported["title"]) if reported and reported["title"] in texts else -1
        rows_drawn = {}
        if title_at >= 0:
            labels = [t for k, t in drawn[title_at + 1:] if k == "label"]
            for i in range(0, len(labels) - 1, 2):
                rows_drawn[labels[i]] = labels[i + 1]
        dh.record("B_statistics_box_matches_status",
                  draw_error is None and reported is not None
                  and reported.get("title") == "Average Statistics"
                  and bool(reported.get("rows"))
                  and all(rows_drawn.get(k) == str(v)
                          for k, v in reported["rows"].items()),
                  {"reported": reported, "drawn_rows": rows_drawn,
                   "draw_error": draw_error, "texts": texts[:60]})

        # ---- C ---------------------------------------------------------
        out = tempfile.mkdtemp(prefix="mcp_bakes_export_")
        abc = yield from call("export_alembic", {"filepath": os.path.join(out, "s.abc")}, timeout=120.0)
        usd = yield from call("export_usd", {"filepath": os.path.join(out, "s.usdc")}, timeout=120.0)
        sizes = {f: os.path.getsize(os.path.join(out, f)) for f in os.listdir(out)}
        dh.record("C_exports_after_the_solve",
                  abc["ok"] and usd["ok"]
                  and sizes.get("s.abc", 0) > 0 and sizes.get("s.usdc", 0) > 0
                  and abc["payload"].get("excluded_curves") == ["Rod"]
                  and usd["payload"].get("excluded_curves") == ["Rod"],
                  {"abc": abc["text"][:300], "usd": usd["text"][:300], "sizes": sizes})

        # ---- D ---------------------------------------------------------
        mark("D: clear, fetch, reload")
        cleared = yield from call("clear_local_animation")
        mark("D: cleared")
        refetch = yield from call("fetch_animation")
        mark("D: fetch asked")
        busy_at_reload = com_busy()
        outcome = yield from reload_addon()
        mark("D: reloaded %r busy=%r" % (outcome, busy_at_reload))
        info = yield from call("get_connection_info")
        mark("D: connection info")
        after = yield from call("get_fetch_status")
        jobs = yield from call("get_modal_job_status")
        files_ok, caches = yield from cache_files_ok(after["payload"])
        fetched_after = after["payload"].get("fetched_frames") or []
        joined = yield from call("connect")
        mark("D: connect asked")
        back, _p, seen_c = yield from wait_remote(
            lambda s: s["status"] in ("Ready to Run", "Resumable"), 60.0)
        mark("D: back online %r" % (back,))
        again = yield from call("fetch_animation")
        status2 = yield from wait_fetch()
        mark("D: second fetch done")
        stop_playback()
        same = {n: moved(poses(LAST)[n], last_pose[n]) for n in ALL}
        dh.record("D_reload_during_fetch",
                  cleared["ok"] and refetch["ok"] and outcome.get("done")
                  and info["answered"] and after["ok"] and files_ok
                  and not jobs["payload"].get("running_jobs")
                  and joined["ok"] and back and again["ok"]
                  and status2.get("fetched_count") == FRAMES - 1
                  and status2.get("unfetched_count") == 0
                  and all(v is not None and v < 1e-5 for v in same.values()),
                  {"busy_at_reload": busy_at_reload, "outcome": outcome,
                   "fetched_after_reload": fetched_after,
                   "last_fetch_after_reload": after["payload"].get("last_fetch"),
                   "caches": caches, "jobs": jobs["payload"].get("running_jobs"),
                   "connect": joined["text"][:200], "seen": seen_c[-3:],
                   "fetched_again": status2.get("fetched_count"), "pose_drift": same})

        # ---- E ---------------------------------------------------------
        mark("E: two scenes")
        window = bpy.context.window_manager.windows[0]
        # Names, not Scene references: an undo step rebuilds the ID blocks,
        # so a reference taken before it no longer points at anything.
        main_name = window.scene.name
        before = yield from call("get_fetch_status")
        shown = poses(LAST)
        other_name = bpy.data.scenes.new("Other").name
        rounds = {}
        for step in ("to_other", "push_other", "to_main", "undo", "undo2", "redo", "redo2"):
            if step == "to_other":
                window.scene = bpy.data.scenes[other_name]
            elif step == "to_main":
                window.scene = bpy.data.scenes[main_name]
            elif step == "push_other":
                with bpy.context.temp_override(window=window):
                    bpy.ops.ed.undo_push(message="an edit in another scene")
            else:
                op = getattr(bpy.ops.ed, step.rstrip("2"))
                with bpy.context.temp_override(window=window):
                    taken = op.poll() and op()
                rounds[step] = {"taken": str(taken), "scene": window.scene.name}
            yield 1.0
        if window.scene.name != main_name:
            window.scene = bpy.data.scenes[main_name]
            yield 1.0
        status_e = yield from call("get_fetch_status")
        files_e, caches_e = yield from cache_files_ok(status_e["payload"])
        drift = {n: moved(poses(LAST)[n], shown[n]) for n in ALL}
        dh.record("E_undo_across_two_scenes_after_fetch",
                  status_e["ok"]
                  and status_e["payload"].get("fetched_frames") == before["payload"].get("fetched_frames")
                  and status_e["payload"].get("unfetched_count") == 0 and files_e
                  and all(v is not None and v < 1e-5 for v in drift.values()),
                  {"rounds": rounds, "scene": window.scene.name,
                   "before": before["payload"].get("fetched_count"),
                   "after": status_e["payload"].get("fetched_count"),
                   "caches": caches_e, "drift": drift})

        # ---- F ---------------------------------------------------------
        mark("F: bake single frame")
        cached = poses(MID)
        single = yield from call("bake_group_single_frame",
                                 {"group_uuid": block_g, "object_name": "Block"})
        bpy.context.scene.frame_set(START)
        still_mid = positions(ob("Block"))
        in_group = yield from call("get_group_objects", {"group_uuid": block_g})
        names = [o.get("name") for o in (in_group["payload"].get("objects") or [])]
        dh.record("F_bake_group_single_frame",
                  single["ok"] and moved(still_mid, cached["Block"]) is not None
                  and moved(still_mid, cached["Block"]) < 1e-4 and "Block" not in names,
                  {"single": single["text"][:200], "drift": moved(still_mid, cached["Block"]),
                   "group_objects": names})

        # ---- G ---------------------------------------------------------
        mark("G: bake then reload")
        bpy.context.scene.frame_set(MID)
        sheet_mid = positions(ob("Sheet"))
        bake = yield from call("bake_group_animation",
                               {"group_uuid": sheet_g, "object_name": "Sheet"})
        outcome_g = yield from reload_addon()
        mark("G: reloaded %r" % (outcome_g,))
        job = yield from wait_jobs(30.0)
        cut = (job.get("last_outcomes") or {}).get("bake") or {}
        rejoin = yield from call("connect")
        yield from wait_remote(lambda s: s["status"] in ("Ready to Run", "Resumable"), 60.0)
        listed = yield from call("get_group_objects", {"group_uuid": sheet_g})
        still_listed = "Sheet" in [o.get("name") for o in (listed["payload"].get("objects") or [])]
        second = None
        if still_listed:
            second = yield from call("bake_group_animation",
                                     {"group_uuid": sheet_g, "object_name": "Sheet"})
            job2 = yield from wait_jobs(120.0)
        else:
            job2 = job
        done = (job2.get("last_outcomes") or {}).get("bake") or {}
        bpy.context.scene.frame_set(MID)
        baked_mid = positions(ob("Sheet"))
        anim = ob("Sheet").data.shape_keys
        dh.record("G_reload_during_bake",
                  bake["ok"] and outcome_g.get("done")
                  and not job.get("running_jobs")
                  and cut.get("level") in ("INFO", "ERROR")
                  and done.get("level") == "INFO"
                  and moved(baked_mid, sheet_mid) is not None
                  and moved(baked_mid, sheet_mid) < 1e-4,
                  {"bake": bake["text"][:200], "outcome": outcome_g,
                   "cut": cut, "still_listed": still_listed,
                   "second": second and second["text"][:200], "done": done,
                   "drift": moved(baked_mid, sheet_mid),
                   "shape_keys": anim is not None})

        # ---- H ---------------------------------------------------------
        mark("H: bake all single frame")
        bpy.context.scene.frame_set(MID)
        cached = {n: positions(ob(n)) for n in ("Body", "Rod")}
        all_single = yield from call("bake_all_single_frame")
        bpy.context.scene.frame_set(START)
        now = {n: positions(ob(n)) for n in ("Body", "Rod")}
        left = {}
        for g, n in ((body_g, "Body"), (rod_g, "Rod")):
            listed = yield from call("get_group_objects", {"group_uuid": g})
            left[n] = [o.get("name") for o in (listed["payload"].get("objects") or [])]
        drift_h = {n: moved(now[n], cached[n]) for n in now}
        dh.record("H_bake_all_single_frame",
                  all_single["ok"]
                  and all(v is not None and v < 1e-4 for v in drift_h.values())
                  and not any(n in left[n] for n in left),
                  {"reply": all_single["text"][:300], "drift": drift_h, "left": left})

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


def _body(sections: tuple) -> str:
    """The driver body with only the sections in *sections*: each section runs
    from its ``# ---- X ----`` line to the next such line (or the end of the
    session), and the rest of the body is the same."""
    import re
    marks = list(re.finditer(r"^        # ---- ([A-H]) -+\n", _DRIVER_BODY, re.MULTILINE))
    end = _DRIVER_BODY.index("\n    steps = session()")
    out = _DRIVER_BODY[:marks[0].start()]
    for k, m in enumerate(marks):
        stop = marks[k + 1].start() if k + 1 < len(marks) else end
        if m.group(1) in sections:
            out += _DRIVER_BODY[m.start():stop]
    return out + _DRIVER_BODY[end:]


def build_driver(ctx: r.ScenarioContext, shard: int = 0) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + (
        _body(SECTIONS[shard])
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
