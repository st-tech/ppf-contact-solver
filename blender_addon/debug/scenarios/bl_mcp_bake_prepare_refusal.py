# File: scenarios/bl_mcp_bake_prepare_refusal.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A BAKE THE BUTTON STARTED SAYS HOW IT ENDED, FROM ITS FIRST TICK.
#
# The button builds the bake's queue in the job's own ticks, so MCP sees a
# running bake before anything is checked. A bake refused there (a mesh with
# shape keys, the scene removed) vanished from get_modal_job_status with no
# outcome, and last_outcomes still held the previous bake's "Baked N frames"
# while the new one prepared and after it was refused.
#
#   A. abort_while_preparing: abort_bake during the preparation ends the job,
#      writes nothing and is reported.
#   B. prepared_bake_succeeds: the control: a preparation left alone bakes.
#   C. preparing_drops_the_last_outcome: no earlier ending is shown.
#   D. refusal_is_the_outcome: an ERROR naming the shape keys, nothing written.
#   E. removed_scene_is_the_outcome: an ERROR, nothing written.
#
# Pure UI scenario: no solver; the caches are written here.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The bake is a modal job that advances on Blender's timers, which do not tick
# under --background.
NEEDS_EVENT_LOOP = True
PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_abort_while_preparing",
    "B_prepared_bake_succeeds",
    "C_preparing_drops_the_last_outcome",
    "D_refusal_is_the_outcome",
    "E_removed_scene_is_the_outcome",
)

_DRIVER_BODY = r"""
import os
import threading
import traceback

import time

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    bake_ops = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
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
                "payload": mcp_tool_payload(envelope) if "result" in envelope else {},
                "text": ((res.get("content") or [{}])[0].get("text", "")
                         if res else str(envelope.get("error")))[:400]}
    call.n = 3100

    def sync(name, arguments=None):
        payload, raw = mcp_tool(pkg, url, name, arguments or {}, request_id=call.n)
        call.n += 1
        if raw.get("isError"):
            raise RuntimeError("setup %s refused: %r" % (name, payload or raw))
        return payload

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

    real_entry = bake_ops._make_entry
    built = []

    def slow_entry(*args, **kwargs):
        # Each step of the preparation outlasts a tick, so MCP is served in it.
        time.sleep(0.6)
        built.append(1)
        return real_entry(*args, **kwargs)

    def scene_of_three():
        bpy.ops.wm.read_homefile(use_factory_startup=True)
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj, do_unlink=True)
        directory = os.path.dirname(PROBE_DIR)
        bpy.ops.wm.save_as_mainfile(
            filepath=os.path.join(directory, "bake_prepare.blend"))
        uuid = sync("create_group", {"type": "SHELL"})["group_uuid"]
        names = []
        for i in range(3):
            mesh = bpy.data.meshes.new("M%d" % i)
            mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                             [(0, 1, 2, 3)])
            obj = bpy.data.objects.new("M%d" % i, mesh)
            bpy.context.scene.collection.objects.link(obj)
            names.append(obj.name)
        sync("add_objects_to_group",
             {"group_uuid": uuid, "object_names": names})
        for name in names:
            obj = bpy.data.objects[name]
            path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            rest = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
            pc2.write_pc2(path, [rest + np.float32(0.01 * k) for k in range(3)])
            pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
        bpy.context.scene.frame_end = 3
        bpy.context.scene.frame_set(2)

    def press_bake_all():
        # What the dialog's OK does: the operator, run as a button.
        window = bpy.context.window_manager.windows[0]
        area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
        region = next(g for g in area.regions if g.type == "WINDOW")
        with bpy.context.temp_override(window=window, area=area, region=region):
            return set(bpy.ops.solver.bake_all_animation("EXEC_DEFAULT"))

    def untouched():
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        return len(meshes) == 3 and all(
            o.data.shape_keys is None and len(o.modifiers) == 1 for o in meshes)

    def status():
        job = (yield from call("get_modal_job_status"))["payload"]
        return job, (job.get("last_outcomes") or {}).get("bake")

    def session():
        bake_ops._make_entry = slow_entry
        bake_ops.SOLVER_OT_BakeAllAnimation._from_ui = True
        try:
            yield from cases()
        finally:
            bake_ops._make_entry = real_entry
            bake_ops.SOLVER_OT_BakeAllAnimation._from_ui = False

    def cases():
        scene_of_three()
        pressed = press_bake_all()
        job, _ = yield from status()
        preparing = bake_ops._bake_job["prepare"] is not None
        stop = yield from call("abort_bake")
        job = yield from wait_jobs()
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        mcp_check(result, "A_abort_while_preparing",
                  pressed == {"RUNNING_MODAL"} and preparing and stop["ok"]
                  and outcome.get("level") == "INFO"
                  and "abort" in outcome.get("message", "").lower()
                  and untouched(),
                  {"pressed": list(pressed), "preparing": preparing,
                   "stop": stop["text"], "outcome": outcome})

        scene_of_three()
        press_bake_all()
        job = yield from wait_jobs()
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        mcp_check(result, "B_prepared_bake_succeeds",
                  outcome.get("level") == "INFO" and not untouched()
                  and all(o.data.shape_keys is not None
                          for o in bpy.data.objects if o.type == "MESH"),
                  {"outcome": outcome})
        earlier = outcome

        # The last bake's ending is still there when the next one starts.
        bake_ops.last_outcomes["bake"] = dict(earlier)
        bpy.ops.wm.read_homefile(use_factory_startup=True)
        scene_of_three()
        bake_ops.last_outcomes["bake"] = dict(earlier)
        obj = bpy.data.objects["M1"]
        obj.shape_key_add(name="Basis")
        obj.shape_key_add(name="Extra")
        press_bake_all()
        job, during = yield from status()
        preparing = bake_ops._bake_job["prepare"] is not None
        mcp_check(result, "C_preparing_drops_the_last_outcome",
                  preparing and "bake" in job.get("running_jobs", [])
                  and during is None and bool(earlier),
                  {"preparing": preparing, "running": job.get("running_jobs"),
                   "during": during})
        job = yield from wait_jobs()
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        meshes = [o for o in bpy.data.objects if o.type == "MESH"]
        mcp_check(result, "D_refusal_is_the_outcome",
                  outcome.get("level") == "ERROR"
                  and "shape key" in outcome.get("message", "").lower()
                  and all(len(o.modifiers) == 1 for o in meshes),
                  {"outcome": outcome})

        scene_of_three()
        first = bpy.context.scene
        other = bpy.data.scenes.new("Other")
        del built[:]
        press_bake_all()
        # Gone once the queue is being built: nothing after reads the scene.
        while not built:
            yield 0.05
        preparing = bake_ops._bake_job["prepare"] is not None
        bpy.context.window_manager.windows[0].scene = other
        bpy.data.scenes.remove(first)
        job = yield from wait_jobs()
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        mcp_check(result, "E_removed_scene_is_the_outcome",
                  preparing and outcome.get("level") == "ERROR"
                  and "scene the bake started on was removed" in outcome.get("message", "")
                  and untouched(),
                  {"preparing": preparing, "outcome": outcome})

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
        except Exception as exc:
            result["errors"].append("stop: %s" % exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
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
