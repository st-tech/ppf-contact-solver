# File: scenarios/bl_mcp_bake_abort_restores.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# AN ABORTED BAKE LEAVES THE OBJECT AS IT WAS.
#
# abort_bake and the panel's Abort removed the curves a bake had added, and
# nothing else: keys it had written over curves the object already had stayed
# (a keyed control point lost its animation to the solve, with no undo step),
# and an object with no animation kept an empty action.
#
#   A. abort_puts_keys_back: a rod with a keyed control point, aborted over
#      abort_bake, has the same curves with the same keys, interpolations and
#      handles as before.
#   B. abort_shows_the_current_frame: its points are where they were: the keys
#      put back do not take the keyed point off the solve's frame it showed.
#   C. abort_leaves_no_action_on_a_rod: a rod with no animation has none, and
#      the file has no action the bake made.
#   D. abort_leaves_no_action_on_a_mesh: the same for a cloth's shape keys.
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
    "A_abort_puts_keys_back",
    "B_abort_shows_the_current_frame",
    "C_abort_leaves_no_action_on_a_rod",
    "D_abort_leaves_no_action_on_a_mesh",
)

_DRIVER_BODY = r"""
import os
import threading
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

LONG = 600


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


def curves_of(obj):
    # Every key of every curve animating the data, read straight off Blender.
    ad = obj.data.animation_data
    out = {}
    if ad is None or ad.action is None or ad.action_slot is None:
        return out
    for layer in ad.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            for fc in (bag.fcurves if bag else ()):
                out["%s[%d]" % (fc.data_path, fc.array_index)] = [
                    (tuple(round(v, 4) for v in (*kp.co, *kp.handle_left,
                                                 *kp.handle_right)),
                     kp.interpolation, kp.handle_left_type,
                     kp.handle_right_type) for kp in fc.keyframe_points]
    return out


def pose_of(obj):
    return [tuple(round(v, 4) for v in p.co)
            for s in obj.data.splines for p in s.points]


def poly_curve(name, n=3):
    data = bpy.data.curves.new(name + "Data", type="CURVE")
    data.dimensions = "3D"
    spline = data.splines.new("POLY")
    spline.points.add(n - 1)
    for i, p in enumerate(spline.points):
        p.co = (0.2 * i, 0.0, 0.0, 1.0)
    obj = bpy.data.objects.new(name, data)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def quad(name, x):
    mesh = bpy.data.meshes.new(name + "Data")
    mesh.from_pydata([(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)], [],
                     [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    animation = __import__(pkg + ".core.animation", fromlist=["x"])
    encoder = __import__(pkg + ".core.encoder", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    curve_rod = __import__(pkg + ".core.curve_rod", fromlist=["x"])
    bake_ops = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    START = encoder.resolve_start_frame(
        groups_mod.get_addon_data(bpy.context.scene).state)

    def write_cache(obj, frames):
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        if obj.type == "CURVE":
            rest = np.array([tuple(p.co)[:3] for s in obj.data.splines
                             for p in s.points], dtype=np.float32)
            assert len(rest) == curve_rod.get_curve_cv_count(obj)
        else:
            rest = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
        up = np.array([0, 0, 0.01], dtype=np.float32)
        pc2.write_pc2(path, [rest + k * up for k in range(frames)])
        if obj.type == "MESH":
            pc2.setup_mesh_cache_modifier(obj, path, frame_start=float(START))
        return path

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

    def group(kind, name):
        uuid = sync("create_group", {"type": kind})["group_uuid"]
        sync("add_objects_to_group", {"group_uuid": uuid, "object_names": [name]})
        return uuid

    def held(name, arguments=None):
        # A tool call that holds the main thread until it is answered, so no
        # modal job ticks while it is in flight.
        payload, raw = mcp_tool(pkg, url, name, arguments or {}, request_id=call.n)
        call.n += 1
        return {"ok": not raw.get("isError"), "text": str(payload)[:400]}

    def bake(group_uuid, name, abort):
        started = held("bake_group_animation",
                       {"group_uuid": group_uuid, "object_name": name})
        stop = None
        if abort:
            # Let the bake write a few frames (its own progress counter only
            # paces this; every verdict is read off Blender), then abort with
            # the main thread held so it cannot finish meanwhile.
            waited = 0.0
            while (bake_ops._bake_job["total_frames_processed"] < 3
                   and waited < 20.0):
                waited += 0.01
                yield 0.01
            stop = held("abort_bake")
        job = yield from wait_jobs()
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        return started, stop, outcome

    def session():
        def rod_case(name, keyed):
            rod = poly_curve(name, n=600)
            if keyed:
                point = rod.data.splines[0].points[0]
                point.keyframe_insert("co", frame=1)
                point.co = (0.0, 0.0, 0.5, 1.0)
                point.keyframe_insert("co", frame=START + 2)
            uuid = group("ROD", name)
            write_cache(rod, LONG)
            pc2.load_curve_cache(pc2.object_pc2_key(rod))
            bpy.context.scene.frame_set(START + 1)
            pc2.refresh_curves_at_current_frame()
            return rod, uuid

        rod, uuid = rod_case("Keyed", True)
        before, pose = curves_of(rod), pose_of(rod)
        started, stop, outcome = yield from bake(uuid, "Keyed", abort=True)
        rod = bpy.data.objects["Keyed"]
        after = curves_of(rod)
        aborted = (started["ok"] and stop is not None and stop["ok"]
                   and "abort" in str(outcome).lower())
        mcp_check(result, "A_abort_puts_keys_back",
                  aborted and len(before) == 4 and after == before,
                  {"started": started["text"], "stop": stop, "outcome": outcome,
                   "curves_before": len(before), "curves_after": len(after),
                   "differ": [k for k in before if after.get(k) != before[k]]})
        moved = [i for i, (a, b) in enumerate(zip(pose, pose_of(rod))) if a != b]
        mcp_check(result, "B_abort_shows_the_current_frame",
                  aborted and not moved,
                  {"moved_points": len(moved), "first": moved[:3],
                   "was": [pose[i] for i in moved[:3]],
                   "now": [pose_of(rod)[i] for i in moved[:3]],
                   "frame": bpy.context.scene.frame_current})

        rod, uuid = rod_case("Plain", False)
        actions = set(bpy.data.actions.keys())
        started, stop, outcome = yield from bake(uuid, "Plain", abort=True)
        rod = bpy.data.objects["Plain"]
        made = sorted(set(bpy.data.actions.keys()) - actions)
        mcp_check(result, "C_abort_leaves_no_action_on_a_rod",
                  started["ok"] and stop["ok"] and "abort" in str(outcome).lower()
                  and rod.data.animation_data is None and not made,
                  {"outcome": outcome, "actions_made": made,
                   "animation_data": rod.data.animation_data is not None})

        cloth = quad("Cloth", 0.0)
        uuid = group("SHELL", "Cloth")
        write_cache(cloth, LONG)
        actions = set(bpy.data.actions.keys())
        started, stop, outcome = yield from bake(uuid, "Cloth", abort=True)
        cloth = bpy.data.objects["Cloth"]
        made = sorted(set(bpy.data.actions.keys()) - actions)
        mcp_check(result, "D_abort_leaves_no_action_on_a_mesh",
                  started["ok"] and stop["ok"] and "abort" in str(outcome).lower()
                  and cloth.data.shape_keys is None and not made,
                  {"outcome": outcome, "actions_made": made})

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
