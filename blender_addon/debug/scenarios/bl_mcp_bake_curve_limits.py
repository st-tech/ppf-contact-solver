# File: scenarios/bl_mcp_bake_curve_limits.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The rod curve limits of a bake, through real MCP calls: one over either limit
# is refused with the numbers and nothing changed, exactly at it is accepted.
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
    "A_more_animation_curves_than_the_limit_are_refused",
    "B_exactly_the_curve_limit_is_accepted",
    "C_more_keyframes_than_the_limit_are_refused",
    "D_exactly_the_key_limit_is_accepted",
    "E_bake_all_sums_the_rods_against_the_limit",
)

_DRIVER_BODY = r"""
import os
import struct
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

    def big_rod(name, points, frames):
        # A poly rod of *points* control points (four curves each) under a
        # solve of *frames* frames of zeros, written as a sparse file.
        data = bpy.data.curves.new(name + "Data", type="CURVE")
        data.dimensions = "3D"
        data.splines.new("POLY").points.add(points - 1)
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [np.zeros((points, 3), dtype=np.float32)])
        with open(path, "r+b") as f:
            f.seek(pc2.PC2_FRAMECOUNT_OFFSET)
            f.write(struct.pack("<i", frames))
            f.truncate(pc2.PC2_HEADER_SIZE + frames * points * 12)
        return obj

    def members():
        data = groups_mod.get_addon_data(bpy.context.scene)
        return sorted(a.name for k in range(32)
                      for a in getattr(data, "object_group_%d" % k).assigned_objects)

    def untouched(*names):
        out = []
        for name in names:
            obj = bpy.data.objects[name]
            out.append(obj.data.animation_data is None
                       and os.path.exists(pc2.get_pc2_path(pc2.object_pc2_key(obj))))
        return all(out) and set(names) <= set(members()) and not bpy.data.actions

    def refused(reply):
        return (not reply["ok"] and "nothing was changed" in reply["text"]
                and "250,000" in reply["text"] and "50,000,000" in reply["text"])

    def session():
        def fresh():
            held("delete_all_groups")
            for obj in list(bpy.data.objects):
                bpy.data.objects.remove(obj)

        def one(name, points, frames):
            fresh()
            big_rod(name, points, frames)
            uuid = group("ROD", name)
            return held("bake_group_animation",
                        {"group_uuid": uuid, "object_name": name})

        def accepted_then_aborted(check, reply):
            stop = held("abort_bake")
            job = yield from wait_jobs()
            outcome = (job.get("last_outcomes") or {}).get("bake") or {}
            mcp_check(result, check,
                      reply["ok"] and stop["ok"] and "abort" in str(outcome).lower(),
                      {"reply": reply, "stop": stop, "outcome": outcome})

        reply = one("Curves", 62501, 1)
        mcp_check(result, "A_more_animation_curves_than_the_limit_are_refused",
                  refused(reply) and "250,004" in reply["text"] and untouched("Curves"),
                  {"reply": reply})
        reply = one("AtCurves", 62500, 1)
        yield from accepted_then_aborted("B_exactly_the_curve_limit_is_accepted", reply)

        reply = one("Keys", 10000, 1251)
        mcp_check(result, "C_more_keyframes_than_the_limit_are_refused",
                  refused(reply) and "50,040,000" in reply["text"] and untouched("Keys"),
                  {"reply": reply})
        reply = one("AtKeys", 10000, 1250)
        yield from accepted_then_aborted("D_exactly_the_key_limit_is_accepted", reply)

        fresh()
        for name in ("HalfA", "HalfB"):
            rod = big_rod(name, 31251, 1)
            group("ROD", name)
            # Read as a fetch reads it; Bake All is greyed until then.
            pc2.load_curve_cache(pc2.object_pc2_key(rod))
        reply = held("bake_all_animation")
        mcp_check(result, "E_bake_all_sums_the_rods_against_the_limit",
                  refused(reply) and "250,008" in reply["text"]
                  and untouched("HalfA", "HalfB"), {"reply": reply})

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
