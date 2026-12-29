# File: scenarios/bl_mcp_bake_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# AN UNDO AFTER A ROD'S CACHE IS GONE SHOWS THE ROD'S REST POSE.
#
# A rod plays its solve by writing its own points, so an undo step pushed
# during playback holds a solved frame. Undoing a bake, or a removal from the
# group, brought that step back after the cache was deleted: the rod stayed in
# the solved pose with nothing left to restore its shape from.
#
#   A. undo_of_a_rod_bake_shows_the_rest_pose.
#   B. redo_of_a_rod_bake_plays_its_keys.
#   C. undo_of_a_removal_shows_the_rest_pose: with its handle types.
#   D. a_later_undo_keeps_a_baked_pose: a rod shaped by Bake Single Frame.
#   E. a_keyed_point_keeps_its_animation.
#   F. removal_with_an_unread_cache_shows_the_rest_pose.
#   G. undo_and_redo_of_a_cloth_bake.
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
    "A_undo_of_a_rod_bake_shows_the_rest_pose",
    "B_redo_of_a_rod_bake_plays_its_keys",
    "C_undo_of_a_removal_shows_the_rest_pose",
    "D_a_later_undo_keeps_a_baked_pose",
    "E_a_keyed_point_keeps_its_animation",
    "F_removal_with_an_unread_cache_shows_the_rest_pose",
    "G_undo_and_redo_of_a_cloth_bake",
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

    def push(msg):
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            bpy.ops.ed.undo_push(message=msg)

    def step(redo=False):
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            (bpy.ops.ed.redo if redo else bpy.ops.ed.undo)()

    def listed(name):
        data = groups_mod.get_addon_data(bpy.context.scene)
        return any(a.name == name for k in range(32)
                   for a in getattr(data, "object_group_%d" % k).assigned_objects)

    def heights(name):
        obj = bpy.data.objects[name]
        out = []
        for s in obj.data.splines:
            if s.type == "BEZIER":
                out += [round(p.co[2], 3) for p in s.bezier_points]
            else:
                out += [round(p.co[2], 3) for p in s.points]
        return out

    def bezier_rod(name):
        data = bpy.data.curves.new(name + "Data", type="CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("BEZIER")
        spline.bezier_points.add(2)
        for i, p in enumerate(spline.bezier_points):
            p.co = (0.2 * i, 0.0, 0.0)
            p.handle_left_type = p.handle_right_type = "AUTO"
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def handle_types(name):
        return sorted({t for p in bpy.data.objects[name].data.splines[0].bezier_points
                       for t in (p.handle_left_type, p.handle_right_type)})

    def fetched(name, make=poly_curve, kind="ROD"):
        # A rod with a solve on it, shown at frame 6 of it, and an edit made
        # then: the undo step holds the points the solve put there.
        obj = make(name)
        uuid = group(kind, name)
        if kind == "ROD" and obj.data.splines[0].type == "BEZIER":
            rest = np.array([tuple(v) for p in obj.data.splines[0].bezier_points
                             for v in (p.handle_left, p.co, p.handle_right)],
                            dtype=np.float32)
            path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            up = np.array([0, 0, 0.01], dtype=np.float32)
            pc2.write_pc2(path, [rest + k * up for k in range(10)])
        else:
            write_cache(obj, 10)
        if kind == "ROD":
            pc2.load_curve_cache(pc2.object_pc2_key(obj))
        bpy.context.scene.frame_set(START + 5)
        pc2.refresh_curves_at_current_frame()
        bpy.context.view_layer.update()
        push("edit after fetch")
        return obj, uuid

    def session():
        _rod, uuid = fetched("Rod")
        shown = heights("Rod")
        started, _stop, outcome = yield from bake(uuid, "Rod", abort=False)
        yield 0.3
        step()
        yield 0.3
        undone = heights("Rod")
        bpy.context.scene.frame_set(START + 2)
        yield 0.2
        mcp_check(result, "A_undo_of_a_rod_bake_shows_the_rest_pose",
                  started["ok"] and shown == [0.05] * 3 and listed("Rod")
                  and undone == [0.0] * 3 and heights("Rod") == [0.0] * 3,
                  {"outcome": outcome, "shown": shown, "undone": undone,
                   "scrubbed": heights("Rod")})
        step(redo=True)
        yield 0.3
        redone = heights("Rod")
        bpy.context.scene.frame_set(START + 8)
        yield 0.2
        mcp_check(result, "B_redo_of_a_rod_bake_plays_its_keys",
                  not listed("Rod") and redone == [0.05] * 3
                  and heights("Rod") == [0.08] * 3,
                  {"redone": redone, "scrubbed": heights("Rod")})

        _rod, uuid = fetched("Removed", bezier_rod)
        types_shown = handle_types("Removed")
        reply = sync("remove_object_from_group",
                     {"group_uuid": uuid, "object_name": "Removed"})
        step()
        yield 0.3
        mcp_check(result, "C_undo_of_a_removal_shows_the_rest_pose",
                  types_shown == ["FREE"] and listed("Removed")
                  and heights("Removed") == [0.0] * 3
                  and handle_types("Removed") == ["AUTO"],
                  {"reply": reply, "types_shown": types_shown,
                   "heights": heights("Removed"),
                   "types": handle_types("Removed")})

        _rod, uuid = fetched("Single")
        sync("bake_group_single_frame",
             {"group_uuid": uuid, "object_name": "Single"})
        baked = heights("Single")
        other = poly_curve("Other")
        push("a later edit")
        other.location.x = 1.0
        push("moved another object")
        step()
        yield 0.3
        mcp_check(result, "D_a_later_undo_keeps_a_baked_pose",
                  baked == [0.05] * 3 and heights("Single") == [0.05] * 3,
                  {"baked": baked, "after_undo": heights("Single")})

        def keyed(name):
            obj = poly_curve(name)
            point = obj.data.splines[0].points[0]
            point.co = (0.0, 0.0, 0.7, 1.0)
            point.keyframe_insert("co", frame=1)
            return obj

        _rod, uuid = fetched("Keyed", keyed)
        sync("remove_object_from_group",
             {"group_uuid": uuid, "object_name": "Keyed"})
        step()
        yield 0.3
        bpy.context.scene.frame_set(START + 2)
        yield 0.2
        mcp_check(result, "E_a_keyed_point_keeps_its_animation",
                  heights("Keyed") == [0.7, 0.0, 0.0],
                  {"heights": heights("Keyed")})

        rod, uuid = fetched("Unread")
        # As a file just opened: playback has read no cache yet.
        pc2.unload_curve_cache()
        sync("remove_object_from_group",
             {"group_uuid": uuid, "object_name": "Unread"})
        mcp_check(result, "F_removal_with_an_unread_cache_shows_the_rest_pose",
                  heights("Unread") == [0.0] * 3, {"heights": heights("Unread")})

        def cloth_quad(name):
            return quad(name, 3.0)

        cloth, uuid = fetched("Cloth", cloth_quad, "SHELL")
        def sk():
            keys = bpy.data.objects["Cloth"].data.shape_keys
            return 0 if keys is None else len(keys.key_blocks)
        rest = [tuple(v.co) for v in cloth.data.vertices]
        started, _stop, outcome = yield from bake(uuid, "Cloth", abort=False)
        yield 0.3
        baked_keys = sk()
        step()
        yield 0.3
        cloth = bpy.data.objects["Cloth"]
        undone = (sk(), listed("Cloth"), [m.name for m in cloth.modifiers],
                  [tuple(v.co) for v in cloth.data.vertices] == rest)
        step(redo=True)
        yield 0.3
        mcp_check(result, "G_undo_and_redo_of_a_cloth_bake",
                  started["ok"] and baked_keys == 10
                  and undone == (0, True, [], True)
                  and (sk(), listed("Cloth")) == (10, False),
                  {"outcome": outcome, "baked": baked_keys, "undone": undone,
                   "redone": (sk(), listed("Cloth"))})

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
