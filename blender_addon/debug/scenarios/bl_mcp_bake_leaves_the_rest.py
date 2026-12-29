# File: scenarios/bl_mcp_bake_leaves_the_rest.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A BAKE CHANGES ONLY WHAT IT KEYS.
#
#   A. abort_keeps_keys_given_to_a_rod_it_had_not_reached: an aborted Bake All
#      removed every curve a queued rod had gained since it was queued, the
#      user's own keys on a rod it never keyed among them.
#   B. abort_keeps_shape_keys_given_to_a_mesh_it_had_not_reached: and every
#      shape key of such a mesh.
#   C. bake_all_leaves_the_handles_of_a_rod_with_no_solve: its Bezier handle
#      types were set to Free.
#   D. abort_leaves_an_action_with_no_slot_as_it_was: the abort left the slot
#      the bake made in the action, assigned.
#   E. bake_refuses_a_rod_keyed_by_a_linked_action: the keys went into the
#      linked action, dropped at save, with the solve cache deleted.
#   F. bake_refuses_shape_keys_under_a_linked_action: Blender skipped the keys.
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
    "A_abort_keeps_keys_given_to_a_rod_it_had_not_reached",
    "B_abort_keeps_shape_keys_given_to_a_mesh_it_had_not_reached",
    "C_bake_all_leaves_the_handles_of_a_rod_with_no_solve",
    "D_abort_leaves_an_action_with_no_slot_as_it_was",
    "E_bake_refuses_a_rod_keyed_by_a_linked_action",
    "F_bake_refuses_shape_keys_under_a_linked_action",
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

    def bez_rod(name, y):
        data = bpy.data.curves.new(name + "Data", type="CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("BEZIER")
        spline.bezier_points.add(2)
        for i, p in enumerate(spline.bezier_points):
            p.co = (0.2 * i, y, 0.0)
            p.handle_left_type = p.handle_right_type = "AUTO"
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    def handle_types(name):
        return sorted({t for p in bpy.data.objects[name].data.splines[0].bezier_points
                       for t in (p.handle_left_type, p.handle_right_type)})

    def shape_keys(name):
        keys = bpy.data.objects[name].data.shape_keys
        return [] if keys is None else [k.name for k in keys.key_blocks]

    def prepare(obj, kind):
        uuid = group(kind, obj.name)
        write_cache(obj, LONG)
        if kind == "ROD":
            pc2.load_curve_cache(pc2.object_pc2_key(obj))
        bpy.context.scene.frame_set(START + 1)
        pc2.refresh_curves_at_current_frame()
        return uuid

    def session():
        # Bake All over a long rod first, then a rod and a mesh with no solve,
        # which the bake only takes out of their groups.
        big = poly_curve("Big", n=600)
        prepare(big, "ROD")
        bez_rod("Still", 1.0)
        group("ROD", "Still")
        quad("Wall", 6.0)
        group("STATIC", "Wall")

        started = held("bake_all_animation")
        waited = 0.0
        while bake_ops._bake_job["total_frames_processed"] < 3 and waited < 20.0:
            waited += 0.01
            yield 0.01
        # The user's own edits while the bake runs, on what it has not keyed.
        still = bpy.data.objects["Still"]
        still.data.splines[0].bezier_points[0].keyframe_insert("co", frame=5)
        keyed = sorted(curves_of(still))
        wall = bpy.data.objects["Wall"]
        wall.shape_key_add(name="Basis")
        wall.shape_key_add(name="Mine")
        stop = held("abort_bake")
        job = yield from wait_jobs()
        outcome = (job.get("last_outcomes") or {}).get("bake") or {}
        aborted = started["ok"] and stop["ok"] and "abort" in str(outcome).lower()
        mcp_check(result, "A_abort_keeps_keys_given_to_a_rod_it_had_not_reached",
                  aborted and len(keyed) == 3
                  and sorted(curves_of(bpy.data.objects["Still"])) == keyed,
                  {"started": started, "stop": stop, "outcome": outcome,
                   "keyed": keyed,
                   "after": sorted(curves_of(bpy.data.objects["Still"]))})
        mcp_check(result, "B_abort_keeps_shape_keys_given_to_a_mesh_it_had_not_reached",
                  aborted and shape_keys("Wall") == ["Basis", "Mine"],
                  {"after": shape_keys("Wall")})

        still = bpy.data.objects["Still"]
        still.data.animation_data_clear()
        for p in still.data.splines[0].bezier_points:
            p.handle_left_type = p.handle_right_type = "AUTO"
        bpy.data.objects["Wall"].shape_key_clear()
        started = held("bake_all_animation")
        yield from wait_jobs()
        mcp_check(result, "C_bake_all_leaves_the_handles_of_a_rod_with_no_solve",
                  started["ok"] and handle_types("Still") == ["AUTO"]
                  and bool(curves_of(bpy.data.objects["Big"])),
                  {"started": started, "types": handle_types("Still")})

        # An action assigned with no slot.
        other = poly_curve("Other", 3)
        other.data.splines[0].points[0].keyframe_insert("co", frame=3)
        shared = other.data.animation_data.action
        rod = poly_curve("NoSlot", n=600)
        uuid = prepare(rod, "ROD")
        rod.data.animation_data_create().action = shared
        rod.data.animation_data.action_slot = None
        slots = [s.identifier for s in shared.slots]
        started, stop, outcome = yield from bake(uuid, "NoSlot", abort=True)
        rod = bpy.data.objects["NoSlot"]
        ad = rod.data.animation_data
        after = [s.identifier for s in shared.slots]
        mcp_check(result, "D_abort_leaves_an_action_with_no_slot_as_it_was",
                  started["ok"] and stop["ok"] and "abort" in str(outcome).lower()
                  and ad.action == shared and ad.action_slot is None
                  and after == slots,
                  {"outcome": outcome, "slots": slots, "after": after,
                   "slot": None if ad.action_slot is None else ad.action_slot.identifier})

        # Actions linked from another .blend.
        source = poly_curve("Source", n=600)
        source.data.splines[0].points[0].keyframe_insert("co", frame=1)
        holder = quad("SourceMesh", 9.0)
        holder.shape_key_add(name="Basis")
        holder.data.shape_keys.keyframe_insert("eval_time", frame=1)
        curve_action = source.data.animation_data.action
        curve_action.name = "LibCurve"
        key_action = holder.data.shape_keys.animation_data.action
        key_action.name = "LibKeys"
        lib = os.path.join(bpy.app.tempdir, "bake_linked_actions.blend")
        bpy.data.libraries.write(lib, {curve_action, key_action}, fake_user=True)
        bpy.data.objects.remove(source)
        bpy.data.objects.remove(holder)
        for name in ("LibCurve", "LibKeys"):
            bpy.data.actions.remove(bpy.data.actions[name])
        with bpy.data.libraries.load(lib, link=True) as (_src, dst):
            dst.actions = ["LibCurve", "LibKeys"]
        linked_curve, linked_keys = dst.actions

        def refused(name, kind, obj, animation, action):
            uuid = prepare(obj, kind)
            animation.action = action
            animation.action_slot = action.slots[0]
            curves_before = sum(len(bag.fcurves) for layer in action.layers
                                for strip in layer.strips
                                for bag in strip.channelbags)
            reply = held("bake_group_animation",
                         {"group_uuid": uuid, "object_name": obj.name})
            job = yield from wait_jobs()
            curves_after = sum(len(bag.fcurves) for layer in action.layers
                               for strip in layer.strips
                               for bag in strip.channelbags)
            path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
            members = [a.name for k in range(32) for a in getattr(
                groups_mod.get_addon_data(bpy.context.scene),
                "object_group_%d" % k).assigned_objects]
            mcp_check(result, name,
                      not reply["ok"] and "linked from another" in reply["text"]
                      and os.path.exists(path) and obj.name in members
                      and curves_after == curves_before,
                      {"reply": reply, "cache": os.path.exists(path),
                       "curves": [curves_before, curves_after],
                       "outcome": (job.get("last_outcomes") or {}).get("bake")})

        rod = poly_curve("LinkedRod", n=600)
        yield from refused("E_bake_refuses_a_rod_keyed_by_a_linked_action", "ROD",
                           rod, rod.data.animation_data_create(), linked_curve)
        cloth = quad("LinkedCloth", 12.0)
        cloth.shape_key_add(name="Basis")
        yield from refused("F_bake_refuses_shape_keys_under_a_linked_action", "SHELL",
                           cloth, cloth.data.shape_keys.animation_data_create(),
                           linked_keys)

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
