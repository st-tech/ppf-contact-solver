# File: scenarios/bl_mcp_shared_action_slots.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A bake, a capture and the run's anchor check read and write only the curves
# of the ID they work on, when its action is shared with another ID.
#
# A Blender 5 action can hold a slot per ID, each with its own channel bag.
# Several add-on sites took the first non-empty bag, or walked every bag:
# a bake abort over MCP deleted the curves of another curve sharing the
# action, and the shape-key value curves of another mesh of the same names; a
# finished bake set another curve's or mesh's keys LINEAR or CONSTANT and left
# its own keys as Blender inserted them; a deformation capture recorded up to
# another object's last key; the run's frame-one check found another curve's
# frame-one key and skipped preserving this one's shape.
#
#   A. curve_bake_abort_keeps_other_curve: bake_group_animation on a rod
#      whose curve action also animates another curve, then abort_bake: the
#      other curve keeps every curve and key, the rod keeps the curve it had
#      before the bake, and the bake's own curves are gone.
#   B. curve_bake_sets_only_its_own_linear: a finished rod bake leaves its own
#      control-point keys LINEAR and the other curve's keys CONSTANT as they
#      were.
#   C. mesh_bake_abort_keeps_other_value_curves: bake_group_animation on a
#      cloth whose shape-key action also animates another mesh's shape keys
#      of the same names, then abort_bake: the other mesh keeps its value
#      curves, the cloth keeps none of the bake's.
#   D. mesh_bake_sets_only_its_own_constant: a finished cloth bake leaves its
#      own value keys CONSTANT and the other mesh's BEZIER as they were.
#   E. capture_range_follows_own_slot: capture_static_deformation on a STATIC
#      mesh whose shape keys are keyed to frame 10 records 10 frames when the
#      shared action keys another mesh to frame 60.
#   F. frame_one_check_reads_own_slot: a curve with no keys of its own is not
#      taken as anchored by another curve's frame-one key on the shared
#      action; a curve with its own frame-one key is.
#
# Pure UI scenario: no solver; the caches are written here.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The bakes and the capture are modal jobs that advance on Blender's timers,
# which do not tick under --background.
NEEDS_EVENT_LOOP = True
PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_curve_bake_abort_keeps_other_curve",
    "B_curve_bake_sets_only_its_own_linear",
    "C_mesh_bake_abort_keeps_other_value_curves",
    "D_mesh_bake_sets_only_its_own_constant",
    "E_capture_range_follows_own_slot",
    "F_frame_one_check_reads_own_slot",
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


def slot_curves(id_block):
    # {"path[index]": (keys, interpolations)} of the slot that animates
    # id_block, read straight off Blender.
    ad = id_block.animation_data
    out = {}
    if ad is None or ad.action is None or ad.action_slot is None:
        return out
    for layer in ad.action.layers:
        for strip in layer.strips:
            bag = strip.channelbag(ad.action_slot)
            if bag is None:
                continue
            for fc in bag.fcurves:
                out["%s[%d]" % (fc.data_path, fc.array_index)] = (
                    tuple(round(kp.co[0], 3) for kp in fc.keyframe_points),
                    tuple(kp.interpolation for kp in fc.keyframe_points))
    return out


def share(owner, other, id_type):
    # other takes owner's action under a slot of its own.
    action = owner.animation_data.action
    other.animation_data_create()
    other.animation_data.action = action
    slot = action.slots.new(id_type=id_type, name=other.name)
    other.animation_data.action_slot = slot
    return action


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
        # ----- A ---------------------------------------------------------
        # Many points, so the bake takes several slices and is still running when
        # the abort comes: a short rod is keyed in one.
        rod = poly_curve("RodA", n=600)
        rod.data.bevel_depth = 0.01
        rod.data.keyframe_insert("bevel_depth", frame=1)
        rod.data.bevel_depth = 0.02
        rod.data.keyframe_insert("bevel_depth", frame=5)
        other = poly_curve("OtherA")
        share(rod.data, other.data, "CURVE")
        other.data.splines[0].points[0].keyframe_insert("co", frame=1)
        other.data.splines[0].points[0].co = (0.0, 0.0, 1.0, 1.0)
        other.data.splines[0].points[0].keyframe_insert("co", frame=7)
        other.data.keyframe_insert("bevel_depth", frame=3)
        rod_group = group("ROD", "RodA")
        write_cache(rod, LONG)
        other_before = slot_curves(other.data)
        rod_before = slot_curves(rod.data)
        started, stop, outcome = yield from bake(rod_group, "RodA", abort=True)
        rod_after = slot_curves(bpy.data.objects["RodA"].data)
        other_after = slot_curves(bpy.data.objects["OtherA"].data)
        mcp_check(result, "A_curve_bake_abort_keeps_other_curve",
                  started["ok"] and stop["ok"] and "abort" in str(outcome).lower()
                  and other_after == other_before and len(other_before) == 5
                  and rod_after == rod_before,
                  {"started": started["text"], "stop": stop["text"],
                   "outcome": outcome, "other_before": sorted(other_before),
                   "other_after": sorted(other_after),
                   "rod_before": sorted(rod_before), "rod_after": sorted(rod_after)})

        # ----- B ---------------------------------------------------------
        other = poly_curve("OtherB")
        point = other.data.splines[0].points[1]
        point.keyframe_insert("co", frame=1)
        point.co = (0.2, 0.0, 1.0, 1.0)
        point.keyframe_insert("co", frame=9)
        for fc in slot_curves_fc(other.data):
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
        rod = poly_curve("RodB")
        share(other.data, rod.data, "CURVE")
        rod_group = group("ROD", "RodB")
        write_cache(rod, 4)
        other_before = slot_curves(other.data)
        started, _, outcome = yield from bake(rod_group, "RodB", abort=False)
        own = slot_curves(bpy.data.objects["RodB"].data)
        own_interp = {i for _, interps in own.values() for i in interps}
        other_after = slot_curves(bpy.data.objects["OtherB"].data)
        mcp_check(result, "B_curve_bake_sets_only_its_own_linear",
                  started["ok"] and "baked" in str(outcome).lower()
                  and own and own_interp == {"LINEAR"}
                  and other_after == other_before,
                  {"started": started["text"], "outcome": outcome,
                   "own_interpolations": sorted(own_interp),
                   "other_before": other_before, "other_after": other_after})

        # ----- C ---------------------------------------------------------
        names = ["ContactSolverBake_%05d" % (START + k) for k in range(3)]
        baked = quad("BakedC", 3.0)
        baked.shape_key_add(name="Basis", from_mix=False)
        for k, name in enumerate(names):
            kb = baked.shape_key_add(name=name, from_mix=False)
            kb.value = 0.0
            kb.keyframe_insert("value", frame=START + k)
        cloth = quad("ClothC", 0.0)
        cloth.shape_key_add(name="Basis", from_mix=False)
        share(baked.data.shape_keys, cloth.data.shape_keys, "KEY")
        cloth_group = group("SHELL", "ClothC")
        write_cache(cloth, LONG)
        other_before = slot_curves(baked.data.shape_keys)
        started, stop, outcome = yield from bake(cloth_group, "ClothC", abort=True)
        other_after = slot_curves(bpy.data.objects["BakedC"].data.shape_keys)
        cloth_keys = bpy.data.objects["ClothC"].data.shape_keys
        own_after = slot_curves(cloth_keys) if cloth_keys is not None else {}
        mcp_check(result, "C_mesh_bake_abort_keeps_other_value_curves",
                  started["ok"] and stop["ok"] and "abort" in str(outcome).lower()
                  and other_after == other_before and len(other_before) == 3
                  and own_after == {}
                  and [kb.name for kb in cloth_keys.key_blocks] == ["Basis"],
                  {"started": started["text"], "stop": stop["text"],
                   "outcome": outcome, "other_before": sorted(other_before),
                   "other_after": sorted(other_after), "own_after": sorted(own_after)})

        # ----- D ---------------------------------------------------------
        baked = quad("BakedD", 6.0)
        baked.shape_key_add(name="Basis", from_mix=False)
        for k, name in enumerate(names):
            kb = baked.shape_key_add(name=name, from_mix=False)
            kb.value = 0.0
            kb.keyframe_insert("value", frame=START + k)
            kb.value = 1.0
            kb.keyframe_insert("value", frame=START + k + 4)
        cloth = quad("ClothD", 9.0)
        cloth.shape_key_add(name="Basis", from_mix=False)
        share(baked.data.shape_keys, cloth.data.shape_keys, "KEY")
        cloth_group = group("SHELL", "ClothD")
        write_cache(cloth, 3)
        other_before = slot_curves(baked.data.shape_keys)
        started, _, outcome = yield from bake(cloth_group, "ClothD", abort=False)
        other_after = slot_curves(bpy.data.objects["BakedD"].data.shape_keys)
        own = slot_curves(bpy.data.objects["ClothD"].data.shape_keys)
        own_interp = {i for _, interps in own.values() for i in interps}
        mcp_check(result, "D_mesh_bake_sets_only_its_own_constant",
                  started["ok"] and "baked" in str(outcome).lower()
                  and len(own) == 3 and own_interp == {"CONSTANT"}
                  and other_after == other_before,
                  {"started": started["text"], "outcome": outcome,
                   "own_interpolations": sorted(own_interp),
                   "other_before": other_before, "other_after": other_after})

        # ----- E ---------------------------------------------------------
        wall = quad("WallE", 12.0)
        wall.shape_key_add(name="Basis", from_mix=False)
        bend = wall.shape_key_add(name="Bend", from_mix=False)
        bend.data[0].co.z = 0.5
        bend.value = 0.0
        bend.keyframe_insert("value", frame=START)
        bend.value = 1.0
        bend.keyframe_insert("value", frame=START + 9)
        prop = quad("PropE", 15.0)
        prop.shape_key_add(name="Basis", from_mix=False)
        prop_bend = prop.shape_key_add(name="Bend", from_mix=False)
        share(wall.data.shape_keys, prop.data.shape_keys, "KEY")
        prop_bend.keyframe_insert("value", frame=START)
        prop_bend.value = 1.0
        prop_bend.keyframe_insert("value", frame=START + 59)
        wall_group = group("STATIC", "WallE")
        captured = yield from call("capture_static_deformation",
                                   {"group_uuid": wall_group, "object_name": "WallE"})
        yield from wait_jobs()
        status = yield from call("get_static_deformation_status",
                                 {"group_uuid": wall_group, "object_name": "WallE"})
        frames = status["payload"].get("frame_count")
        mcp_check(result, "E_capture_range_follows_own_slot",
                  captured["ok"] and status["ok"] and frames == 10,
                  {"captured": captured["text"], "status": status["payload"],
                   "frames": frames})

        # ----- F ---------------------------------------------------------
        keyed = poly_curve("KeyedF")
        keyed.data.splines[0].points[0].keyframe_insert("co", frame=1)
        bare = poly_curve("BareF")
        share(keyed.data, bare.data, "CURVE")
        own_keyed = poly_curve("OwnF")
        share(keyed.data, own_keyed.data, "CURVE")
        own_keyed.data.splines[0].points[2].keyframe_insert("co", frame=1)
        verdicts = {name: bool(animation._has_frame_one_geometry_keys(
            bpy.data.objects[name])) for name in ("KeyedF", "BareF", "OwnF")}
        mcp_check(result, "F_frame_one_check_reads_own_slot",
                  verdicts == {"KeyedF": True, "BareF": False, "OwnF": True},
                  verdicts)

    def slot_curves_fc(id_block):
        ad = id_block.animation_data
        return [fc for layer in ad.action.layers for strip in layer.strips
                for fc in strip.channelbag(ad.action_slot).fcurves]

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
