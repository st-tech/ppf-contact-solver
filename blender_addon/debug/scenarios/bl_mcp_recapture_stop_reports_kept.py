# File: scenarios/bl_mcp_recapture_stop_reports_kept.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A RE-CAPTURE ALL STOPPED DURING ITS PIN CAPTURES SAYS THE STATIC CAPTURES
# WERE KEPT.
#
# Re-capture All writes the STATIC colliders' captures when their phase ends,
# then captures the pins. An undo or a removed pin during the pin phase ended
# it with "nothing was written", and an abort with "Re-capture aborted", while
# the static captures had been replaced.
#
#   A. pin_reorder_during_recapture_keeps_each_pin_its_vertices.
#   B. abort_in_the_pin_phase_says_statics_were_kept.
#   C. pin_removed_in_the_pin_phase_says_statics_were_kept.
#   D. undo_in_the_pin_phase_says_statics_were_kept.
#   E. undo_in_the_static_phase_says_nothing_was_written.
#   F. undo_of_a_pin_capture_writes_nothing.
#
# Pure UI scenario: no solver.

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
    "A_pin_reorder_during_recapture_keeps_each_pin_its_vertices",
    "B_abort_in_the_pin_phase_says_statics_were_kept",
    "C_pin_removed_in_the_pin_phase_says_statics_were_kept",
    "D_undo_in_the_pin_phase_says_statics_were_kept",
    "E_undo_in_the_static_phase_says_nothing_was_written",
    "F_undo_of_a_pin_capture_writes_nothing",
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
    sd = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    pc = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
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

    def ng(name, offset):
        tree = bpy.data.node_groups.new(name, "GeometryNodeTree")
        tree.interface.new_socket("Geometry", in_out="INPUT", socket_type="NodeSocketGeometry")
        tree.interface.new_socket("Geometry", in_out="OUTPUT", socket_type="NodeSocketGeometry")
        gin = tree.nodes.new("NodeGroupInput")
        gout = tree.nodes.new("NodeGroupOutput")
        sp = tree.nodes.new("GeometryNodeSetPosition")
        sp.inputs["Offset"].default_value = offset
        tree.links.new(gin.outputs[0], sp.inputs["Geometry"])
        tree.links.new(sp.outputs["Geometry"], gout.inputs[0])
        return tree

    def step(redo=False):
        with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
            (bpy.ops.ed.redo if redo else bpy.ops.ed.undo)()

    def info():
        d = {"frame": bpy.context.scene.frame_current,
             "static_cache": pc2.has_static_deform_animation(bpy.data.objects["Stat"]),
             "a": pc2.has_pin_anim_pc2(bpy.data.objects["ClothA"], "PinA"),
             "b": pc2.has_pin_anim_pc2(bpy.data.objects["ClothA"], "PinB")}
        data = groups_mod.get_addon_data(bpy.context.scene)
        d["pins"] = [(p.name.split("]")[-2] if "]" in p.name else p.name, p.has_captured_anim)
                     for k in range(32) for p in getattr(data, "object_group_%d" % k).pin_vertex_groups]
        return d

    def until(job, n=3):
        waited = 0.0
        while not (job["active"] and job["total_frames_processed"] >= n) and waited < 30:
            waited += 0.01
            yield 0.01

    def session():
        groups_mod.get_addon_data(bpy.context.scene).state.frame_count = 3000
        stat = quad("Stat", 0.0)
        stat.modifiers.new("Deform", "NODES").node_group = ng("s", (0, 0, 0.3))
        cloth = quad("ClothA", 3.0)
        cloth.modifiers.new("Deform", "NODES").node_group = ng("c", (0, 0, 0.5))
        cloth.vertex_groups.new(name="PinA").add([0, 1], 1.0, "REPLACE")
        cloth.vertex_groups.new(name="PinB").add([2, 3], 1.0, "REPLACE")
        sg = group("STATIC", "Stat")
        cg = group("SHELL", "ClothA")
        for pin in ("PinA", "PinB"):
            sync("add_pin_vertex_group",
                 {"group_uuid": cg, "vertex_group_identifier": "ClothA::" + pin})

        def recapture_to_pins():
            held("clear_all_deformations")
            started = held("recapture_all_deformations")
            yield from until(pc._capture_job, 3)
            return started["ok"] and pc._capture_job["active"]

        def ended():
            done = yield from wait_jobs()
            return (done.get("last_outcomes") or {}).get(
                "recapture_all_deformations") or {}

        def held_row(pin):
            # The pinned vertices' Blender Y in the pin's own capture (solver
            # Z = -Y), which tells which pin's vertices it recorded.
            cache = pc2.get_pin_anim_cache(bpy.data.objects["ClothA"], pin)
            return None if cache is None else sorted(
                round(float(v), 3) for v in cache[0][:, 2])

        mid = yield from recapture_to_pins()
        moved = held("move_pin_vertex_group",
                     {"group_uuid": cg, "vertex_group_identifier": "ClothA::PinB",
                      "direction": "UP"})
        outcome = yield from ended()
        mcp_check(result, "A_pin_reorder_during_recapture_keeps_each_pin_its_vertices",
                  mid and moved["ok"] and outcome.get("level") == "INFO"
                  and held_row("PinA") == [0.0, 0.0] and held_row("PinB") == [-1.0, -1.0],
                  {"moved": moved, "outcome": outcome,
                   "a": held_row("PinA"), "b": held_row("PinB")})

        KEPT = "The 1 STATIC collider(s) captured before this"

        def stopped(name, stop, level, words):
            mid = yield from recapture_to_pins()
            reply = stop()
            outcome = yield from ended()
            message = outcome.get("message", "")
            state = info()
            mcp_check(result, name,
                      mid and outcome.get("level") == level
                      and all(w in message for w in words)
                      and "nothing was written" not in message
                      and state["static_cache"] and not state["a"]
                      and not any(flag for _n, flag in state["pins"]),
                      {"reply": str(reply), "outcome": outcome, "state": state})

        yield from stopped(
            "B_abort_in_the_pin_phase_says_statics_were_kept",
            lambda: held("abort_pin_deformation_capture"), "INFO",
            ("Re-capture aborted", KEPT))
        yield from stopped(
            "C_pin_removed_in_the_pin_phase_says_statics_were_kept",
            lambda: held("remove_pin_vertex_group",
                         {"group_uuid": cg,
                          "vertex_group_identifier": "ClothA::PinB"}),
            "ERROR", ("no pin was captured", KEPT))
        sync("add_pin_vertex_group",
             {"group_uuid": cg, "vertex_group_identifier": "ClothA::PinB"})

        # The undo cases come last: an undo takes back the steps before it.
        yield from stopped(
            "D_undo_in_the_pin_phase_says_statics_were_kept",
            lambda: step(), "ERROR",
            ("stopped by an undo", "no pin was captured", KEPT))

        held("clear_all_deformations")
        started = held("recapture_all_deformations")
        yield from until(sd._capture_job, 3)
        mid = sd._capture_job["active"]
        step()
        outcome = yield from ended()
        mcp_check(result, "E_undo_in_the_static_phase_says_nothing_was_written",
                  started["ok"] and mid and outcome.get("level") == "ERROR"
                  and "nothing was written" in outcome.get("message", "")
                  and KEPT not in outcome.get("message", "")
                  and not info()["static_cache"],
                  {"outcome": outcome, "state": info()})

        pins = info()["pins"]
        data = groups_mod.get_addon_data(bpy.context.scene)
        cg_now = next(getattr(data, "object_group_%d" % k).uuid
                      for k in range(32)
                      if getattr(data, "object_group_%d" % k).pin_vertex_groups)
        started = held("capture_pin_deformation",
                       {"group_uuid": cg_now,
                        "vertex_group_identifier": "ClothA::PinA"})
        yield from until(pc._capture_job, 3)
        mid = pc._capture_job["active"]
        step()
        done = yield from wait_jobs()
        outcome = (done.get("last_outcomes") or {}).get(
            "pin_deformation_capture") or {}
        mcp_check(result, "F_undo_of_a_pin_capture_writes_nothing",
                  started["ok"] and mid and outcome.get("level") == "ERROR"
                  and "no pin was captured" in outcome.get("message", "")
                  and not info()["a"] and not done.get("running_jobs"),
                  {"started": started, "outcome": outcome, "pins": pins,
                   "state": info()})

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
