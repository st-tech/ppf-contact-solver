# File: scenarios/bl_mcp_capture_outcome_reaches_client.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What an MCP client learns of a deformation capture by doing what the tool
# that started it says.
#
# capture_static_deformation, capture_pin_deformation and
# recapture_all_deformations start a job that runs after they return. Their
# replies and descriptions told the client to poll the object's or the pin's
# status until frame_count was non-zero. Over an earlier capture that count is
# non-zero from the start, so the client concluded at its first poll, with the
# recording still running and the earlier cache in place; a recording that
# failed kept the earlier cache and its count, so the client read a failure as
# done, and with no earlier cache it would have polled for ever. The outcome
# is in get_modal_job_status, which the replies now name, with the job to
# watch and its last_outcomes entry.
#
# The client below reads the reply and follows it: get_modal_job_status when
# the reply names it, else the status tool the reply names, until the
# condition the reply gives. What it was told is then held to what Blender
# holds, read back independently (the cache on the object, the job flags).
#
#   A. replies_name_the_job_status -- each of the three replies, and each
#      tool's description, names get_modal_job_status and the job's
#      last_outcomes entry, and none sends the client to a frame count.
#   B. a_recapture_is_learned_when_written -- a capture over an earlier one,
#      of a changed animation: when the client concludes, no capture runs, it
#      was told INFO, and the cache on the object is the new recording.
#   C. a_failed_capture_is_learned -- a recording that stops on an object
#      disabled in viewports, accepted: the client is told ERROR, and the
#      earlier cache is still the one on the object.
#   D. a_pin_recapture_is_learned_when_written -- B for a pin.
#   E. a_recapture_all_is_learned_when_written -- Re-capture All over both
#      earlier captures: told INFO under recapture_all_deformations, both
#      caches the new recordings.
#   F. a_job_ending_between_polls_is_told -- a capture that records its
#      frames in one timer tick, so it can end before the client's first
#      poll: no poll reads it not running without its outcome, and the
#      outcome is INFO.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# It drives the add-on's in-process MCP server and never steps the solver.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# The captures advance on timer ticks, which --background (the Windows CI
# leg) does not run.
NEEDS_EVENT_LOOP = True

PLATFORMS = ("linux", "win32")

_CHECKS = (
    "A_replies_name_the_job_status",
    "B_a_recapture_is_learned_when_written",
    "C_a_failed_capture_is_learned",
    "D_a_pin_recapture_is_learned_when_written",
    "E_a_recapture_all_is_learned_when_written",
    "F_a_job_ending_between_polls_is_told",
)

_DRIVER_BODY = r"""
import hashlib
import importlib
import traceback

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


# The last keyframe: every capture below records frames 1..LAST.
LAST = 150

try:
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    pc2 = importlib.import_module(pkg + ".core.pc2")
    static_ops = importlib.import_module(pkg + ".ui.dynamics.static_deform_ops")
    pin_ops = importlib.import_module(pkg + ".ui.dynamics.pin_capture_ops")

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start, scene.frame_end = 1, LAST
    scene.frame_set(1)
    # Fine enough that a capture of it spans many timer ticks.
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=120, y_subdivisions=120,
                                    size=2.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    ground.shape_key_add(name="Basis")
    lift = ground.shape_key_add(name="Lift")
    for frame, value in ((1, 0.0), (LAST, 1.0)):
        lift.value = value
        lift.keyframe_insert("value", frame=frame)

    def set_lift(dz):
        basis = ground.data.shape_keys.key_blocks["Basis"]
        for point, base in zip(lift.data, basis.data):
            point.co = (base.co.x, base.co.y, base.co.z + dz)

    set_lift(1.0)

    # Records its three frames in the first timer tick.
    bpy.ops.mesh.primitive_plane_add(size=0.3, location=(4.0, 0.0, 0.0))
    tiny = bpy.context.active_object
    tiny.name = "Tiny"
    tiny.shape_key_add(name="Basis")
    tiny_key = tiny.shape_key_add(name="Up")
    for point in tiny_key.data:
        point.co.z += 0.1
    for frame, value in ((1, 0.0), (3, 1.0)):
        tiny_key.value = value
        tiny_key.keyframe_insert("value", frame=frame)

    bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                    size=0.3, location=(0.0, 4.0, 0.0))
    sheet = bpy.context.active_object
    sheet.name = "PinSheet"
    sheet.vertex_groups.new(name="PinVG").add([0, 1], 1.0, "REPLACE")
    mover = bpy.data.objects.new("PinMover", None)
    scene.collection.objects.link(mover)
    hook = sheet.modifiers.new("Hook", "HOOK")
    hook.object = mover
    hook.vertex_group = "PinVG"

    def set_travel(dz):
        action_owner = mover
        if action_owner.animation_data is not None:
            action_owner.animation_data_clear()
        mover.location = (0.0, 0.0, 0.0)
        mover.keyframe_insert("location", frame=1)
        mover.location = (0.0, 0.0, dz)
        mover.keyframe_insert("location", frame=LAST)
        mover.location = (0.0, 0.0, 0.0)

    set_travel(0.2)
    scene.frame_set(1)

    def tool(name, arguments, request_id):
        payload, raw = mcp_tool(pkg, url, name, arguments, request_id=request_id)
        if raw.get("isError"):
            raise RuntimeError("setup %s refused: %r" % (name, payload))
        return payload

    static_g = tool("create_group", {"type": "STATIC"}, 1)["group_uuid"]
    tool("add_objects_to_group",
         {"group_uuid": static_g, "object_names": ["Ground", "Tiny"]}, 2)
    pin_g = tool("create_group", {"type": "SHELL"}, 3)["group_uuid"]
    tool("add_objects_to_group",
         {"group_uuid": pin_g, "object_names": ["PinSheet"]}, 4)
    tool("add_pin_vertex_group",
         {"group_uuid": pin_g, "vertex_group_identifier": "PinSheet::PinVG"}, 5)

    STATIC_ARGS = {"group_uuid": static_g, "object_name": "Ground"}
    PIN_ARGS = {"group_uuid": pin_g, "vertex_group_identifier": "PinSheet::PinVG"}

    def call(name, arguments=None, timeout=60.0):
        # A tools/call from a thread, as a client sends it, while the main
        # thread goes on ticking (the captures advance on its timers).
        call.n += 1
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments or {}}, call.n)
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(resp=mcp_post(url, body, headers, timeout=timeout)),
            daemon=True)
        thread.start()
        waited = 0.0
        while thread.is_alive() and waited < timeout + 2.0:
            waited += 0.01
            yield 0.01
        envelope = mcp_parse(box.get("resp"))
        payload = mcp_tool_payload(envelope) if "result" in envelope else {}
        if "result" not in envelope or (envelope["result"] or {}).get("isError"):
            payload = dict(payload, status="error",
                           message=payload.get("message") or str(envelope)[:300])
        return payload
    call.n = 100

    def capture_running():
        return bool(static_ops.is_capture_running()
                    or pin_ops.is_pin_capture_running())

    def wait_idle(timeout=120.0):
        waited = 0.0
        while capture_running() and waited < timeout:
            waited += 0.05
            yield 0.05

    def static_cache():
        cache = pc2.get_static_deform_cache(ground)
        return None if cache is None else np.array(cache, dtype=np.float64)

    def pin_cache():
        cache = pc2.get_pin_anim_cache(sheet, "PinVG")
        return None if cache is None else np.array(cache, dtype=np.float64)

    def digest(arr):
        return None if arr is None else hashlib.sha1(
            np.ascontiguousarray(arr, dtype=np.float32).tobytes()).hexdigest()

    def travel(arr):
        # How far the farthest point moved from the first frame to the last:
        # the same in any frame of axes the cache is written in.
        if arr is None or len(arr) < 2:
            return None
        return float(np.linalg.norm(arr[-1] - arr[0], axis=-1).max())

    def follow(reply, job, outcome_key, status_calls, timeout=120.0):
        # Do what *reply* says to learn how the job ended. Returns what the
        # client was told, which tool told it, and whether any poll read the
        # job as not running with no outcome to say how it ended.
        text = str(reply.get("message", ""))
        waited, polls, silent = 0.0, 0, 0
        if "get_modal_job_status" in text:
            while waited < timeout:
                st = yield from call("get_modal_job_status")
                polls += 1
                if job is None:
                    running = bool(st.get("running_jobs"))
                else:
                    entry = [j for j in st.get("jobs", []) if j.get("job") == job]
                    running = bool(entry and entry[0].get("running"))
                told = (st.get("last_outcomes") or {}).get(outcome_key)
                if not running and told:
                    return {"via": "get_modal_job_status", "told": told,
                            "polls": polls, "silent_idle_polls": silent}
                if not running:
                    silent += 1
                waited += 0.05
                yield 0.05
            return {"via": "get_modal_job_status", "told": None, "polls": polls,
                    "silent_idle_polls": silent, "timed_out": True}
        # The earlier replies: poll the named status tool until it reports a
        # non-zero frame count.
        named = [(t, a) for t, a in status_calls if t in text]
        if not named:
            return {"via": None, "told": None, "reply": text[:300]}
        while waited < timeout:
            reads = {}
            for t, a in named:
                reads[t] = yield from call(t, a)
                polls += 1
            if all(int(v.get("frame_count") or 0) > 0 for v in reads.values()):
                return {"via": [t for t, _a in named], "told": reads, "polls": polls}
            waited += 0.05
            yield 0.05
        return {"via": [t for t, _a in named], "told": None, "timed_out": True}

    def level(learned):
        told = learned.get("told") or {}
        return told.get("level") if isinstance(told, dict) else None

    STATIC_STATUS = [("get_static_deformation_status", STATIC_ARGS)]
    PIN_STATUS = [("get_pin_deformation_status", PIN_ARGS)]

    def session():
        object_ops = importlib.import_module(pkg + ".mcp.handlers.object_ops")

        # The earlier captures every check below records over.
        first = yield from call("capture_static_deformation", STATIC_ARGS)
        yield from wait_idle()
        first_pin = yield from call("capture_pin_deformation", PIN_ARGS)
        yield from wait_idle()
        old_static, old_pin = static_cache(), pin_cache()
        if old_static is None or old_pin is None:
            raise RuntimeError("setup: no first captures: %r %r" % (first, first_pin))

        # ---- B: a capture over the earlier one -------------------------
        set_lift(2.0)
        reply_static = yield from call("capture_static_deformation", STATIC_ARGS)
        learned = yield from follow(reply_static, "static_deformation_capture",
                                    "static_deformation_capture", STATIC_STATUS)
        # Read in the step the client concluded in.
        running_then, now = capture_running(), static_cache()
        mcp_check(result, "B_a_recapture_is_learned_when_written",
                  reply_static.get("status") != "error"
                  and level(learned) == "INFO" and not running_then
                  and digest(now) != digest(old_static)
                  and abs((travel(now) or 0.0) - 2.0) < 1e-3,
                  {"reply": reply_static.get("message"), "learned": learned,
                   "running_when_concluded": running_then,
                   "travel_before": travel(old_static), "travel_now": travel(now)})
        yield from wait_idle()
        old_static = static_cache()

        # ---- C: a recording that fails part way --------------------------
        set_lift(3.0)
        # Accepted, and the recording ends with an error at its first frame.
        ground.hide_viewport = True
        reply_fail = yield from call("capture_static_deformation", STATIC_ARGS)
        learned = yield from follow(reply_fail, "static_deformation_capture",
                                    "static_deformation_capture", STATIC_STATUS)
        running_then, now = capture_running(), static_cache()
        mcp_check(result, "C_a_failed_capture_is_learned",
                  reply_fail.get("status") != "error"
                  and level(learned) == "ERROR"
                  and "disabled in viewports" in str((learned.get("told") or {}).get("message"))
                  and not running_then and digest(now) == digest(old_static),
                  {"reply": reply_fail.get("message"), "learned": learned,
                   "running_when_concluded": running_then,
                   "cache_kept": digest(now) == digest(old_static)})
        yield from wait_idle()
        ground.hide_viewport = False
        scene.frame_set(1)

        # ---- D: a pin capture over the earlier one ---------------------
        set_travel(0.5)
        scene.frame_set(1)
        reply_pin = yield from call("capture_pin_deformation", PIN_ARGS)
        learned = yield from follow(reply_pin, "pin_deformation_capture",
                                    "pin_deformation_capture", PIN_STATUS)
        running_then, now = capture_running(), pin_cache()
        mcp_check(result, "D_a_pin_recapture_is_learned_when_written",
                  reply_pin.get("status") != "error"
                  and level(learned) == "INFO" and not running_then
                  and digest(now) != digest(old_pin)
                  and abs((travel(now) or 0.0) - 0.5) < 1e-3,
                  {"reply": reply_pin.get("message"), "learned": learned,
                   "running_when_concluded": running_then,
                   "travel_before": travel(old_pin), "travel_now": travel(now)})
        yield from wait_idle()
        old_static, old_pin = static_cache(), pin_cache()

        # ---- E: Re-capture All over both ---------------------------------
        set_lift(4.0)
        set_travel(0.8)
        scene.frame_set(1)
        reply_all = yield from call("recapture_all_deformations")
        learned = yield from follow(reply_all, None, "recapture_all_deformations",
                                    STATIC_STATUS + PIN_STATUS)
        running_then = capture_running()
        now_static, now_pin = static_cache(), pin_cache()
        mcp_check(result, "E_a_recapture_all_is_learned_when_written",
                  reply_all.get("status") != "error"
                  and level(learned) == "INFO" and not running_then
                  and digest(now_static) != digest(old_static)
                  and digest(now_pin) != digest(old_pin)
                  and abs((travel(now_static) or 0.0) - 4.0) < 1e-3
                  and abs((travel(now_pin) or 0.0) - 0.8) < 1e-3,
                  {"reply": reply_all.get("message"), "learned": learned,
                   "running_when_concluded": running_then,
                   "travel_static": travel(now_static), "travel_pin": travel(now_pin)})
        yield from wait_idle()

        # ---- F: a job that can end before the first poll ---------------
        tiny_args = {"group_uuid": static_g, "object_name": "Tiny"}
        outcomes = []
        for attempt in range(3):
            reply_tiny = yield from call("capture_static_deformation", tiny_args)
            learned = yield from follow(reply_tiny, "static_deformation_capture",
                                        "static_deformation_capture",
                                        [("get_static_deformation_status", tiny_args)])
            outcomes.append(learned)
            yield from wait_idle()
        mcp_check(result, "F_a_job_ending_between_polls_is_told",
                  all(level(o) == "INFO" and o.get("silent_idle_polls") == 0
                      for o in outcomes),
                  {"learned": outcomes})

        # ---- A: what the replies and descriptions say ----------------------
        replies = {"capture_static_deformation": (reply_static, "static_deformation_capture"),
                   "capture_pin_deformation": (reply_pin, "pin_deformation_capture"),
                   "recapture_all_deformations": (reply_all, "recapture_all_deformations")}
        found = {}
        for name, (reply, key) in replies.items():
            msg = str(reply.get("message", ""))
            doc = " ".join((getattr(object_ops, name).__doc__ or "").split())
            found[name] = {"message": msg, "doc_names_status": "get_modal_job_status" in doc,
                           "doc_names_outcome": key in doc and "last_outcomes" in doc}
            found[name]["ok"] = ("get_modal_job_status" in msg and key in msg
                                 and "last_outcomes" in msg
                                 and "frame_count" not in msg
                                 and "frame count" not in msg
                                 and found[name]["doc_names_status"]
                                 and found[name]["doc_names_outcome"])
        mcp_check(result, "A_replies_name_the_job_status",
                  all(v["ok"] for v in found.values()), found)

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            importlib.import_module(pkg + ".mcp.mcp_server").stop_mcp_server()
        except Exception:
            pass
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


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
