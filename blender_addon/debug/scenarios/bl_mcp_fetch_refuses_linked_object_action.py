# File: scenarios/bl_mcp_fetch_refuses_linked_object_action.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A fetch with Starting Frame above 1 onto an object whose own action is linked
# from another .blend. Blender inserts no key there, so the cache could not be
# held off before the starting frame: the object would show the solve's first
# pose through its own lead-in. Every route refuses and writes nothing.
#
#   A. a_run_s_frames_are_refused: the live fetch of a run reports the refusal,
#      in get_fetch_status `last_fetch`, with no modifier, cache file or fetched
#      frame.
#   B. fetch_animation_is_refused: naming the object and action.
#   C. the_button_is_refused: bpy.ops.solver.fetch_remote_data.
#   D. a_local_action_is_fetched: made local, the fetch keys the cache.
#   E. keys_already_there_are_fetched: the action linked again, now holding
#      those keys, is fetched: nothing needs inserting.
#   F. starting_frame_1_is_fetched: with no lead-in, no key is needed.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)
PLATFORMS = ("linux",)

_CHECKS = (
    "A_a_run_s_frames_are_refused",
    "B_fetch_animation_is_refused",
    "C_the_button_is_refused",
    "D_a_local_action_is_fetched",
    "E_keys_already_there_are_fetched",
    "F_starting_frame_1_is_fetched",
)

_DRIVER_BODY = r"""
import os
import tempfile
import threading
import time
import traceback
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_fetch_linked_object_action"
FRAMES = 10
START = 3


def module(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)


def script():
    plane = dh.reset_scene_to_pinned_plane(name="FetchSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                       gravity=(0.0, 0.0, -9.8))
    state = module(".models.groups").get_addon_data(bpy.context.scene).state
    state.frame_start = START
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")

    # The object's own action comes from a library.
    plane.keyframe_insert("location", frame=1)
    local = plane.animation_data.action
    local.name = "SheetMotion"
    library = os.path.join(tempfile.mkdtemp(), "motion.blend")
    bpy.data.libraries.write(library, {local}, fake_user=True)
    plane.animation_data.action = None
    bpy.data.actions.remove(local)

    def link(path, name):
        with bpy.data.libraries.load(path, link=True) as (src, dst):
            dst.actions = [name]
        linked = dst.actions[0]
        plane.animation_data.action = linked
        plane.animation_data.action_slot = linked.slots[0]
        if linked.is_editable:
            raise RuntimeError("premise: the action is not linked")
        return linked

    link(library, "SheetMotion")

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=PROJECT)
    registry = module(".mcp.decorators").get_handler_registry()
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    ids = [0]

    def tool(name, arguments=None):
        ids[0] += 1
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments or {}}, ids[0])
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(
                resp=mcp_post(url, body, headers, timeout=60.0)),
            daemon=True)
        thread.start()
        deadline = time.monotonic() + 60.0
        while thread.is_alive():
            if time.monotonic() > deadline:
                raise RuntimeError("%s was not answered" % name)
            yield 0.02
        return mcp_tool_payload(mcp_parse(box["resp"]))

    def until(predicate, what, timeout=90.0):
        deadline = time.monotonic() + timeout
        while not predicate():
            if time.monotonic() > deadline:
                raise RuntimeError("never: %s (%s)" % (what, com_state()))
            yield 0.1

    def com_state():
        return (dh.com.info.status.value, dh.com.error, dh.com.busy(),
                dh.facade.engine.state.solver.name)

    def written():
        mod = plane.modifiers.get("ContactSolverCache")
        pc2 = module(".core.pc2")
        key = pc2.object_pc2_key_readonly(plane)
        action = plane.animation_data.action
        return {
            "modifier": mod is not None,
            "cache": bool(key) and os.path.exists(pc2.get_pc2_path(key)),
            "fetched": len(state.convert_fetched_frames_to_list()),
            "curves": sorted(
                fc.data_path for layer in action.layers
                for strip in layer.strips for bag in strip.channelbags
                for fc in bag.fcurves),
        }

    clean = {"modifier": False, "cache": False, "fetched": 0,
             "curves": ["location"] * 3}

    def refused(text):
        return ("linked from another" in text and "FetchSheet" in text
                and "SheetMotion" in text)

    for name in ("transfer_data", "run_simulation"):
        yield from tool(name)
        if name == "transfer_data":
            yield from until(
                lambda: not dh.com.busy()
                and dh.facade.engine.state.solver.name == "READY", "built")
    outcomes = module(".ui.dynamics.job_outcomes").last_outcomes

    def told():
        return str((outcomes.get("fetch_animation") or {}).get("message", ""))

    yield from until(
        lambda: refused(told()) or written()["modifier"], "the run's frames")
    yield from until(
        lambda: dh.facade.engine.state.solver.name in ("READY", "RESUMABLE")
        and not dh.com.busy() and not dh.com.frames_arriving(), "run over")
    last = (yield from tool("get_fetch_status")).get("last_fetch") or {}
    dh.record("A_a_run_s_frames_are_refused",
              last.get("level") == "ERROR"
              and refused(str(last.get("message", "")))
              and written() == clean,
              {"last_fetch": last, "written": written()})

    frame = bpy.context.scene.frame_current
    message = (yield from tool("fetch_animation")).get("message", "")
    dh.record("B_fetch_animation_is_refused",
              refused(message) and written() == clean
              and bpy.context.scene.frame_current == frame,
              {"message": message, "written": written()})

    try:
        out = sorted(bpy.ops.solver.fetch_remote_data())
    except RuntimeError as exc:
        out = str(exc)
    dh.record("C_the_button_is_refused",
              isinstance(out, str) and refused(out) and written() == clean,
              {"out": out, "written": written()})

    def fetch():
        state.clear_fetched_frames()
        payload = yield from tool("fetch_animation")
        if payload.get("status") != "success":
            return payload
        yield from until(
            lambda: not dh.com.busy() and not dh.com.frames_arriving()
            and len(state.convert_fetched_frames_to_list()) > 0, "fetched")
        return payload

    pc2 = module(".core.pc2")

    def keyed(payload):
        return (payload.get("status") == "success"
                and plane.modifiers.get("ContactSolverCache") is not None
                and not pc2.needs_cache_visibility_keys(plane, START))

    plane.animation_data.action.make_local()
    payload = yield from fetch()
    dh.record("D_a_local_action_is_fetched", keyed(payload),
              {"payload": payload, "written": written()})

    local = plane.animation_data.action
    local.name = "KeyedMotion"
    again = os.path.join(tempfile.mkdtemp(), "keyed.blend")
    bpy.data.libraries.write(again, {local}, fake_user=True)
    plane.animation_data.action = None
    bpy.data.actions.remove(local)
    link(again, "KeyedMotion")
    payload = yield from fetch()
    dh.record("E_keys_already_there_are_fetched", keyed(payload),
              {"payload": payload, "written": written(),
               "error": dh.com.error})

    state.frame_start = 1
    payload = yield from fetch()
    mod = plane.modifiers.get("ContactSolverCache")
    dh.record("F_starting_frame_1_is_fetched",
              payload.get("status") == "success" and mod is not None
              and mod.frame_start == 1
              and not plane.animation_data.action.is_editable,
              {"payload": payload, "written": written(),
               "error": dh.com.error})
    mcp_mod.stop_mcp_server()


_steps = script()


def DEFERRED():
    try:
        return next(_steps)
    except StopIteration:
        return None
    except Exception:
        result["errors"].append(traceback.format_exc())
        return None
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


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
