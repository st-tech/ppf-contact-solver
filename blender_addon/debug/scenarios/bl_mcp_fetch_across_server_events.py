# File: scenarios/bl_mcp_fetch_across_server_events.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A Fetch All that fetch_animation started, under the MCP server's Stop and
# restart and an add-on reload. The frame pump is held to one frame a tick, so
# each event comes with some frames applied and the rest to come.
#
#   A. stop_leaves_the_fetch_running: the server is stopped mid-fetch; the
#      fetch still ends INFO with every frame, and a client of the next server
#      reads that.
#   B. a_restart_keeps_the_fetch_readable: restarted mid-fetch, an
#      initialize-era session of the old run is answered 404; a new one reads
#      the fetch as running, is refused a second one, and reads its end.
#   C. a_reload_says_the_fetch_was_cut_short: an add-on reload mid-fetch ends
#      it; get_fetch_status says so, no frame arrives afterwards, and with no
#      connection unfetched_count is 0, as its description says.
#   D. the_next_fetch_after_a_reload_is_whole: reconnected, the missing frames
#      are counted and fetch_animation brings every frame.
#   E. a_reload_leaves_no_event_timer: with no job running, the window gets no
#      TIMER event, before the reload and after it: the cut fetch's own timer
#      was removed with its operator.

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
    "A_stop_leaves_the_fetch_running",
    "B_a_restart_keeps_the_fetch_readable",
    "C_a_reload_says_the_fetch_was_cut_short",
    "D_the_next_fetch_after_a_reload_is_whole",
    "E_a_reload_leaves_no_event_timer",
)

_DRIVER_BODY = r"""
import importlib
import os
import sys
import threading
import time
import traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_fetch_across_server_events"
FRAMES = 30
ALL = FRAMES - 1


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


def module(name):
    return importlib.import_module(pkg + name)


def one_frame_a_tick():
    module(".core.client").PUMP_BUDGET_S = 0.0


def wait(dh, predicate, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        if predicate():
            return True
        time.sleep(0.05)
    return False


try:
    dh = DriverHelpers(pkg, result)
    plane = dh.reset_scene_to_pinned_plane(name="FetchSheet")
    plane.vertex_groups["AllPin"].remove([2, 3])
    dh.configure_state(project_name=PROJECT, frame_count=FRAMES,
                       gravity=(0.0, 0.0, -9.8))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=PROJECT)
    registry = module(".mcp.decorators").get_handler_registry()
    registry["transfer_data"]["func"]({})
    built = wait(dh, lambda: not dh.com.busy()
                 and dh.facade.engine.state.solver.name == "READY", 120.0)
    registry["run_simulation"]["func"]({})
    ran = dh._await_running_then_ready(timeout=120.0)
    dh.force_frame_query(expected_frames=ALL)
    dh.wait_not_busy(timeout=30.0)
    if not (built and ran):
        raise RuntimeError("setup: built=%r ran=%r" % (built, ran))

    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    ids = [0]

    def request(method, params, version=None, headers=None, meta=None):
        # Yields until the reply is in, and returns the response.
        ids[0] += 1
        body, built_headers = mcp_build(method, params, ids[0],
                                        version=version, meta=meta)
        if meta is False:
            # The initialize era mirrors nothing of the body in headers.
            del built_headers["Mcp-Method"]
            built_headers.pop("Mcp-Name", None)
        built_headers.update(headers or {})
        box = {}
        thread = threading.Thread(
            target=lambda: box.update(
                resp=mcp_post(url, body, built_headers, timeout=60.0)),
            daemon=True)
        thread.start()
        deadline = time.monotonic() + 60.0
        while thread.is_alive():
            if time.monotonic() > deadline:
                raise RuntimeError("%s was not answered" % method)
            yield 0.02
        return box["resp"]

    def tool(name, arguments=None):
        resp = yield from request(
            "tools/call", {"name": name, "arguments": arguments or {}})
        return mcp_tool_payload(mcp_parse(resp))

    def part_fetched():
        state = module(".models.groups").get_addon_data(bpy.context.scene).state
        return len(state.convert_fetched_frames_to_list())

    def arrived():
        # The frames of the run or fetch before are still applied a few a tick,
        # and a clear or a fetch asked meanwhile is refused.
        deadline = time.monotonic() + 60.0
        while module(".core.facade").communicator.frames_arriving():
            if time.monotonic() > deadline:
                raise RuntimeError("frames never stopped arriving")
            yield 0.1

    def start_fetch():
        yield from arrived()
        cleared = yield from tool("clear_local_animation")
        one_frame_a_tick()
        started = yield from tool("fetch_animation")
        deadline = time.monotonic() + 40.0
        while part_fetched() < 3:
            if time.monotonic() > deadline:
                raise RuntimeError("no frame arrived: %r %r" % (cleared, started))
            yield 0.02
        if part_fetched() >= ALL:
            raise RuntimeError("the fetch ended before the event")
        return started

    def settled():
        deadline = time.monotonic() + 60.0
        while True:
            status = yield from tool("get_fetch_status")
            if not status["frames_arriving"] and status["last_fetch"]:
                return status
            if time.monotonic() > deadline:
                raise RuntimeError("the fetch never ended: %r" % (status,))
            yield 0.2

    def whole(status):
        pc2 = dh.find_pc2_for(plane_now())
        return (status["last_fetch"]["level"] == "INFO"
                and status["fetched_count"] == ALL
                and status["unfetched_count"] == 0
                and bool(pc2)
                and module(".core.client").read_pc2_frame_count(pc2) == FRAMES)

    def plane_now():
        return bpy.data.objects["FetchSheet"]

    ticks = [0]

    class RIG_OT_CountTimers(bpy.types.Operator):
        # Counts the TIMER events the window gets; it has no timer of its own.
        bl_idname = "rig.count_timers"
        bl_label = "Count Timers"

        def invoke(self, context, event):
            context.window_manager.modal_handler_add(self)
            return {"RUNNING_MODAL"}

        def modal(self, context, event):
            if event.type == "TIMER":
                ticks[0] += 1
            return {"PASS_THROUGH"}

    bpy.utils.register_class(RIG_OT_CountTimers)
    window = bpy.context.window_manager.windows[0]
    with bpy.context.temp_override(window=window):
        bpy.ops.rig.count_timers("INVOKE_DEFAULT")

    def busy_operators():
        return [op.bl_idname for op in window.modal_operators
                if op is not None and op.bl_idname != "RIG_OT_count_timers"]

    def idle_timer_events():
        # The timer events of one second in which no operator of the add-on ran.
        # On a loaded host one can start late, and its own timer is no leak.
        deadline = time.monotonic() + 30.0
        while True:
            while (busy := busy_operators()):
                if time.monotonic() > deadline:
                    raise RuntimeError("the add-on's operators never ended: %r" % busy)
                yield 0.2
            yield 0.5
            before = ticks[0]
            quiet = True
            for _ in range(20):
                quiet = quiet and not busy_operators()
                yield 0.05
            if quiet and not busy_operators():
                return ticks[0] - before

    def session():
        global dh, mcp_mod

        # A: Stop.
        yield from start_fetch()
        at_stop = part_fetched()
        mcp_mod.stop_mcp_server()
        deadline = time.monotonic() + 60.0
        while module(".core.facade").communicator.frames_arriving():
            if time.monotonic() > deadline:
                raise RuntimeError("the fetch stopped with the server")
            yield 0.1
        mcp_start_server(pkg, port)
        status = yield from settled()
        mcp_check(result, "A_stop_leaves_the_fetch_running",
                  at_stop < ALL and whole(status),
                  {"at_stop": at_stop, "status": status})

        # B: restart, in the initialize era.
        def open_session():
            resp = yield from request("initialize", {
                "protocolVersion": MCP_LEGACY_VERSION, "capabilities": {},
                "clientInfo": {"name": "rig", "version": "1"},
            }, version=MCP_LEGACY_VERSION, meta=False)
            headers = {k.lower(): v for k, v in resp["headers"].items()}
            return {"Mcp-Session-Id": headers["mcp-session-id"]}

        def legacy(session_headers, name):
            resp = yield from request(
                "tools/call", {"name": name, "arguments": {}},
                version=MCP_LEGACY_VERSION, headers=session_headers,
                meta=False)
            return resp["status"], mcp_tool_payload(mcp_parse(resp))

        yield from arrived()
        yield from tool("clear_local_animation")
        one_frame_a_tick()
        old = yield from open_session()
        _, started = yield from legacy(old, "fetch_animation")
        while part_fetched() < 3:
            yield 0.02
        at_restart = part_fetched()
        mcp_mod.stop_mcp_server()
        mcp_start_server(pkg, port)
        gone_status, _ = yield from legacy(old, "get_fetch_status")
        new = yield from open_session()
        _, running = yield from legacy(new, "get_fetch_status")
        _, second = yield from legacy(new, "fetch_animation")
        status = yield from settled()
        mcp_check(result, "B_a_restart_keeps_the_fetch_readable",
                  started.get("status") == "success" and at_restart < ALL
                  and gone_status == 404
                  and running["frames_arriving"] is True
                  and running["last_fetch"] is None
                  and second.get("status") == "error" and whole(status),
                  {"started": started, "gone": gone_status,
                   "running": running, "second": second, "status": status})

        # C: an add-on reload.
        idle_before = yield from idle_timer_events()
        yield from start_fetch()
        reload_mod = module(".core.reload_server")
        reload_mod._save_server_state_before_reload()
        bpy.ops.preferences.addon_disable(module=pkg)
        at_reload = None
        for name in [n for n in sys.modules
                     if n == pkg or n.startswith(pkg + ".")]:
            del sys.modules[name]
        importlib.invalidate_caches()
        bpy.ops.preferences.addon_enable(module=pkg)
        yield from mcp_wait_reload_settled(pkg)
        mcp_mod = module(".mcp.mcp_server")
        at_reload = part_fetched()
        first = yield from tool("get_fetch_status")
        yield 1.0
        later = yield from tool("get_fetch_status")
        last = first["last_fetch"] or {}
        mcp_check(result, "C_a_reload_says_the_fetch_was_cut_short",
                  0 < at_reload < ALL and last.get("level") == "ERROR"
                  and "Cut short" in last.get("message", "")
                  and first["frames_arriving"] is False
                  and later["fetched_count"] == at_reload
                  and later["unfetched_count"] == 0,
                  {"at_reload": at_reload, "first": first, "later": later})

        idle_after = yield from idle_timer_events()
        mcp_check(result, "E_a_reload_leaves_no_event_timer",
                  idle_before == 0 and idle_after == 0,
                  {"before": idle_before, "after": idle_after})

        # D: reconnect and fetch again.
        dh = DriverHelpers(pkg, result)
        dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                   project_name=PROJECT)
        dh.force_frame_query(expected_frames=ALL)
        dh.wait_not_busy(timeout=30.0)
        connected = yield from tool("get_fetch_status")
        started = yield from tool("fetch_animation")
        status = yield from settled()
        mcp_check(result, "D_the_next_fetch_after_a_reload_is_whole",
                  connected["unfetched_count"] == ALL - at_reload
                  and started.get("status") == "success" and whole(status),
                  {"connected": connected, "started": started,
                   "status": status})

    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        try:
            module(".mcp.mcp_server").stop_mcp_server()
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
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
