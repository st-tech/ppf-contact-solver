# File: scenarios/bl_mcp_reload_during_staged_call.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The panel's Reload Add-on Now and Full Reload while an MCP call encodes, and
# disabling the add-on with the panel's debug server listening.
#
# The staged tools (transfer_data, run_simulation, update_params and the two
# resume tools) stay unanswered while their stages run, so a reload can land in
# the middle of one. The server is the stub of bl_mcp_staged_tools_yield:
# nothing is solved. Every MCP request goes over HTTP.
#
#   A. the_interrupted_call_is_answered: the call whose encode the reload cut
#      short is answered with an error, and nothing was sent or started.
#   B. a_queued_call_is_refused_as_stopped: a call waiting behind it gets the
#      stopped protocol error.
#   C. the_servers_come_back: the MCP server and the debug server listen again
#      on the ports they had, no encode is left, and abort_operation is refused
#      as nothing is in progress.
#   D. disable_stops_the_debug_server: disabling the add-on closes the port of
#      the debug server started from the panel.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from .bl_mcp_staged_tools_yield import STUB

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_the_interrupted_call_is_answered",
    "B_a_queued_call_is_refused_as_stopped",
    "C_the_servers_come_back",
    "D_disable_stops_the_debug_server",
)

_BODY = r"""
import importlib
import sys

DELAY_S = 0.25

# Each staged tool with the reload button pressed while it encodes.
CASES = (
    ("resume_simulation", "trigger_reload"),
    ("resume_simulation_from", "trigger_full_reload"),
    ("transfer_data", "trigger_full_reload"),
    ("run_simulation", "trigger_reload"),
    ("update_params", "trigger_reload"),
)


def listening(port):
    try:
        socket.create_connection(("127.0.0.1", port), timeout=1.0).close()
    except OSError:
        return False
    return True


def fresh_generation():
    # The stub and its names, on the modules the add-on has now.
    exec(STUB_SOURCE, globals())
    globals()["DELAY_S"] = 0.25


def script():
    setup_scene()
    yield
    # D first, while the debug server is the one the panel's Start made: a
    # reload hands it to the add-on itself.
    reload_port = mcp_alloc_free_port()
    state().reload_port = reload_port
    bpy.ops.addon.start_reload_server()
    was = listening(reload_port)
    bpy.ops.preferences.addon_disable(module=pkg)
    yield
    left = listening(reload_port)
    bpy.ops.preferences.addon_enable(module=pkg)
    fresh_generation()
    install_stub()
    dh.record("D_disable_stops_the_debug_server", was and not left,
              {"listening_before": was, "listening_disabled": left})
    yield
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    state().reload_port = reload_port
    bpy.ops.addon.start_reload_server()
    ids = [0]

    def send(name, arguments):
        ids[0] += 1
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments}, ids[0])
        box = {}

        def post_it():
            resp = mcp_post(url, body, headers, timeout=60.0)
            box["status"] = resp.get("status")
            box["body"] = resp.get("body")

        thread = threading.Thread(target=post_it, daemon=True)
        thread.start()
        return thread, box

    def wait(*threads):
        start = time.monotonic()
        while any(t.is_alive() for t in threads):
            if time.monotonic() - start > 40.0:
                raise RuntimeError("a call was not answered")
            yield

    rows = {}
    for tool, button in CASES:
        prepare(tool)
        args = call_args(tool, dict((t[0], t[1]) for t in TOOLS)[tool])
        call, call_box = send(tool, args)
        start = time.monotonic()
        while not (progress.is_active() and parts[0] > 0) and call.is_alive():
            if time.monotonic() - start > 20.0:
                raise RuntimeError("no encode started for " + tool)
            yield
        queued, queued_box = send("get_remote_status", {})
        while not task_system._mcp_task_queue:
            yield
        old = (sent, ran, resumed, mcp_mod.get_mcp_server())
        old_progress = progress
        encoding = progress.is_active()
        getattr(bpy.ops.addon, button)()
        yield from wait(call, queued)
        # The new generation, once its restart timer has run.
        start = time.monotonic()
        while True:
            new_mcp = sys.modules.get(pkg + ".mcp.mcp_server")
            if (new_mcp is not None and new_mcp is not mcp_mod
                    and new_mcp.is_mcp_running()):
                break
            if time.monotonic() - start > 20.0:
                raise RuntimeError("the MCP server did not come back")
            yield
        mcp_mod = new_mcp
        did = sum(len(x) for x in old[:3])
        fresh_generation()
        install_stub()
        again, again_box = send("abort_operation", {})
        yield from wait(again)
        reload_mod = imp(".core.reload_server")
        rows[tool] = {
            "button": button, "encoding_at_the_press": encoding,
            "call": [call_box.get("status"), call_box.get("body")],
            "queued": [queued_box.get("status"), queued_box.get("body")],
            "did": did,
            "old_encode_left": old_progress.is_active(),
            "port": mcp_mod.get_mcp_server().port,
            "debug_running": reload_mod.get_reload_server_status(),
            "debug_listening": listening(reload_port),
            "abort": mcp_tool_payload(mcp_parse(
                {"body": again_box.get("body"), "status": again_box.get("status")})),
        }

    def refused_call(row):
        status, body = row["call"]
        if status != 200:
            return False
        reply = mcp_tool_payload(mcp_parse({"status": status, "body": body}))
        return reply.get("status") == "error" and "ended before" in reply.get("message", "")

    dh.record(
        "A_the_interrupted_call_is_answered",
        all(v["encoding_at_the_press"] and refused_call(v) and v["did"] == 0
            for v in rows.values()),
        rows)
    stopped = imp(".mcp.listener").STOPPED_MESSAGE
    dh.record(
        "B_a_queued_call_is_refused_as_stopped",
        # 503 before an event stream has opened, on the stream after.
        all(v["queued"][0] in (200, 503) and '"error"' in str(v["queued"][1])
            and stopped in str(v["queued"][1])
            for v in rows.values()),
        {k: v["queued"] for k, v in rows.items()})
    dh.record(
        "C_the_servers_come_back",
        all(v["port"] == port and v["debug_running"] and v["debug_listening"]
            and not v["old_encode_left"]
            and "Nothing in progress" in v["abort"].get("message", "")
            for v in rows.values()),
        rows)
    mcp_mod.stop_mcp_server()
    imp(".core.reload_server").stop_reload_server()


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.01
    except StopIteration:
        return None
    except Exception:
        result["errors"].append(traceback.format_exc())
        return None
"""

_INSTALL = r"""
def install_stub():
    # What setup_scene puts on the modules, without building the scene again.
    runner._backend = stub
    com.build_pipeline = lambda **kw: (sent.append(
        (kw.get("data"), kw.get("param"))), kw["on_landed"](), True)[-1]
    com.run = lambda context=None, on_taken_up=None: (
        ran.append(1), not refuse_run[0])[-1]
    com.resume = lambda context=None, from_frame=None: (
        resumed.append(from_frame), True)[-1]
    utils.duplicate_face_steps = slowed("geometry", utils.duplicate_face_steps)
    for name in ("_encode_scene_params", "_encode_group_params",
                 "_encode_pin_config_steps", "encode_param_anim",
                 "_encode_invisible_colliders"):
        setattr(params_mod, name, slowed("params", getattr(params_mod, name)))
    global scene
    scene = bpy.context.scene
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    stub_source = "STUB_SOURCE = %r\n" % STUB
    return (dl.DRIVER_LIB + ml.MCP_LIB + STUB + stub_source + _INSTALL + _BODY)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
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
