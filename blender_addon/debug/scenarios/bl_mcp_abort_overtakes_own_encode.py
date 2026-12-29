# File: scenarios/bl_mcp_abort_overtakes_own_encode.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# abort_operation reaches the encode an MCP tool started.
#
# A staged tool answers when its stages end, and the calls behind it wait for
# it. abort_operation waited too, so a client could not press the panel's
# Cancel on its own transfer_data, run_simulation or update_params: the abort
# ran once the scene had been sent. The server is the stub of
# bl_mcp_staged_tools_yield: nothing is solved. Every request goes over HTTP.
#
#   A. abort_cancels_the_callers_encode: for each staged tool, an abort sent
#      while it encodes is answered, the tool's call is refused as canceled and
#      nothing is sent or started.
#   B. other_calls_still_wait: a get_remote_status sent before that abort runs
#      only after the tool's own reply, so only the abort overtakes.
#   C. abort_with_nothing_running_is_refused: after that, an abort is refused.
#   D. the_next_call_encodes: the same tool then succeeds with its effect.
#   E. a_tick_takes_the_aborts_queued_when_it_began: an abort posted while one
#      overtakes waits for the next tick, so a client that keeps posting does
#      not hold the main thread, which the encode needs to end.
#   F. a_legacy_session_aborts_its_own_encode: an initialize-era session does
#      A on its own requests, for each staged tool.
#   G. a_cancel_ends_the_encode_and_a_delete_does_not: that session cancels the
#      staged call (notifications/cancelled), which gets no response, and the
#      encode stops by itself with nothing sent. A DELETE of the session is no
#      cancellation: the encode goes on, and another session's abort stops it.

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
    "A_abort_cancels_the_callers_encode",
    "B_other_calls_still_wait",
    "C_abort_with_nothing_running_is_refused",
    "D_the_next_call_encodes",
    "E_a_tick_takes_the_aborts_queued_when_it_began",
    "F_a_legacy_session_aborts_its_own_encode",
    "G_a_cancel_ends_the_encode_and_a_delete_does_not",
)

_BODY = r"""
# Long enough that a request sent part way arrives while the encode runs.
DELAY_S = 0.25


def script():
    setup_scene()
    yield
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    ids = [0]
    # What ran on the main thread, and when the staged call was answered.
    ran_order = []
    execute, finish = task_system._execute_blender_task, task_system._finish_later

    def executing(kind, args):
        ran_order.append(kind)
        return execute(kind, args)

    def answered(task_id, reply):
        ran_order.append("answered")
        finish(task_id, reply)

    task_system._execute_blender_task = executing
    task_system._finish_later = answered

    def send(name, arguments):
        ids[0] += 1
        body, headers = mcp_build(
            "tools/call", {"name": name, "arguments": arguments}, ids[0])
        box = {}

        def post_it():
            resp = mcp_post(url, body, headers, timeout=60.0)
            box["reply"] = mcp_tool_payload(mcp_parse(resp))

        thread = threading.Thread(target=post_it, daemon=True)
        thread.start()
        return thread, box

    def wait(*threads):
        start = time.monotonic()
        while any(t.is_alive() for t in threads):
            if time.monotonic() - start > 40.0:
                raise RuntimeError("a call was not answered")
            yield

    def effects():
        return len(sent) + len(ran) + len(resumed)

    def legacy_body(method, params, request_id):
        body = {"jsonrpc": "2.0", "method": method, "params": params}
        if request_id is not None:
            body["id"] = request_id
        return body

    def legacy_send(method, params, session=None, notify=False):
        ids[0] += 1
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json, text/event-stream"}
        if session:
            headers["Mcp-Session-Id"] = session
            headers["MCP-Protocol-Version"] = MCP_LEGACY_VERSION
        body = legacy_body(method, params, None if notify else ids[0])
        box = {"id": ids[0]}
        thread = threading.Thread(
            target=lambda: box.update(
                resp=mcp_post(url, body, headers, timeout=60.0)),
            daemon=True)
        thread.start()
        return thread, box

    def legacy_session():
        thread, box = legacy_send("initialize", {
            "protocolVersion": MCP_LEGACY_VERSION, "capabilities": {},
            "clientInfo": {"name": "rig", "version": "1"}})
        yield from wait(thread)
        found = {k.lower(): v for k, v in box["resp"]["headers"].items()}
        return found["mcp-session-id"]

    def legacy_call(session, name, arguments):
        return legacy_send(
            "tools/call", {"name": name, "arguments": arguments}, session)

    def payload(box):
        return mcp_tool_payload(mcp_parse(box["resp"]))

    def encoding(call):
        start = time.monotonic()
        while not (progress.is_active() and parts[0] > 0) and call.is_alive():
            if time.monotonic() - start > 20.0:
                raise RuntimeError("no encode started")
            yield

    legacy, gone = {}, {}
    for tool, args, stages in TOOLS:
        session = yield from legacy_session()
        prepare(tool)
        call, call_box = legacy_call(session, tool, call_args(tool, args))
        yield from encoding(call)
        abort, abort_box = legacy_call(session, "abort_operation", {})
        yield from wait(call, abort)
        legacy[tool] = {"call": payload(call_box),
                        "abort": payload(abort_box), "did": effects()}
        for way in ("cancelled", "deleted"):
            prepare(tool)
            call, call_box = legacy_call(session, tool, call_args(tool, args))
            yield from encoding(call)
            if way == "cancelled":
                note, note_box = legacy_send(
                    "notifications/cancelled",
                    {"requestId": call_box["id"]}, session, notify=True)
                yield from wait(note, call)
                start = time.monotonic()
                while progress.is_active() and time.monotonic() - start < 20.0:
                    yield
                gone[tool + " " + way] = {
                    "still": progress.is_active(),
                    "call_body": (call_box.get("resp") or {}).get("body", "")[:300],
                    "did": effects()}
                continue
            mcp_verb(url, "DELETE", {"Mcp-Session-Id": session})
            session = yield from legacy_session()
            still = progress.is_active()
            abort, abort_box = legacy_call(session, "abort_operation", {})
            yield from wait(abort, call)
            gone[tool + " " + way] = {
                "encoding_at_abort": still, "abort": payload(abort_box),
                "call_body": (call_box.get("resp") or {}).get("body", "")[:300],
                "did": effects()}

    cancel, order, idle, after = {}, {}, {}, {}
    for tool, args, stages in TOOLS:
        prepare(tool)
        args = call_args(tool, args)
        ran_order.clear()
        call, call_box = send(tool, args)
        start = time.monotonic()
        while not (progress.is_active() and parts[0] > 0) and call.is_alive():
            if time.monotonic() - start > 20.0:
                raise RuntimeError("no encode started")
            yield
        status, status_box = send("get_remote_status", {})
        while not task_system._mcp_task_queue:
            yield
        abort, abort_box = send("abort_operation", {})
        yield from wait(call, abort, status)
        cancel[tool] = {"call": call_box.get("reply"),
                        "abort": abort_box.get("reply"), "did": effects()}
        order[tool] = list(ran_order)
        again, again_box = send("abort_operation", {})
        yield from wait(again)
        idle[tool] = again_box.get("reply")
        prepare(tool)
        call, call_box = send(tool, args)
        yield from wait(call)
        after[tool] = {"call": call_box.get("reply"), "did": effects()}

    prepare("transfer_data")
    staged = task_system.post_mcp_task("transfer_data", {})
    start = time.monotonic()
    while not (progress.is_active() and parts[0] > 0):
        if time.monotonic() - start > 20.0:
            raise RuntimeError("no encode started")
        yield
    posted = []

    def executing_and_posting(kind, args):
        # Each abort that runs posts the next one, up to a bound that ends the
        # test.
        if kind == "abort_operation" and len(posted) < 20:
            posted.append(task_system.post_mcp_task("abort_operation", {}))
        return executing(kind, args)

    posted.append(task_system.post_mcp_task("abort_operation", {}))
    ran_order.clear()
    task_system._execute_blender_task = executing_and_posting
    task_system.process_mcp_tasks()
    taken = ran_order.count("abort_operation")
    task_system._execute_blender_task = executing
    while task_system.mcp_task_pending(staged) or any(
            task_system.mcp_task_pending(t) for t in posted):
        yield
    for task_id in [staged] + posted:
        task_system.try_get_mcp_result(task_id)
    mcp_mod.stop_mcp_server()
    dh.record(
        "F_a_legacy_session_aborts_its_own_encode",
        all(v["call"].get("status") == "error"
            and "Canceled before" in v["call"].get("message", "")
            and v["abort"].get("status") == "success" and v["did"] == 0
            for v in legacy.values()),
        legacy)
    dh.record(
        "G_a_cancel_ends_the_encode_and_a_delete_does_not",
        all(v["did"] == 0 and (
                v["encoding_at_abort"]
                and v["abort"].get("status") == "success"
                and "Canceled before" in v["call_body"]
                if key.endswith("deleted")
                else not v["still"] and not v["call_body"])
            for key, v in gone.items()),
        gone)
    dh.record("E_a_tick_takes_the_aborts_queued_when_it_began", taken == 1,
              {"aborts_run_in_the_tick": taken})

    dh.record(
        "A_abort_cancels_the_callers_encode",
        all(v["call"].get("status") == "error"
            and "Canceled before" in v["call"].get("message", "")
            and v["abort"].get("status") == "success" and v["did"] == 0
            for v in cancel.values()),
        cancel)
    dh.record(
        "B_other_calls_still_wait",
        all(o == [tool, "abort_operation", "answered", "get_remote_status"]
            for tool, o in order.items()),
        order)
    dh.record(
        "C_abort_with_nothing_running_is_refused",
        all(v.get("status") == "error"
            and "Nothing in progress" in v.get("message", "")
            for v in idle.values()),
        idle)
    dh.record(
        "D_the_next_call_encodes",
        all(v["call"].get("status") == "success" and v["did"] == 1
            for v in after.values()),
        after)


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


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + ml.MCP_LIB + STUB + _BODY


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
