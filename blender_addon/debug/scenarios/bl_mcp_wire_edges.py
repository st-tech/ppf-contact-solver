# File: scenarios/bl_mcp_wire_edges.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Edges of the MCP wire that were answered as if the request had said
# something else, against a real Blender with every handler registered.
#
#   A. a_weight_of_zero_refuses_json: Accept "application/json;q=0" and
#      "application/json;q=0, */*" are answered 406 (a weight of 0 is "not
#      acceptable", and the most specific range decides); "application/json;
#      q=0.5" is served.
#   B. listen_needs_streams_weighted_above_zero: a subscriptions/listen whose
#      Accept weighs text/event-stream 0 is answered 406, not opened.
#   C. null_params_are_an_invalid_request: "params": null is -32600 at 400
#      with the request's id, in both eras, not read as no params.
#   D. null_arguments_are_refused: tools/call and prompts/get with
#      "arguments": null are -32602, and get_scene_info with arguments left
#      out still runs.
#   E. a_foreign_absolute_target_is_refused: "POST http://rebind.example/mcp"
#      is 403 like a foreign Host; "POST http://127.0.0.1:<port>/mcp" is served.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS runners block loopback HTTP to Blender's in-process MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})


def status_of(reply):
    return reply.get("status")


def body_of(reply):
    try:
        return json.loads(reply.get("body") or "{}")
    except Exception:
        return {}


def raw_exchange(port, request):
    sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    try:
        sock.sendall(request)
        data = b""
        while True:
            more = sock.recv(65536)
            if not more:
                break
            data += more
    finally:
        sock.close()
    try:
        return int(data.split(b" ", 2)[1]), data
    except Exception:
        return 0, data


try:
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port

    # ----- A ---------------------------------------------------------
    seen = {}
    for accept in ("application/json;q=0", "application/json;q=0, */*",
                   "application/json;q=0.5"):
        body, headers = mcp_build("tools/list", {}, request_id=1)
        headers["Accept"] = accept
        seen[accept] = status_of(mcp_post(url, body, headers))
    mcp_check(result, "A_a_weight_of_zero_refuses_json",
              seen == {"application/json;q=0": 406, "application/json;q=0, */*": 406,
                       "application/json;q=0.5": 200}, seen)

    # ----- B ---------------------------------------------------------
    body, headers = mcp_build("subscriptions/listen", {"notifications": {}}, request_id=2)
    headers["Accept"] = "application/json, text/event-stream;q=0"
    listen = mcp_post(url, body, headers, timeout=5.0)
    mcp_check(result, "B_listen_needs_streams_weighted_above_zero",
              status_of(listen) == 406, {"status": status_of(listen)})

    # ----- C ---------------------------------------------------------
    body, headers = mcp_build("tools/list", {}, request_id=3)
    body["params"] = None
    modern = mcp_post(url, body, headers)
    init = mcp_post(url, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                          "params": {"protocolVersion": MCP_LEGACY_VERSION,
                                     "capabilities": {},
                                     "clientInfo": {"name": "rig", "version": "0"}}},
                    {"Content-Type": "application/json", "Accept": "application/json"})
    session_id = {k.lower(): v for k, v in init["headers"].items()}["mcp-session-id"]
    legacy = mcp_post(url, {"jsonrpc": "2.0", "id": 4, "method": "tools/list",
                            "params": None},
                      {"Content-Type": "application/json", "Accept": "application/json",
                       "Mcp-Session-Id": session_id,
                       "MCP-Protocol-Version": MCP_LEGACY_VERSION})
    answers = {"modern": (status_of(modern), body_of(modern).get("error", {}).get("code"),
                          body_of(modern).get("id")),
               "legacy": (status_of(legacy), body_of(legacy).get("error", {}).get("code"),
                          body_of(legacy).get("id"))}
    mcp_check(result, "C_null_params_are_an_invalid_request",
              answers == {"modern": (400, -32600, 3), "legacy": (400, -32600, 4)}, answers)

    # ----- D ---------------------------------------------------------
    codes = {}
    for method, name in (("tools/call", "get_scene_info"), ("prompts/get", "run_simulation")):
        body, headers = mcp_build(method, {"name": name, "arguments": None}, request_id=5)
        reply = mcp_post(url, body, headers)
        codes[method] = (status_of(reply), body_of(reply).get("error", {}).get("code"))
    # A tool runs on Blender's main thread, which this driver holds: the call
    # is driven (mcp_drive pumps the main-thread queue), not merely posted.
    body, headers = mcp_build("tools/call", {"name": "get_scene_info"}, request_id=6)
    omitted = mcp_tool_payload(mcp_parse(mcp_drive(pkg, url, body, headers, timeout=30.0)))
    mcp_check(result, "D_null_arguments_are_refused",
              codes == {"tools/call": (400, -32602), "prompts/get": (400, -32602)}
              and omitted.get("status") == "success",
              {"null": codes, "omitted": omitted.get("status")})

    # ----- E ---------------------------------------------------------
    body, headers = mcp_build("server/discover", {}, request_id=7)
    payload = json.dumps(body).encode("utf-8")
    targets = {}
    for target in ("http://rebind.example/mcp", "http://127.0.0.1:%d/mcp" % port):
        lines = ["POST %s HTTP/1.1" % target, "Host: 127.0.0.1:%d" % port,
                 "Content-Length: %d" % len(payload)]
        lines += ["%s: %s" % item for item in headers.items()]
        status, data = raw_exchange(
            port, ("\r\n".join(lines) + "\r\n\r\n").encode("ascii") + payload)
        targets[target.split("/")[2].split(":")[0]] = status
    mcp_check(result, "E_a_foreign_absolute_target_is_refused",
              targets == {"rebind.example": 403, "127.0.0.1": 200}, targets)
except BaseException as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    try:
        __import__(pkg + ".mcp.mcp_server", fromlist=["_"]).stop_mcp_server()
    except Exception:
        pass
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
