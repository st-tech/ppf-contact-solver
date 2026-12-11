# File: scenarios/bl_mcp_wire_settlements.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Wire behaviours settled against the MCP transport revisions and RFC
# 9110/9112 (pass 24), against a real Blender with every handler registered.
#
#   A. a_body_not_declared_json_is_415: a POST whose Content-Type is missing,
#      text/plain or JSON in another charset is 415 with a JSON-RPC error
#      (-32600, no id); "application/json; charset=utf-8" is served.
#   B. an_unpaired_surrogate_is_not_echoed: an id spelled "\ud800" is -32600
#      at 400 without an id, and the answer carries no surrogate escape.
#   C. a_method_header_outside_ascii_is_32020: Mcp-Method sent as the byte
#      0xE9 with a body method "é" is -32020, not served past the header
#      check (Mcp-Method has no Base64 form).
#   D. a_folded_header_is_400: an obs-fold continuation line is refused 400
#      with a JSON-RPC body, not folded into the field above it.
#   E. every_refusal_is_json: a malformed request line (400), an unknown verb
#      (501), a GET with no session (405) and a POST to another path (404)
#      all answer application/json; a HEAD (405) has no body.
#   F. a_session_get_that_cannot_read_the_stream_is_406: with a live legacy
#      session, GET with Accept application/json is 406; GET with no Accept
#      opens the event stream.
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


def exchange(port, head, body=b"", first_only=False):
    # (status, header block, body) of one request sent as raw bytes.
    sock = socket.create_connection(("127.0.0.1", port), timeout=10.0)
    try:
        sock.sendall(head + b"\r\n\r\n" + body)
        data = b""
        while True:
            more = sock.recv(65536)
            if not more:
                break
            data += more
            if first_only and b"\r\n\r\n" in data:
                break
    finally:
        sock.close()
    top, _, rest = data.partition(b"\r\n\r\n")
    try:
        status = int(data.split(b" ", 2)[1])
    except Exception:
        status = 0
    return status, top.decode("latin-1").lower(), rest


def refusal(status, top, rest):
    # (status, JSON-RPC code, has an id) of a JSON refusal, or the reason not.
    if "content-type: application/json" not in top:
        return (status, "not json", top[:80])
    try:
        payload = json.loads(rest)
    except Exception:
        return (status, "unparsed", rest[:80])
    return (status, payload.get("error", {}).get("code"), "id" in payload)


def post_head(port, headers, length, method="server/discover"):
    lines = ["POST /mcp HTTP/1.1", "Host: 127.0.0.1:%d" % port,
             "Content-Length: %d" % length]
    lines += ["%s: %s" % item for item in headers.items()]
    return "\r\n".join(lines).encode("latin-1")


try:
    port, _ = mcp_start_server(pkg, mcp_alloc_free_port())
    body, base = mcp_build("server/discover", {}, request_id=7)
    payload = json.dumps(body).encode("utf-8")

    # ----- A ---------------------------------------------------------
    seen = {}
    for label, value in (("missing", None), ("text", "text/plain"),
                         ("latin-1", "application/json; charset=latin-1"),
                         ("utf-8", "application/json; charset=utf-8")):
        headers = dict(base)
        headers.pop("Content-Type", None)
        if value is not None:
            headers["Content-Type"] = value
        seen[label] = refusal(*exchange(port, post_head(port, headers, len(payload)), payload))
    mcp_check(result, "A_a_body_not_declared_json_is_415",
              seen["missing"] == (415, -32600, False) and seen["text"] == (415, -32600, False)
              and seen["latin-1"] == (415, -32600, False) and seen["utf-8"][0] == 200, seen)

    # ----- B ---------------------------------------------------------
    raw = payload.replace(b'"id": 7', b'"id": "\\ud800"')
    status, top, rest = exchange(port, post_head(port, base, len(raw)), raw)
    answer = refusal(status, top, rest)
    mcp_check(result, "B_an_unpaired_surrogate_is_not_echoed",
              answer == (400, -32600, False) and b"\\ud800" not in rest,
              {"answer": answer, "body": rest[:200].decode("latin-1")})

    # ----- C ---------------------------------------------------------
    odd, odd_headers = mcp_build("tools/list", {}, request_id=8)
    odd["method"] = "é"
    odd_payload = json.dumps(odd).encode("utf-8")
    odd_headers.pop("Mcp-Method", None)
    head = post_head(port, odd_headers, len(odd_payload)) + b"\r\nMcp-Method: \xe9"
    answer = refusal(*exchange(port, head, odd_payload))
    mcp_check(result, "C_a_method_header_outside_ascii_is_32020",
              answer[:2] == (400, -32020), answer)

    # ----- D ---------------------------------------------------------
    head = post_head(port, base, len(payload)) + b"\r\nX-Note: one\r\n two"
    answer = refusal(*exchange(port, head, payload))
    mcp_check(result, "D_a_folded_header_is_400", answer == (400, -32600, False), answer)

    # ----- E ---------------------------------------------------------
    host = b"Host: 127.0.0.1:%d" % port
    answers = {
        "bad line": refusal(*exchange(port, b"GET /mcp HTTP/x.y")),
        "unknown verb": refusal(*exchange(port, b"BREW /mcp HTTP/1.1\r\n" + host)),
        "get": refusal(*exchange(port, b"GET /mcp HTTP/1.1\r\n" + host)),
        "other path": refusal(*exchange(
            port, post_head(port, base, len(payload)).replace(b"POST /mcp ", b"POST /x "),
            payload)),
    }
    head_status, _, head_body = exchange(port, b"HEAD /mcp HTTP/1.1\r\n" + host)
    answers["head"] = (head_status, len(head_body))
    mcp_check(result, "E_every_refusal_is_json",
              answers == {"bad line": (400, -32600, False),
                          "unknown verb": (501, -32600, False),
                          "get": (405, -32600, False),
                          "other path": (404, -32600, False),
                          "head": (405, 0)}, answers)

    # ----- F ---------------------------------------------------------
    init = mcp_post("http://127.0.0.1:%d/mcp" % port,
                    {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                     "params": {"protocolVersion": MCP_LEGACY_VERSION, "capabilities": {},
                                "clientInfo": {"name": "rig", "version": "0"}}},
                    {"Content-Type": "application/json", "Accept": "application/json"})
    session_id = {k.lower(): v for k, v in init["headers"].items()}["mcp-session-id"]
    get = b"GET /mcp HTTP/1.1\r\n" + host + b"\r\nMcp-Session-Id: " + session_id.encode()
    json_only = refusal(*exchange(port, get + b"\r\nAccept: application/json"))
    status, top, _ = exchange(port, get, first_only=True)
    opened = (status, "content-type: text/event-stream" in top)
    mcp_verb("http://127.0.0.1:%d/mcp" % port, "DELETE", {"Mcp-Session-Id": session_id})
    mcp_check(result, "F_a_session_get_that_cannot_read_the_stream_is_406",
              json_only == (406, -32600, False) and opened == (200, True),
              {"accept json": json_only, "no accept": opened})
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
