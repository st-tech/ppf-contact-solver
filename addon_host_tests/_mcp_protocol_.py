# File: addon_host_tests/_mcp_protocol_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Wire-level conformance gate for the add-on's MCP server.
#
# The transport is pure protocol: envelopes, headers, status codes and result
# shapes. None of that needs Blender, so it is gated here on a plain
# interpreter rather than in the Blender rig, where a protocol regression
# would only surface as a scenario that fails for an unrelated-looking
# reason.
#
# Both protocol eras are covered, because the server answers both from one
# endpoint and the whole point of the dual-era design is that neither client
# can break the other:
#   - 2026-07-28: stateless, per-request `_meta`, mirrored headers.
#   - 2025-11-25 and 2025-06-18: initialize handshake, which negotiates one of
#     the two, and a minted Mcp-Session-Id.

from __future__ import annotations

import base64
import http.client
import json
import socket
import threading
import time

import pytest

MODERN = "2026-07-28"
LEGACY = "2025-06-18"

# JSON-RPC codes this gate asserts on, spelled out so a renumbering in the
# implementation cannot quietly satisfy the test.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
HEADER_MISMATCH = -32020
UNSUPPORTED_PROTOCOL_VERSION = -32022


def _meta(version: str = MODERN) -> dict:
    return {
        "io.modelcontextprotocol/protocolVersion": version,
        "io.modelcontextprotocol/clientCapabilities": {},
        "io.modelcontextprotocol/clientInfo": {"name": "gate", "version": "1.0"},
    }


@pytest.fixture(scope="session")
def mcp_module(request):
    """``blender_addon.mcp.http_handler``, loaded from source.

    The handler modules underneath reach real Blender data and fail to import
    against the stub. ``integration.initialize_integrated_system`` already
    tolerates that, so the tool registry comes up empty; the tool-dispatch
    tests register their own handler rather than depending on the add-on's.
    """
    load_addon_module = request.getfixturevalue("load_addon_module_fn")
    module = load_addon_module("mcp.http_handler")
    # The test's own tools write nothing; a tool in no class is not run.
    undo_steps = load_addon_module("mcp.undo_steps")
    undo_steps.READS = undo_steps.READS | {
        "_gate_block", "_gate_debug_client", "_gate_echo", "_gate_float", "_gate_queued",
        "_gate_slow", "_gate_slow_broken",
    }
    return module


@pytest.fixture(scope="session")
def load_addon_module_fn():
    from conftest import load_addon_module  # noqa: PLC0415

    return load_addon_module


@pytest.fixture(scope="session")
def server(mcp_module, unsorted_tools):
    """A live endpoint, with the main-thread task pump standing in for Blender.

    Inside Blender a timer drains the task queue on the main thread, which is
    what makes a tool call return. Nothing drains it here, so the fixture runs
    the same drain function on a thread; without it every tool call would sit
    out its timeout.
    """
    from blender_addon.mcp.task_system import process_mcp_tasks  # noqa: PLC0415

    from blender_addon.mcp.listener import Listener  # noqa: PLC0415
    from blender_addon.mcp.tool_schemas import get_tools_list  # noqa: PLC0415

    httpd = mcp_module.MCPHTTPServer(("127.0.0.1", 0), Listener(get_tools_list()))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()

    pumping = True

    def pump():
        while pumping:
            process_mcp_tasks()
            time.sleep(0.005)

    pump_thread = threading.Thread(target=pump, daemon=True)
    pump_thread.start()

    yield httpd.server_address[1]

    pumping = False
    pump_thread.join(timeout=2.0)
    httpd.shutdown()
    httpd.server_close()


class Reply:
    def __init__(self, status: int, headers: dict, body: bytes):
        self.status = status
        self.headers = headers
        self.raw = body

    @property
    def json(self) -> dict:
        return json.loads(self.raw.decode("utf-8"))

    @property
    def result(self) -> dict:
        payload = self.json
        assert "error" not in payload, f"expected a result, got {payload['error']}"
        return payload["result"]

    @property
    def error(self) -> dict:
        payload = self.json
        assert "error" in payload, f"expected an error, got {payload.get('result')}"
        return payload["error"]


def _request(port: int, method: str, path: str, body, headers: dict) -> Reply:
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        payload = None
        if body is not None:
            payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        return Reply(response.status, dict(response.getheaders()), response.read())
    finally:
        conn.close()


def post_modern(port: int, message: dict, *, extra: dict | None = None) -> Reply:
    """POST *message* with the headers a conformant modern client sends."""
    params = message.setdefault("params", {})
    params.setdefault("_meta", _meta())
    version = params["_meta"].get("io.modelcontextprotocol/protocolVersion", MODERN)
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": version,
        "Mcp-Method": message["method"],
    }
    source = {"tools/call": "name", "resources/read": "uri", "prompts/get": "name"}
    key = source.get(message["method"])
    if key and isinstance(params.get(key), str):
        headers["Mcp-Name"] = params[key]
    headers.update(extra or {})
    headers = {k: v for k, v in headers.items() if v is not None}
    return _request(port, "POST", "/mcp", message, headers)


def post_raw(port: int, body, *, headers: dict | None = None) -> Reply:
    base = {"Content-Type": "application/json", "Accept": "application/json"}
    base.update(headers or {})
    return _request(port, "POST", "/mcp", body, base)


# ------------------------------------------------------------ modern era


def test_modern_request_needs_no_session(server):
    """A stateless client gets a result without any handshake."""
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert reply.status == 200
    assert "Mcp-Session-Id" not in reply.headers
    assert reply.result["resultType"] == "complete"


def test_modern_results_identify_the_server(server):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    info = reply.result["_meta"]["io.modelcontextprotocol/serverInfo"]
    assert info["name"] and info["version"]


def test_server_version_is_the_addon_release(server):
    """serverInfo.version is the add-on's release, not a number kept apart."""
    import tomllib
    from pathlib import Path

    manifest = Path(__file__).resolve().parent.parent / "blender_addon" / "blender_manifest.toml"
    with manifest.open("rb") as handle:
        release = tomllib.load(handle)["version"]
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    info = reply.result["_meta"]["io.modelcontextprotocol/serverInfo"]
    assert info["version"] == release


@pytest.mark.parametrize(
    ("method", "params", "scope"),
    [
        ("tools/list", {}, "private"),
        ("resources/list", {}, "private"),
        ("prompts/list", {}, "public"),
        ("resources/templates/list", {}, "public"),
        ("server/discover", {}, "private"),
    ],
)
def test_cacheable_results_carry_hints(server, method, params, scope):
    """Every operation on the cacheable list carries ttlMs and cacheScope."""
    reply = post_modern(
        server, {"jsonrpc": "2.0", "id": 1, "method": method, "params": dict(params)}
    )
    result = reply.result
    assert isinstance(result["ttlMs"], int) and result["ttlMs"] >= 0
    assert result["cacheScope"] == scope


@pytest.fixture(scope="session")
def echo_tool(mcp_module):
    """A real registered handler, so tool dispatch is exercised end to end.

    Registering through the decorator rather than writing into the registry
    is deliberate: ``get_handler_registry`` hands out a copy, so a test that
    mutated its return value would silently register nothing.
    """
    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    @mcp_handler
    def _gate_echo(value: int = 0):
        """Return the value it was given, for transport gating."""
        return {"echoed": value}

    return "_gate_echo"


@pytest.fixture(scope="session")
def float_tool(mcp_module):
    import struct  # noqa: PLC0415

    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    def f32(value):
        return struct.unpack("f", struct.pack("f", value))[0]

    @mcp_handler
    def _gate_float():
        """Return numbers read from float properties."""
        return {"gap": f32(0.3), "list": [f32(0.002), {"deep": f32(9.8)}],
                "double": 0.1, "whole": 2.0, "count": 7}

    return "_gate_float"


def test_a_tool_reply_shows_the_decimal_a_float_was_written_with(server, float_tool):
    reply = post_modern(server, {
        "jsonrpc": "2.0", "id": 1, "method": "tools/call",
        "params": {"name": "_gate_float", "arguments": {}}})
    structured = reply.result["structuredContent"]
    structured.pop("status")
    assert structured == {"gap": 0.3, "list": [0.002, {"deep": 9.8}],
                          "double": 0.1, "whole": 2.0, "count": 7}
    text = reply.result["content"][0]["text"]
    assert "0.30000001192092896" not in text and "0.3" in text
    assert "0.0020000000949949026" not in text and "9.8" in text


def test_tools_call_is_not_cacheable(server, echo_tool):
    """tools/call depends on live scene state, so it carries no cache hints."""
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "_gate_echo", "arguments": {"value": 7}},
        },
    )
    result = reply.result
    assert "ttlMs" not in result and "cacheScope" not in result
    assert result["resultType"] == "complete"
    # The same payload reaches the client parsed as well as rendered.
    assert result["structuredContent"]["echoed"] == 7
    assert not result.get("isError")


def test_discover_lists_every_served_version(server):
    reply = post_modern(
        server, {"jsonrpc": "2.0", "id": 1, "method": "server/discover"}
    )
    result = reply.result
    assert MODERN in result["supportedVersions"]
    assert LEGACY in result["supportedVersions"]
    assert set(result["capabilities"]) >= {"tools", "resources", "prompts"}


@pytest.fixture(scope="session")
def unsorted_tools(mcp_module):
    """Three handlers registered in an order that is not their sorted order.

    Under the stub the add-on's own registry comes up empty, so without these
    the ordering assertion would be comparing a one-element list against
    itself and could not fail for the behavior it names.
    """
    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    @mcp_handler
    def _gate_order_zulu():
        """Registered first, sorts last."""
        return {}

    @mcp_handler
    def _gate_order_alpha():
        """Registered second, sorts first."""
        return {}

    @mcp_handler
    def _gate_order_mike():
        """Registered third, sorts in the middle."""
        return {}

    return ["_gate_order_zulu", "_gate_order_alpha", "_gate_order_mike"]


def test_tools_list_order_is_deterministic(server, unsorted_tools):
    """The list comes back sorted, whatever order the handlers registered in.

    A client caches the tool list and feeds it to a model, so a stable order
    is what keeps a prompt cache warm across calls.
    """
    first = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    second = post_modern(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    names = [tool["name"] for tool in first.result["tools"]]
    assert names == [tool["name"] for tool in second.result["tools"]]
    assert names == sorted(names)
    # The three above registered in an order the sort has to undo, so the
    # assertion above is doing real work.
    positions = [names.index(n) for n in unsorted_tools]
    assert positions != sorted(positions), (
        "registration order already matched sorted order, so this test proves nothing"
    )


# ------------------------------------------------ per-request `_meta` rules


def test_missing_protocol_version_is_rejected(server):
    """A modern request without its declared version is refused by name."""
    reply = post_raw(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": {}}},
        headers={"MCP-Protocol-Version": MODERN, "Mcp-Method": "tools/list"},
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_missing_client_capabilities_is_rejected(server):
    meta = _meta()
    del meta["io.modelcontextprotocol/clientCapabilities"]
    reply = post_raw(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": meta},
        },
        headers={"MCP-Protocol-Version": MODERN, "Mcp-Method": "tools/list"},
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_unsupported_version_names_what_is_supported(server):
    reply = post_raw(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": _meta("1900-01-01")},
        },
        headers={"MCP-Protocol-Version": "1900-01-01", "Mcp-Method": "tools/list"},
    )
    assert reply.status == 400
    error = reply.error
    assert error["code"] == UNSUPPORTED_PROTOCOL_VERSION
    assert error["data"]["requested"] == "1900-01-01"
    assert MODERN in error["data"]["supported"]


# --------------------------------------------------------- header mirroring


def test_method_header_must_match_body(server):
    reply = post_modern(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        extra={"Mcp-Method": "prompts/list"},
    )
    assert reply.status == 400
    assert reply.error["code"] == HEADER_MISMATCH


def test_protocol_version_header_must_match_body(server):
    reply = post_modern(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
        extra={"MCP-Protocol-Version": LEGACY},
    )
    assert reply.status == 400
    assert reply.error["code"] == HEADER_MISMATCH


def test_missing_method_header_is_rejected(server):
    reply = post_raw(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": _meta()},
        },
        headers={"MCP-Protocol-Version": MODERN},
    )
    assert reply.status == 400
    assert reply.error["code"] == HEADER_MISMATCH


def test_name_header_required_for_resources_read(server):
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": "blender://scene/current", "_meta": _meta()},
        },
        extra={"Mcp-Name": None},
    )
    assert reply.status == 400
    assert reply.error["code"] == HEADER_MISMATCH


def test_name_header_accepts_the_base64_sentinel(server):
    """A name that cannot travel as ASCII arrives Base64-wrapped.

    The URI names no resource, so the request gets past the header check only
    to be refused as an unknown resource: that refusal, rather than a header
    mismatch, is what shows the wrapped name was accepted.
    """
    uri = "blender://scene/\u00e9"
    encoded = base64.b64encode(uri.encode()).decode()
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": uri, "_meta": _meta()},
        },
        extra={"Mcp-Name": f"=?base64?{encoded}?="},
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS
    assert uri in reply.error["message"]


# ------------------------------------------------------- envelope handling


def test_batch_arrays_are_refused(server):
    reply = post_raw(server, [{"jsonrpc": "2.0", "id": 1, "method": "tools/list"}])
    assert reply.status == 400
    assert reply.error["code"] == INVALID_REQUEST


def test_client_response_frames_are_refused(server):
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 1, "result": {}})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_REQUEST


def test_null_id_is_refused(server):
    reply = post_raw(server, {"jsonrpc": "2.0", "id": None, "method": "tools/list"})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_REQUEST


def test_parse_error_omits_the_id(server):
    reply = post_raw(server, b"{not json")
    assert reply.status == 400
    payload = reply.json
    assert payload["error"]["code"] == PARSE_ERROR
    assert "id" not in payload


def test_unknown_method_is_404_with_a_json_rpc_body(server):
    """The status and the body together say the endpoint is live."""
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "no/such/method"})
    assert reply.status == 404
    assert reply.error["code"] == METHOD_NOT_FOUND


def test_notification_is_accepted_with_no_body(server):
    reply = post_modern(server, {"jsonrpc": "2.0", "method": "tools/list"})
    assert reply.status == 202
    assert reply.raw == b""


def test_chunked_body_is_read(server):
    """A streamed body carries no Content-Length and must still be read."""
    message = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": _meta()},
        }
    ).encode()
    request = (
        b"POST /mcp HTTP/1.1\r\n"
        b"Host: 127.0.0.1\r\n"
        b"Content-Type: application/json\r\n"
        b"Accept: application/json\r\n"
        b"MCP-Protocol-Version: " + MODERN.encode() + b"\r\n"
        b"Mcp-Method: tools/list\r\n"
        b"Transfer-Encoding: chunked\r\n"
        b"Connection: close\r\n\r\n"
        + f"{len(message):x}".encode()
        + b"\r\n"
        + message
        + b"\r\n0\r\n\r\n"
    )
    with socket.create_connection(("127.0.0.1", server), timeout=10) as sock:
        sock.sendall(request)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    assert b"200 OK" in raw.split(b"\r\n", 1)[0]
    body = raw.split(b"\r\n\r\n", 1)[1]
    assert json.loads(body)["result"]["resultType"] == "complete"


# --------------------------------------------------------- retired verbs


def test_get_without_a_session_is_405(server):
    reply = _request(server, "GET", "/mcp", None, {"Accept": "text/event-stream"})
    assert reply.status == 405
    assert "POST" in reply.headers.get("Allow", "")


def test_delete_without_a_session_is_405(server):
    reply = _request(server, "DELETE", "/mcp", None, {})
    assert reply.status == 405
    assert "POST" in reply.headers.get("Allow", "")


def test_only_one_endpoint_path_is_served(server):
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert reply.status in (200, 400)  # /mcp is served
    other = _request(server, "POST", "/", b"{}", {"Content-Type": "application/json"})
    assert other.status == 404


# --------------------------------------------------------- pagination


@pytest.mark.parametrize("method", ["tools/list", "resources/list", "prompts/list"])
def test_cursor_is_refused_because_none_is_minted(server, method):
    """Serving page one for a cursor the server never issued repeats results."""
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": {"cursor": "whatever", "_meta": _meta()},
        },
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


@pytest.mark.parametrize("method", ["tools/list", "resources/list", "prompts/list"])
def test_single_page_lists_carry_no_next_cursor(server, method):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": method})
    assert "nextCursor" not in reply.result


# ------------------------------------------------------------- prompts


def test_prompts_capability_is_backed_by_an_implementation(server):
    """A declared capability must answer, never reply -32601 to its own list."""
    listed = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "prompts/list"})
    prompts = listed.result["prompts"]
    assert prompts, (
        "the prompts capability is advertised, so the list must not be empty"
    )
    for prompt in prompts:
        assert prompt["name"] and prompt["title"] and prompt["description"]


def test_prompts_get_renders_messages(server):
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "prompts/get",
            "params": {
                "name": "diagnose_failure",
                "arguments": {"symptom": "zero frames written"},
                "_meta": _meta(),
            },
        },
    )
    messages = reply.result["messages"]
    assert messages[0]["role"] == "user"
    assert "zero frames written" in messages[0]["content"]["text"]


def test_prompts_get_refuses_a_missing_required_argument(server):
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "prompts/get",
            "params": {"name": "diagnose_failure", "arguments": {}, "_meta": _meta()},
        },
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_prompts_get_refuses_an_unknown_name(server):
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "prompts/get",
            "params": {"name": "no_such_prompt", "_meta": _meta()},
        },
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


# ------------------------------------------------------------ resources


@pytest.mark.parametrize("uri", ["llm://index", "blender://scene/other"])
def test_unknown_resource_uri_is_invalid_params(server, uri):
    # The add-on ships no documentation, so a documentation URI names nothing.
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": uri, "_meta": _meta()},
        },
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_non_string_resource_uri_does_not_crash_the_connection(server):
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": {"uri": 42, "_meta": _meta()},
        },
        extra={"Mcp-Name": "42"},
    )
    assert reply.status == 400
    assert reply.error["code"] in (INVALID_PARAMS, HEADER_MISMATCH)


# ---------------------------------------------------------------- tools


def test_unknown_tool_is_a_protocol_error_not_an_iserror_result(server):
    """Failing to FIND a tool is a protocol error; a tool that RAN and failed is not."""
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "no_such_tool", "arguments": {}, "_meta": _meta()},
        },
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_every_tool_carries_a_title(server):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    for tool in reply.result["tools"]:
        assert tool.get("title"), f"{tool['name']} has no title"


# ------------------------------------------------------------ legacy era


def _initialize(port: int) -> tuple[Reply, str]:
    reply = post_raw(
        port,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": LEGACY,
                "capabilities": {},
                "clientInfo": {"name": "gate", "version": "1.0"},
            },
        },
    )
    return reply, reply.headers.get("Mcp-Session-Id", "")


def test_legacy_handshake_still_mints_a_session(server):
    reply, session_id = _initialize(server)
    assert reply.status == 200
    assert session_id
    assert reply.result["protocolVersion"] == LEGACY


def test_legacy_results_carry_no_modern_fields(server):
    """A 2025-06-18 client validates against a schema without these fields."""
    _, session_id = _initialize(server)
    reply = post_raw(
        server,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        headers={"Mcp-Session-Id": session_id},
    )
    result = reply.result
    assert "resultType" not in result
    assert "ttlMs" not in result
    assert "cacheScope" not in result


def test_legacy_request_without_a_session_is_refused(server):
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert reply.error["code"] == INVALID_REQUEST


def test_legacy_session_keeps_its_delete(server):
    _, session_id = _initialize(server)
    reply = _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id})
    assert reply.status == 204


def test_discover_answers_without_a_session_in_either_era(server):
    """A client calls discover before it knows what the server speaks."""
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 1, "method": "server/discover"})
    assert reply.status == 200
    assert MODERN in reply.result["supportedVersions"]


def _ping(port: int, session_id: str) -> Reply:
    return post_raw(port, {"jsonrpc": "2.0", "id": 9, "method": "ping"},
                    headers={"Mcp-Session-Id": session_id})


def _legacy_call(port: int, session_id: str, request_id, tool: str, arguments: dict,
                 into: list) -> threading.Thread:
    def call():
        into.append(post_raw(
            port,
            {"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
             "params": {"name": tool, "arguments": arguments}},
            headers={"Mcp-Session-Id": session_id}))

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    return thread


def _wait_for(condition, what: str, seconds: float = 5.0) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(0.01)


def test_session_table_is_bounded_and_spares_busy_sessions(server, slow_tool, monkeypatch):
    """Sessions a client never DELETEs do not pile up for good.

    Past the cap a new session ends the least recently used IDLE one, whose
    next request is then answered 404 like any ended session. One with a call
    in flight or an event stream open is never ended that way: when every
    session is busy the new one is refused instead.
    """
    import collections  # noqa: PLC0415

    from blender_addon.mcp import sessions  # noqa: PLC0415

    monkeypatch.setattr(sessions, "_sessions", collections.OrderedDict())
    monkeypatch.setattr(sessions, "_MAX_SESSIONS", 3, raising=False)
    a, b, c = (_initialize(server)[1] for _ in range(3))
    assert _ping(server, a).status == 200          # b is now the least recent
    calls: list = []
    call_b = _legacy_call(server, b, 1, slow_tool, {"seconds": 3.0}, calls)
    _wait_for(lambda: sessions._sessions[b]._in_flight, "b's call in flight")

    d_reply, d = _initialize(server)
    assert d_reply.status == 200
    assert len(sessions._sessions) == 3, "the table grew past its cap"
    assert _ping(server, c).status == 404, "the idle least-recent session was kept"
    for live in (b, a, d):
        assert _ping(server, live).status == 200, "a busy or recent session was ended"

    # An event stream on a: a is busy too, so the next session ends d.
    stream = socket.create_connection(("127.0.0.1", server), timeout=10)
    stream.sendall((f"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:{server}\r\n"
                    f"Accept: text/event-stream\r\nMcp-Session-Id: {a}\r\n\r\n").encode())
    assert b" 200 " in stream.recv(64).split(b"\r\n", 1)[0]
    _wait_for(lambda: sessions._sessions[a]._streams, "a's stream counted")
    e_reply, e = _initialize(server)
    assert e_reply.status == 200
    assert _ping(server, d).status == 404
    assert _ping(server, a).status == 200, "a session with a stream open was ended"

    # Every session busy: the new one is refused, nothing is ended.
    call_e = _legacy_call(server, e, 1, slow_tool, {"seconds": 0.2}, calls)
    _wait_for(lambda: sessions._sessions[e]._in_flight, "e's call in flight")
    refused, _ = _initialize(server)
    assert refused.status == 503 and "Too many open sessions" in refused.raw.decode()
    assert set(sessions._sessions) == {a, b, e}

    call_b.join(10)
    call_e.join(10)
    assert sorted(r.status for r in calls) == [200, 200]
    assert _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": a}).status == 204
    stream.close()


def test_a_request_on_a_session_evicted_after_its_lookup_is_404(mcp_module):
    """The lookup and the registration are two steps; an eviction between
    them must not leave a call in flight on a session nobody can reach."""
    from blender_addon.mcp import sessions  # noqa: PLC0415
    from blender_addon.mcp.listener import Listener  # noqa: PLC0415

    session = sessions.create_session(LEGACY, Listener([]))
    try:
        assert session._evict_if_idle()
        with pytest.raises(Exception) as refused:
            session.begin_request(1)
        assert refused.value.http_status == 404
        assert not session.open_stream()
        assert not session._in_flight
    finally:
        sessions.delete_session(session.id)


def test_a_call_past_its_time_bound_is_cancelled_and_frees_its_id(
    server, slow_tool, mcp_module, monkeypatch
):
    """The 900 s ceiling answers an error result, drops the call's result, and
    releases its request id, so the client can reuse it at once."""
    from blender_addon.mcp import task_system  # noqa: PLC0415

    monkeypatch.setattr(mcp_module, "_TOOL_CALL_MAX_SECONDS", 0.3)
    _, session_id = _initialize(server)
    replies: list = []
    _legacy_call(server, session_id, 5, slow_tool, {"seconds": 1.0}, replies).join(10)
    content = replies[0].result["structuredContent"]
    assert "did not finish within" in content["message"], content
    assert replies[0].result.get("isError") is True
    # The handler is still running; its result is to be dropped, not kept.
    _wait_for(lambda: not task_system._mcp_running, "the abandoned call to end")
    assert not task_system._mcp_results and not task_system._cancelled_tasks
    monkeypatch.setattr(mcp_module, "_TOOL_CALL_MAX_SECONDS", 900.0)
    _legacy_call(server, session_id, 5, slow_tool, {"seconds": 0.0}, replies).join(10)
    assert replies[1].result["structuredContent"]["slept"] == 0.0, "the id stayed in flight"


# ------------------------------------------------- slow tool calls


@pytest.fixture(scope="session")
def slow_tool(mcp_module):
    """A handler slower than the inline window, to exercise the stream path."""
    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    @mcp_handler
    def _gate_slow(seconds: float = 2.5):
        """Sleep, so the transport has to answer a call it cannot bound."""
        time.sleep(seconds)
        return {"slept": seconds}

    return "_gate_slow"


def _read_sse_events(port, message, headers, *, limit_seconds=30.0):
    """Collect SSE payloads from a streamed POST until the response arrives."""
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=limit_seconds)
    conn.request("POST", "/mcp", body=json.dumps(message).encode(), headers=headers)
    response = conn.getresponse()
    content_type = response.getheader("Content-Type", "")
    events = []
    buffer = ""
    deadline = time.monotonic() + limit_seconds
    while time.monotonic() < deadline:
        chunk = response.read(1)
        if not chunk:
            break
        buffer += chunk.decode("utf-8", "replace")
        while "\n\n" in buffer:
            block, buffer = buffer.split("\n\n", 1)
            for line in block.splitlines():
                if line.startswith("data: "):
                    events.append(json.loads(line[6:]))
        if events and "result" in events[-1]:
            break
    conn.close()
    return content_type, events


def test_slow_tool_streams_instead_of_reporting_failure(server, slow_tool):
    """A call slower than the inline window is still a successful call."""
    message = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "_gate_slow",
            "arguments": {"seconds": 2.0},
            "_meta": _meta(),
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": MODERN,
        "Mcp-Method": "tools/call",
        "Mcp-Name": "_gate_slow",
    }
    content_type, events = _read_sse_events(server, message, headers)
    assert "text/event-stream" in content_type
    final = events[-1]
    assert "result" in final, f"no response arrived: {events}"
    assert not final["result"].get("isError")
    assert final["result"]["structuredContent"]["slept"] == 2.0


def test_slow_tool_emits_progress_when_a_token_is_supplied(server, slow_tool):
    """notifications/progress flows on the response stream of its own request."""
    meta = _meta()
    meta["progressToken"] = "tok-1"
    message = {
        "jsonrpc": "2.0",
        "id": 2,
        "method": "tools/call",
        "params": {
            "name": "_gate_slow",
            "arguments": {"seconds": 5.0},
            "_meta": meta,
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": MODERN,
        "Mcp-Method": "tools/call",
        "Mcp-Name": "_gate_slow",
    }
    _, events = _read_sse_events(server, message, headers)
    progress = [e for e in events if e.get("method") == "notifications/progress"]
    assert progress, f"expected progress notifications, got {events}"
    assert progress[0]["params"]["progressToken"] == "tok-1"
    assert events[-1]["result"]["structuredContent"]["slept"] == 5.0


def test_fast_tool_still_answers_with_plain_json(server, echo_tool):
    """The stream is for calls that need it; a quick call stays simple."""
    reply = post_modern(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "_gate_echo", "arguments": {"value": 1}},
        },
    )
    assert "application/json" in reply.headers.get("Content-Type", "")
    assert reply.result["structuredContent"]["echoed"] == 1


def test_slow_tool_without_sse_still_returns_valid_json(server, slow_tool):
    """A client that will not read a stream must still get a parseable response.

    The wait for a slow handler must not write anything to the socket on this
    path: no response headers have been sent yet, so a keep-alive comment
    would arrive ahead of the status line and corrupt the response.
    """
    reply = _request(
        server,
        "POST",
        "/mcp",
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "_gate_slow",
                "arguments": {"seconds": 4.0},
                "_meta": _meta(),
            },
        },
        {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "MCP-Protocol-Version": MODERN,
            "Mcp-Method": "tools/call",
            "Mcp-Name": "_gate_slow",
        },
    )
    assert reply.status == 200, f"status {reply.status}, raw={reply.raw[:200]!r}"
    assert not reply.raw.startswith(b":"), (
        f"response begins with an SSE comment: {reply.raw[:80]!r}"
    )
    assert reply.result["structuredContent"]["slept"] == 4.0


def test_cancelling_a_queued_task_records_nothing(mcp_module):
    """A task that never runs leaves no bookkeeping behind.

    Cancellation is recorded so a task already in flight cannot store a result
    for a reader that has gone. A task still on the queue is simply removed,
    so there is no later result to suppress; remembering it anyway would grow
    the map by one entry for every cancelled call, for the life of the process.
    """
    from blender_addon.mcp import task_system as ts  # noqa: PLC0415

    before = len(ts._cancelled_tasks)
    task_id = ts.post_mcp_task("_gate_echo", {"value": 1})
    ts.cancel_mcp_task(task_id)
    assert len(ts._cancelled_tasks) == before, (
        "a queued-then-cancelled task should leave no cancellation entry"
    )
    # And it must not run when the queue is next drained.
    ts.process_mcp_tasks()
    found, _ = ts.try_get_mcp_result(task_id)
    assert not found, "a cancelled task must not produce a result"


def test_a_call_stop_refused_from_the_queue_reads_as_the_stopped_error(mcp_module):
    """A call queued at Stop is refused with the error a call arriving after
    Stop gets, once, and never with a tool result: isError says the tool ran."""
    from blender_addon.mcp import task_system as ts  # noqa: PLC0415
    from blender_addon.mcp.listener import STOPPED_MESSAGE, stopped_error  # noqa: PLC0415
    from blender_addon.mcp.protocol import ProtocolError  # noqa: PLC0415

    task_id = ts.post_mcp_task("_gate_echo", {"value": 1})
    ts.refuse_queued_tasks()
    with pytest.raises(ProtocolError) as refused:
        ts.try_get_mcp_result(task_id)
    late = stopped_error()
    assert (refused.value.code, refused.value.message, refused.value.http_status) == (
        late.code, late.message, late.http_status) == (-32603, STOPPED_MESSAGE, 503)
    assert ts.try_get_mcp_result(task_id) == (False, None), "the refusal was read twice"
    ts.process_mcp_tasks()
    assert ts.try_get_mcp_result(task_id) == (False, None), "a refused call ran"


@pytest.fixture(scope="session")
def slow_unserializable_tool(mcp_module):
    """A handler that outruns the inline window and then cannot be encoded."""
    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    @mcp_handler
    def _gate_slow_broken(seconds: float = 1.6):
        """Sleep, then return something json cannot encode."""
        time.sleep(seconds)
        return {"obj": object()}

    return "_gate_slow_broken"


def test_failure_after_the_stream_opens_stays_on_the_stream(
    server, slow_unserializable_tool
):
    """A committed response stream must not carry a second HTTP response.

    Once the status line says text/event-stream the socket is SSE framed. A
    failure discovered afterwards has to be written as an event; sending a
    fresh status line would splice a whole HTTP response into the body the
    client is already parsing as events.
    """
    message = {
        "jsonrpc": "2.0",
        "id": 7,
        "method": "tools/call",
        "params": {
            "name": "_gate_slow_broken",
            "arguments": {"seconds": 1.6},
            "_meta": _meta(),
        },
    }
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": MODERN,
        "Mcp-Method": "tools/call",
        "Mcp-Name": "_gate_slow_broken",
    }
    content_type, events = _read_sse_events(server, message, headers)
    assert "text/event-stream" in content_type
    assert events, "the failure produced no event at all"
    final = events[-1]
    assert "error" in final, f"expected a JSON-RPC error event, got {final}"
    assert final["id"] == 7


def test_discover_without_meta_is_still_a_modern_result(server):
    """server/discover exists only in 2026-07-28, so its result is always typed.

    A client calls it precisely when it does not yet know what to send, so it
    may arrive with no _meta at all. Answering that with the required fields
    stripped out would produce a shape no revision defines.
    """
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 1, "method": "server/discover"})
    result = reply.result
    assert result["resultType"] == "complete"
    assert isinstance(result["ttlMs"], int)
    assert result["cacheScope"] in ("public", "private")


def test_stateless_request_may_not_declare_a_legacy_version(server):
    """`_meta` does not exist in 2025-06-18, so declaring it there is incoherent.

    Serving it statelessly would hand a client validating against the legacy
    schema the very fields that schema does not define.
    """
    reply = post_raw(
        server,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {"_meta": _meta(LEGACY)},
        },
        headers={"MCP-Protocol-Version": LEGACY, "Mcp-Method": "tools/list"},
    )
    assert reply.status == 400
    error = reply.error
    assert error["code"] == UNSUPPORTED_PROTOCOL_VERSION
    # The retry this invites must be one that can actually succeed.
    assert error["data"]["supported"] == [MODERN]
    assert LEGACY not in error["data"]["supported"]


def test_envelope_error_echoes_the_request_id(server):
    """A malformed envelope is still answered against the id the client sent."""
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 4242, "method": "tools/list",
                              "result": {}})
    assert reply.status == 400
    payload = reply.json
    assert payload["error"]["code"] == INVALID_REQUEST
    assert payload.get("id") == 4242


def test_boolean_request_id_is_refused(server):
    """bool is a subclass of int, so it slips past a plain number check."""
    reply = post_raw(server, {"jsonrpc": "2.0", "id": True, "method": "tools/list"})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_REQUEST


# =====================================================================
# Conformance to the released revisions as they stand upstream: the
# initialize era brought up to 2025-11-25, its session and status rules,
# subscriptions/listen, notifications, Host checks, and a schema pass over
# real responses in every era the server answers.
# =====================================================================

LEGACY_NEWEST = "2025-11-25"
LEGACY_VERSIONS = (LEGACY_NEWEST, LEGACY)
LEGACY_RESOURCE_NOT_FOUND = -32002


def _initialize_as(port: int, version) -> tuple[Reply, str]:
    params = {"capabilities": {}, "clientInfo": {"name": "gate", "version": "1.0"}}
    if version is not None:
        params["protocolVersion"] = version
    reply = post_raw(
        port, {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params}
    )
    return reply, reply.headers.get("Mcp-Session-Id", "")


def post_legacy(port: int, message: dict, session_id: str, *, version=None,
                accept="application/json, text/event-stream") -> Reply:
    headers = {"Content-Type": "application/json", "Accept": accept,
               "Mcp-Session-Id": session_id}
    if version is not None:
        headers["MCP-Protocol-Version"] = version
    return _request(port, "POST", "/mcp", message, headers)


@pytest.mark.parametrize(
    ("requested", "answered"),
    [
        ("2025-11-25", "2025-11-25"),
        ("2025-06-18", "2025-06-18"),
        # Not served in this era: answered with the newest version that is,
        # which is what negotiation in the initialize revisions requires.
        ("2025-03-26", "2025-11-25"),
        ("1900-01-01", "2025-11-25"),
    ],
)
def test_initialize_negotiates_the_legacy_version(server, requested, answered):
    reply, session_id = _initialize_as(server, requested)
    assert reply.status == 200
    assert session_id
    assert reply.result["protocolVersion"] == answered


def test_initialize_result_carries_the_instructions(server):
    """Both initialize revisions define `instructions`; discover is not the only way."""
    reply, _ = _initialize_as(server, LEGACY_NEWEST)
    discovered = post_raw(server, {"jsonrpc": "2.0", "id": 2, "method": "server/discover"})
    assert reply.result["instructions"] == discovered.result["instructions"]


def test_malformed_initialize_mints_no_session(server):
    """A handshake without the client's version cannot negotiate anything."""
    reply, session_id = _initialize_as(server, None)
    assert reply.error["code"] == INVALID_PARAMS
    assert not session_id


def test_legacy_ping_answers_an_empty_result(server):
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    reply = post_legacy(server, {"jsonrpc": "2.0", "id": 2, "method": "ping"}, session_id)
    assert reply.status == 200
    assert reply.result == {}


def test_ping_is_an_unknown_method_in_the_modern_era(server):
    """2026-07-28 removed ping, so a stateless request for it is method-not-found."""
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "ping"})
    assert reply.status == 404
    assert reply.error["code"] == METHOD_NOT_FOUND


@pytest.mark.parametrize("version", LEGACY_VERSIONS)
def test_legacy_unknown_resource_is_32002(server, version):
    """The initialize revisions define -32002; only 2026-07-28 retired it."""
    _, session_id = _initialize_as(server, version)
    reply = post_legacy(
        server,
        {"jsonrpc": "2.0", "id": 2, "method": "resources/read",
         "params": {"uri": "blender://scene/other"}},
        session_id,
    )
    error = reply.error
    assert error["code"] == LEGACY_RESOURCE_NOT_FOUND
    assert error["data"]["uri"] == "blender://scene/other"


def test_modern_unknown_resource_names_its_uri(server):
    reply = post_modern(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "resources/read",
         "params": {"uri": "blender://scene/other", "_meta": _meta()}},
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS
    assert reply.error["data"]["uri"] == "blender://scene/other"


@pytest.mark.parametrize(
    ("message", "code"),
    [
        ({"jsonrpc": "2.0", "id": 2, "method": "no/such/method"}, METHOD_NOT_FOUND),
        ({"jsonrpc": "2.0", "id": 2, "method": "tools/call",
          "params": {"name": "no_such_tool", "arguments": {}}}, INVALID_PARAMS),
        ({"jsonrpc": "2.0", "id": 2, "method": "prompts/get",
          "params": {"name": "no_such_prompt"}}, INVALID_PARAMS),
        # subscriptions/listen exists only in 2026-07-28.
        ({"jsonrpc": "2.0", "id": 2, "method": "subscriptions/listen",
          "params": {"notifications": {}}}, METHOD_NOT_FOUND),
    ],
)
def test_legacy_method_errors_travel_with_200(server, message, code):
    """The initialize era fixes no status for a method's own error.

    Its clients read any non-2xx answer as the transport failing, so a
    JSON-RPC error answering a well-formed request on a session goes out with
    200, and the client sees the error rather than a broken connection.
    """
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    reply = post_legacy(server, message, session_id)
    assert reply.status == 200
    assert reply.error["code"] == code


def test_legacy_missing_session_is_400(server):
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_REQUEST
    assert "Mcp-Session-Id" in reply.error["message"]


def test_ended_session_is_404_on_every_verb(server):
    """A request naming a session that has ended is 404, which tells the client to re-initialize."""
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    assert _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id}).status == 204
    reply = post_legacy(server, {"jsonrpc": "2.0", "id": 3, "method": "tools/list"}, session_id)
    assert reply.status == 404
    assert reply.error["code"] == INVALID_REQUEST
    get = _request(server, "GET", "/mcp", None,
                   {"Accept": "text/event-stream", "Mcp-Session-Id": session_id})
    assert get.status == 404
    again = _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id})
    assert again.status == 404
    note = post_legacy(server, {"jsonrpc": "2.0", "method": "notifications/initialized"},
                       session_id)
    assert note.status == 404


def test_reinitialize_after_404_opens_a_new_session(server):
    _, old = _initialize_as(server, LEGACY_NEWEST)
    _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": old})
    reply, new = _initialize_as(server, LEGACY_NEWEST)
    assert reply.status == 200 and new and new != old


@pytest.mark.parametrize(("header", "status"), [
    ("2025-11-25", 200),
    # Supported, though not the negotiated one: served under the session's.
    ("2025-06-18", 200),
    ("2025-03-26", 400),
    ("not-a-version", 400),
])
def test_legacy_version_header_must_name_a_served_version(server, header, status):
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    reply = post_legacy(
        server, {"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, session_id,
        version=header,
    )
    assert reply.status == status
    if status == 400:
        assert reply.error["code"] == INVALID_REQUEST
        assert reply.error["data"]["requested"] == header


def test_modern_notification_needs_no_request_meta(server):
    """A notification's `_meta` has no protocol version, so none is demanded of it.

    This is the official CancelledNotification example, sent the way a
    2026-07-28 client sends any POST.
    """
    reply = _request(
        server, "POST", "/mcp",
        {"jsonrpc": "2.0", "method": "notifications/cancelled",
         "params": {"requestId": "123", "reason": "User requested cancellation"}},
        {"Content-Type": "application/json",
         "Accept": "application/json, text/event-stream",
         "MCP-Protocol-Version": MODERN, "Mcp-Method": "notifications/cancelled"},
    )
    assert reply.status == 202
    assert reply.raw == b""


@pytest.mark.parametrize("params", [
    {"inputResponses": "not-an-object"},
    {"requestState": 5},
])
def test_input_response_members_are_type_checked(server, echo_tool, params):
    body = {"name": "_gate_echo", "arguments": {"value": 1}}
    body.update(params)
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": body})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_well_typed_input_responses_are_ignored(server, echo_tool):
    """This server never asks for input, so a retry's answers change nothing."""
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "_gate_echo",
                                            "arguments": {"value": 4},
                                            "inputResponses": {}, "requestState": "x"}})
    assert reply.result["structuredContent"]["echoed"] == 4


# ---------------------------------------------------------- Host and Origin


@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE", "OPTIONS"])
def test_foreign_host_is_refused(server, verb):
    """A DNS-rebinding page names its own domain in Host, even on a same-origin GET."""
    body = {"jsonrpc": "2.0", "id": 1, "method": "server/discover"} if verb == "POST" else None
    reply = _request(server, verb, "/mcp", body,
                     {"Host": f"rebind.example:{server}", "Content-Type": "application/json"})
    assert reply.status == 403
    payload = reply.json
    assert payload["error"]["code"] == INVALID_REQUEST
    assert "id" not in payload


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_loopback_hosts_are_served(server, host):
    reply = _request(server, "POST", "/mcp",
                     {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
                     {"Host": f"{host}:{server}", "Content-Type": "application/json"})
    assert reply.status == 200


def test_foreign_origin_is_refused_with_a_json_rpc_body(server):
    reply = _request(server, "POST", "/mcp",
                     {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
                     {"Origin": "https://rebind.example", "Content-Type": "application/json"})
    assert reply.status == 403
    payload = reply.json
    assert "Origin" in payload["error"]["message"]
    assert "id" not in payload


# ------------------------------------------------------ subscriptions/listen


def _open_listen(port: int, request_id, params, *, accept="application/json, text/event-stream"):
    message = {"jsonrpc": "2.0", "id": request_id, "method": "subscriptions/listen",
               "params": dict(params, _meta=_meta())}
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    conn.request("POST", "/mcp", body=json.dumps(message).encode(), headers={
        "Content-Type": "application/json", "Accept": accept,
        "MCP-Protocol-Version": MODERN, "Mcp-Method": "subscriptions/listen"})
    return conn, conn.getresponse()


def _next_event(response) -> dict:
    """Read one SSE data event, skipping comment lines."""
    buffer = b""
    while True:
        line = response.fp.readline()
        if not line:
            raise AssertionError(f"stream ended; partial event {buffer!r}")
        if line in (b"\n", b"\r\n"):
            if buffer:
                return json.loads(buffer)
            continue
        if line.startswith(b"data: "):
            buffer += line[6:].rstrip(b"\r\n")


def test_listen_acknowledges_first_then_ends_gracefully(server, mcp_module):
    from blender_addon.mcp.subscriptions import end_all_subscriptions  # noqa: PLC0415

    conn, response = _open_listen(
        server, "listen-1",
        {"notifications": {"toolsListChanged": True,
                           "resourceSubscriptions": ["blender://scene/current"]}})
    try:
        assert response.status == 200
        assert "text/event-stream" in response.getheader("Content-Type", "")
        ack = _next_event(response)
        assert ack["method"] == "notifications/subscriptions/acknowledged"
        assert ack["params"]["_meta"]["io.modelcontextprotocol/subscriptionId"] == "listen-1"
        # Nothing requested is honored: every list is fixed, no resource is
        # watched, which the capabilities already say.
        assert ack["params"]["notifications"] == {}
        end_all_subscriptions()
        closed = _next_event(response)
        assert closed["id"] == "listen-1"
        assert closed["result"]["resultType"] == "complete"
        assert closed["result"]["_meta"]["io.modelcontextprotocol/subscriptionId"] == "listen-1"
    finally:
        conn.close()


@pytest.mark.parametrize("params", [
    {},
    {"notifications": []},
    {"notifications": {"toolsListChanged": "yes"}},
    {"notifications": {"resourceSubscriptions": "blender://scene/current"}},
])
def test_listen_refuses_a_malformed_filter(server, params):
    conn, response = _open_listen(server, 9, params)
    try:
        assert response.status == 400
        assert json.loads(response.read())["error"]["code"] == INVALID_PARAMS
    finally:
        conn.close()


def test_listen_needs_a_client_that_reads_streams(server):
    conn, response = _open_listen(server, 9, {"notifications": {}}, accept="application/json")
    try:
        assert response.status == 406
    finally:
        conn.close()


# ------------------------------------------------- cancellation, by era


_GATE_RELEASE = threading.Event()


@pytest.fixture(scope="session")
def blocking_tool(mcp_module):
    """A handler that holds the main-thread pump until the test releases it."""
    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    @mcp_handler
    def _gate_block():
        """Wait for the test to release it, for cancellation gating."""
        _GATE_RELEASE.wait(timeout=10.0)
        return {"released": True}

    return "_gate_block"


def _tool_call_headers(name: str, *, legacy_session=None, accept="application/json, text/event-stream"):
    headers = {"Content-Type": "application/json", "Accept": accept}
    if legacy_session is None:
        headers.update({"MCP-Protocol-Version": MODERN, "Mcp-Method": "tools/call",
                        "Mcp-Name": name})
    else:
        headers["Mcp-Session-Id"] = legacy_session
    return headers


def _call_block(port, request_id, headers, *, meta):
    params = {"name": "_gate_block", "arguments": {}}
    if meta:
        params["_meta"] = _meta()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=15)
    conn.request("POST", "/mcp", body=json.dumps(
        {"jsonrpc": "2.0", "id": request_id, "method": "tools/call", "params": params}
    ).encode(), headers=headers)
    return conn


def test_legacy_cancelled_notification_ends_the_call_with_no_response(server, blocking_tool):
    """On a session, notifications/cancelled is the cancellation, and the call gets no answer."""
    _GATE_RELEASE.clear()
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    conn = _call_block(server, 77, _tool_call_headers("_gate_block", legacy_session=session_id),
                       meta=False)
    try:
        response = conn.getresponse()  # the stream opens after the inline window
        assert "text/event-stream" in response.getheader("Content-Type", "")
        accepted = post_legacy(
            server, {"jsonrpc": "2.0", "method": "notifications/cancelled",
                     "params": {"requestId": 77, "reason": "gate"}}, session_id)
        assert accepted.status == 202
        started = time.monotonic()
        remainder = response.read()
        assert time.monotonic() - started < 5.0, "the stream outlived its cancellation"
        assert b'"result"' not in remainder and b'"error"' not in remainder
    finally:
        _GATE_RELEASE.set()
        conn.close()


def test_legacy_cancel_before_any_response_sends_none(server, blocking_tool):
    """A client that reads no stream is still answered with nothing once it cancels."""
    _GATE_RELEASE.clear()
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    conn = _call_block(server, 78, _tool_call_headers("_gate_block", legacy_session=session_id,
                                                      accept="application/json"), meta=False)
    try:
        time.sleep(1.3)  # past the inline window, so the server is waiting on the call
        post_legacy(server, {"jsonrpc": "2.0", "method": "notifications/cancelled",
                             "params": {"requestId": 78}}, session_id)
        with pytest.raises((http.client.RemoteDisconnected, ConnectionError)):
            conn.getresponse()
    finally:
        _GATE_RELEASE.set()
        conn.close()


def test_cancelling_a_finished_or_unknown_request_is_ignored(server):
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    for target in (12345, "never-sent", {"not": "an id"}):
        reply = post_legacy(server, {"jsonrpc": "2.0", "method": "notifications/cancelled",
                                     "params": {"requestId": target}}, session_id)
        assert reply.status == 202


def _wait_for_result_entry(ts, task_id, seconds):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        with ts._mcp_lock:
            if task_id in ts._mcp_results:
                return True
        time.sleep(0.05)
    return False


@pytest.mark.parametrize("era", ["modern", "legacy"])
def test_a_dropped_stream_cancels_only_in_the_modern_era(server, blocking_tool, mcp_module,
                                                          monkeypatch, era):
    """2026-07-28: a closed stream IS the cancellation. 2025-x: it SHOULD NOT be one.

    The running task is marked cancelled in the one era and orphaned, which
    leaves it to run, in the other. Neither keeps a result for the reader that
    has gone. A call still queued tells the eras apart by whether it runs,
    which test_a_queued_call_of_a_dropped_client holds.
    """
    from blender_addon.mcp import task_system as ts  # noqa: PLC0415

    # Write the keep-alive comments often, so the drop is noticed in a moment.
    monkeypatch.setattr(mcp_module, "_TOOL_CALL_PROGRESS_SECONDS", 0.1)
    _GATE_RELEASE.clear()
    if era == "legacy":
        _, session_id = _initialize_as(server, LEGACY_NEWEST)
        headers = _tool_call_headers("_gate_block", legacy_session=session_id)
    else:
        headers = _tool_call_headers("_gate_block")
    with ts._mcp_lock:
        task_id = f"mcp_task_{ts._mcp_task_id_counter + 1}"
    conn = _call_block(server, 5, headers, meta=(era == "modern"))
    try:
        response = conn.getresponse()
        assert "text/event-stream" in response.getheader("Content-Type", "")
    finally:
        # The response holds its own reference to the socket, so both must
        # close before the connection is really gone.
        response.close()
        conn.close()
    time.sleep(1.5)  # long past the second failed keep-alive write
    with ts._mcp_lock:
        recorded = task_id in ts._cancelled_tasks
        orphaned = task_id in ts._orphaned_tasks
    _GATE_RELEASE.set()
    assert recorded == (era == "modern"), (
        f"{era}: cancellation recorded={recorded}; only 2026-07-28 cancels on a drop"
    )
    assert orphaned == (era == "legacy"), (
        f"{era}: orphaned={orphaned}; a dropped stream must cancel only in 2026-07-28"
    )
    assert not _wait_for_result_entry(ts, task_id, 1.0), (
        f"{era}: a result was kept for a reader that has gone"
    )


@pytest.mark.parametrize("era", ["modern", "legacy"])
def test_a_queued_call_of_a_dropped_client(server, blocking_tool, era):
    """A call dropped while it waits behind another never runs in 2026-07-28,
    and still runs on a session, which does not read a drop as a cancellation."""
    from blender_addon.mcp.decorators import mcp_handler  # noqa: PLC0415

    ran = threading.Event()

    @mcp_handler
    def _gate_queued():
        """Record that it ran."""
        ran.set()
        return {}

    _GATE_RELEASE.clear()
    first = _call_block(server, 90, _tool_call_headers("_gate_block"), meta=True)
    try:
        time.sleep(0.3)  # the first call holds the pump
        if era == "legacy":
            _, session_id = _initialize_as(server, LEGACY_NEWEST)
            headers = _tool_call_headers("_gate_queued", legacy_session=session_id,
                                         accept="application/json")
            payload = {"name": "_gate_queued", "arguments": {}}
        else:
            headers = _tool_call_headers("_gate_queued", accept="application/json")
            payload = {"name": "_gate_queued", "arguments": {}, "_meta": _meta()}
        conn = http.client.HTTPConnection("127.0.0.1", server, timeout=10)
        conn.request("POST", "/mcp", json.dumps(
            {"jsonrpc": "2.0", "id": 91, "method": "tools/call", "params": payload}), headers)
        time.sleep(0.3)
        conn.close()
        time.sleep(0.5)
    finally:
        _GATE_RELEASE.set()
        first.close()
    assert ran.wait(2.0) == (era == "legacy"), f"{era}: ran={ran.is_set()}"


# ------------------------------------------- schema conformance, every era
#
# The official schema.json of each revision validates what the server really
# sends. The schemas are upstream's (modelcontextprotocol/modelcontextprotocol,
# under schema/<version>/), vendored unchanged in addon_host_tests/mcp_spec;
# MCP_SPEC_ROOTS (os.pathsep separated checkouts) replaces that copy. Without
# jsonschema these tests skip and say why. The loader is the one the rig's
# bl_mcp_schema_conformance validates its capture with.

import glob as _glob  # noqa: E402
import os as _os  # noqa: E402

_SCHEMA_VERSIONS = (MODERN, LEGACY_NEWEST, LEGACY)


@pytest.fixture(scope="session")
def mcp_schema(load_addon_module_fn):
    return load_addon_module_fn("debug.scenarios._mcp_schema")


@pytest.fixture(scope="session")
def schema_check(mcp_schema):
    """``check(version, instance, type_name) -> [violation, ...]``."""
    check, reason = mcp_schema.load_checker(_SCHEMA_VERSIONS)
    if check is None:
        pytest.skip(reason)
    return check


def _assert_valid(check, version, instance, type_name):
    violations = check(version, instance, type_name)
    assert not violations, f"{version} {type_name}: {violations[:5]}\n{json.dumps(instance)[:600]}"


# Every client request the server answers, with the result type it must
# validate as in 2026-07-28.
_MODERN_CASES = [
    ("server/discover", {}, "DiscoverResultResponse"),
    ("tools/list", {}, "ListToolsResultResponse"),
    ("tools/call", {"name": "_gate_echo", "arguments": {"value": 3}}, "CallToolResultResponse"),
    # A tool that ran and refused: an isError result, never a protocol error.
    ("tools/call", {"name": "_gate_echo", "arguments": {"undeclared": 1}},
     "CallToolResultResponse"),
    ("resources/list", {}, "ListResourcesResultResponse"),
    ("resources/templates/list", {}, "ListResourceTemplatesResultResponse"),
    ("prompts/list", {}, "ListPromptsResultResponse"),
    ("prompts/get", {"name": "diagnose_failure", "arguments": {"symptom": "hang"}},
     "GetPromptResultResponse"),
]


@pytest.mark.parametrize(("method", "params", "type_name"), _MODERN_CASES)
def test_modern_results_validate_against_the_2026_schema(
    server, echo_tool, schema_check, method, params, type_name
):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": method,
                                 "params": dict(params)})
    _assert_valid(schema_check, MODERN, reply.json, type_name)


@pytest.mark.parametrize(("message", "headers", "type_name"), [
    # A missing header is a HeaderMismatchError.
    ({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {"_meta": _meta()}},
     {"MCP-Protocol-Version": MODERN}, "HeaderMismatchError"),
    ({"jsonrpc": "2.0", "id": 1, "method": "tools/list",
      "params": {"_meta": _meta("1900-01-01")}},
     {"MCP-Protocol-Version": "1900-01-01", "Mcp-Method": "tools/list"},
     "UnsupportedProtocolVersionError"),
    ({"jsonrpc": "2.0", "id": 1, "method": "no/such", "params": {"_meta": _meta()}},
     {"MCP-Protocol-Version": MODERN, "Mcp-Method": "no/such"}, "JSONRPCErrorResponse"),
])
def test_modern_errors_validate_against_the_2026_schema(server, schema_check, message,
                                                        headers, type_name):
    reply = post_raw(server, message, headers=headers)
    _assert_valid(schema_check, MODERN, reply.json, type_name)


def test_parse_error_validates_against_the_2026_schema(server, schema_check):
    reply = post_raw(server, b"{not json")
    _assert_valid(schema_check, MODERN, reply.json, "JSONRPCErrorResponse")
    # The schema's type for this error pins nothing beyond its code.
    assert reply.json["error"]["code"] == PARSE_ERROR


def test_streamed_events_validate_against_the_2026_schema(server, slow_tool, schema_check):
    meta = _meta()
    meta["progressToken"] = "tok-schema"
    message = {"jsonrpc": "2.0", "id": 9, "method": "tools/call",
               "params": {"name": "_gate_slow", "arguments": {"seconds": 4.5}, "_meta": meta}}
    _, events = _read_sse_events(server, message, {
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": MODERN, "Mcp-Method": "tools/call", "Mcp-Name": "_gate_slow"})
    progress = [event for event in events if event.get("method") == "notifications/progress"]
    assert progress
    for event in progress:
        _assert_valid(schema_check, MODERN, event, "ProgressNotification")
    _assert_valid(schema_check, MODERN, events[-1], "CallToolResultResponse")


def test_listen_messages_validate_against_the_2026_schema(server, schema_check, mcp_module):
    from blender_addon.mcp.subscriptions import end_all_subscriptions  # noqa: PLC0415

    conn, response = _open_listen(server, 21, {"notifications": {"promptsListChanged": True}})
    try:
        ack = _next_event(response)
        _assert_valid(schema_check, MODERN, ack, "SubscriptionsAcknowledgedNotification")
        end_all_subscriptions()
        _assert_valid(schema_check, MODERN, _next_event(response),
                      "SubscriptionsListenResultResponse")
    finally:
        conn.close()


# The initialize-era envelope is named differently in each revision.
_LEGACY_ENVELOPE = {LEGACY: ("JSONRPCResponse", "JSONRPCError"),
                    LEGACY_NEWEST: ("JSONRPCResultResponse", "JSONRPCErrorResponse")}

_LEGACY_CASES = [
    ("tools/list", {}, "ListToolsResult"),
    ("tools/call", {"name": "_gate_echo", "arguments": {"value": 2}}, "CallToolResult"),
    ("resources/list", {}, "ListResourcesResult"),
    ("resources/templates/list", {}, "ListResourceTemplatesResult"),
    ("prompts/list", {}, "ListPromptsResult"),
    ("prompts/get", {"name": "run_simulation", "arguments": {}}, "GetPromptResult"),
    ("ping", {}, "EmptyResult"),
]


@pytest.mark.parametrize("version", LEGACY_VERSIONS)
def test_legacy_results_validate_against_their_own_schema(server, echo_tool, schema_check,
                                                          version):
    """Each negotiated revision is answered in that revision's shapes."""
    envelope, error_envelope = _LEGACY_ENVELOPE[version]
    reply, session_id = _initialize_as(server, version)
    _assert_valid(schema_check, version, reply.json, envelope)
    _assert_valid(schema_check, version, reply.result, "InitializeResult")
    for request_id, (method, params, type_name) in enumerate(_LEGACY_CASES, start=2):
        reply = post_legacy(server, {"jsonrpc": "2.0", "id": request_id, "method": method,
                                     "params": dict(params)}, session_id, version=version)
        _assert_valid(schema_check, version, reply.json, envelope)
        _assert_valid(schema_check, version, reply.result, type_name)
    for request_id, message in enumerate([
        {"method": "resources/read", "params": {"uri": "blender://scene/other"}},
        {"method": "no/such/method"},
    ], start=100):
        reply = post_legacy(server, dict(message, jsonrpc="2.0", id=request_id), session_id,
                            version=version)
        _assert_valid(schema_check, version, reply.json, error_envelope)


def test_official_example_requests_are_accepted(server, echo_tool, schema_check, mcp_schema):
    """Every client-to-server example upstream ships gets past the transport.

    Each is posted as a conformant client would, headers mirrored from the
    body. The answer is a result or a METHOD's error (an example names a
    weather tool and a code-review prompt this server does not have), never
    an envelope, header, version or `_meta` refusal, and it validates.
    """
    examples = mcp_schema.find_spec_file("schema", MODERN, "examples")
    if examples is None:
        pytest.skip(f"schema/2026-07-28/examples not found under {mcp_schema.spec_roots()}")
    refusals = (INVALID_REQUEST, HEADER_MISMATCH, -32021, UNSUPPORTED_PROTOCOL_VERSION)
    seen = 0
    for path in sorted(_glob.glob(_os.path.join(examples, "*Request", "*.json"))):
        with open(path, encoding="utf-8") as handle:
            message = json.load(handle)
        if message.get("jsonrpc") != "2.0" or "id" not in message:
            continue  # an input request the SERVER would send, not one it receives
        method = message["method"]
        headers = {"MCP-Protocol-Version": MODERN, "Mcp-Method": method,
                   "Accept": "application/json, text/event-stream"}
        source = {"tools/call": "name", "resources/read": "uri", "prompts/get": "name"}
        if method in source:
            headers["Mcp-Name"] = message["params"][source[method]]
        if method == "subscriptions/listen":
            conn, response = _open_listen(server, message["id"],
                                          {k: v for k, v in message["params"].items()
                                           if k != "_meta"})
            try:
                _assert_valid(schema_check, MODERN, _next_event(response),
                              "SubscriptionsAcknowledgedNotification")
            finally:
                conn.close()
            seen += 1
            continue
        reply = post_raw(server, message, headers=headers)
        payload = reply.json
        if "error" in payload:
            error = payload["error"]
            assert error["code"] not in refusals, f"{path}: refused {error}"
            assert not error["message"].startswith("Missing required request metadata"), path
            _assert_valid(schema_check, MODERN, payload, "JSONRPCErrorResponse")
        else:
            _assert_valid(schema_check, MODERN, payload, "JSONRPCResultResponse")
        seen += 1
    assert seen >= 8, f"only {seen} example requests found under {examples}"


# ------------------------------------------------ the rig's own client


@pytest.fixture(scope="session")
def debug_client():
    """``blender_addon/debug/client.py``, which is stdlib only, loaded by path."""
    import importlib.util  # noqa: PLC0415

    from conftest import ADDON_ROOT  # noqa: PLC0415

    spec = importlib.util.spec_from_file_location(
        "_gate_debug_client", ADDON_ROOT / "debug" / "client.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_debug_client_reads_a_streamed_tool_result(server, slow_tool, debug_client):
    """A client must read a stream as well as JSON; the rig's own one included."""
    client = debug_client.MCPClient(server, "127.0.0.1", timeout=20.0)
    reply = client.call("tools/call", {"name": "_gate_slow", "arguments": {"seconds": 1.6}})
    assert reply["result"]["structuredContent"]["slept"] == 1.6


def test_debug_client_still_reads_plain_json(server, echo_tool, debug_client):
    client = debug_client.MCPClient(server, "127.0.0.1")
    reply = client.call("tools/call", {"name": "_gate_echo", "arguments": {"value": 9}})
    assert reply["result"]["structuredContent"]["echoed"] == 9
    assert client.discover()["result"]["resultType"] == "complete"


@pytest.mark.parametrize("version", LEGACY_VERSIONS)
def test_legacy_stream_and_session_errors_validate(server, slow_tool, schema_check, version):
    """A session's progress events and its 404 answer, in that revision's shapes."""
    envelope, error_envelope = _LEGACY_ENVELOPE[version]
    _, session_id = _initialize_as(server, version)
    message = {"jsonrpc": "2.0", "id": 31, "method": "tools/call",
               "params": {"name": "_gate_slow", "arguments": {"seconds": 4.5},
                          "_meta": {"progressToken": 7}}}
    _, events = _read_sse_events(server, message, {
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream",
        "Mcp-Session-Id": session_id, "MCP-Protocol-Version": version})
    progress = [event for event in events if event.get("method") == "notifications/progress"]
    assert progress
    for event in progress:
        _assert_valid(schema_check, version, event, "ProgressNotification")
    _assert_valid(schema_check, version, events[-1], envelope)
    _assert_valid(schema_check, version, events[-1]["result"], "CallToolResult")
    _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id})
    ended = post_legacy(server, {"jsonrpc": "2.0", "id": 32, "method": "tools/list"},
                        session_id, version=version)
    assert ended.status == 404
    _assert_valid(schema_check, version, ended.json, error_envelope)


def test_refusals_without_an_id_validate(server, schema_check):
    """An Origin or Host refusal carries a JSON-RPC error that has no id."""
    for headers in ({"Origin": "https://rebind.example"},
                    {"Host": f"rebind.example:{server}"}):
        reply = _request(server, "POST", "/mcp",
                         {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
                         dict(headers, **{"Content-Type": "application/json"}))
        assert reply.status == 403
        _assert_valid(schema_check, MODERN, reply.json, "JSONRPCErrorResponse")


# ------------------------------------- numbers, ids, tokens, stopped servers


@pytest.mark.parametrize(
    "spelling", ["NaN", "Infinity", "-Infinity", "1e999", "1" * 5000],
    ids=["NaN", "Infinity", "-Infinity", "1e999", "5000_digits"])
def test_a_number_that_is_not_finite_is_a_parse_error(server, echo_tool, spelling):
    body = ('{"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": '
            '{"name": "_gate_echo", "arguments": {"value": %s}}}' % spelling).encode()
    reply = post_raw(server, body)
    assert reply.status == 400
    assert reply.error["code"] == PARSE_ERROR


@pytest.mark.parametrize("value", [0, -7, 1e3, 3])
def test_finite_numbers_are_read(server, echo_tool, value):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "_gate_echo",
                                            "arguments": {"value": value}}})
    assert reply.result["structuredContent"]["echoed"] == value


@pytest.mark.parametrize("request_id", [1.5, [1], {"a": 1}])
def test_a_request_id_is_a_string_or_a_whole_number(server, request_id):
    reply = post_raw(server, {"jsonrpc": "2.0", "id": request_id, "method": "tools/list"})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_REQUEST


@pytest.mark.parametrize("request_id", [0, "", "abc", 2**40])
def test_string_and_integer_request_ids_are_echoed(server, request_id):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": request_id,
                                 "method": "tools/list"})
    assert reply.json["id"] == request_id


@pytest.mark.parametrize("token", [None, 1.5, True, ["t"], {}])
def test_a_progress_token_of_another_type_is_refused(server, echo_tool, token):
    meta = dict(_meta(), progressToken=token)
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "_gate_echo", "arguments": {},
                                            "_meta": meta}})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


@pytest.mark.parametrize("token", [0, "", "abc"])
def test_a_string_or_integer_progress_token_is_accepted(server, echo_tool, token):
    meta = dict(_meta(), progressToken=token)
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                                 "params": {"name": "_gate_echo", "arguments": {},
                                            "_meta": meta}})
    assert reply.status == 200


@pytest.mark.parametrize("verb", ["GET", "DELETE"])
def test_a_session_verb_checks_the_version_header(server, verb):
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    refused = _request(server, verb, "/mcp", None,
                       {"Mcp-Session-Id": session_id,
                        "MCP-Protocol-Version": "1999-01-01"})
    assert refused.status == 400
    # The refusal left the session standing.
    alive = post_legacy(server, {"jsonrpc": "2.0", "id": 2, "method": "ping"}, session_id)
    assert alive.status == 200
    if verb == "DELETE":
        ended = _request(server, verb, "/mcp", None,
                         {"Mcp-Session-Id": session_id,
                          "MCP-Protocol-Version": LEGACY_NEWEST})
        assert ended.status in (200, 204)


def test_a_session_notification_checks_the_version_header(server):
    _, session_id = _initialize_as(server, LEGACY_NEWEST)
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    refused = _request(server, "POST", "/mcp", json.dumps(note).encode(),
                       {"Content-Type": "application/json",
                        "Accept": "application/json, text/event-stream",
                        "Mcp-Session-Id": session_id,
                        "MCP-Protocol-Version": "1999-01-01"})
    assert refused.status == 400
    accepted = post_legacy(server, note, session_id)
    assert accepted.status == 202


@pytest.mark.parametrize("arguments", [
    {"symptom": "x", "extra": "y"},
    {"symptom": 3},
    {"symptom": None},
    {"symptom": ""},
])
def test_prompts_get_refuses_arguments_it_does_not_declare(server, arguments):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "prompts/get",
                                 "params": {"name": "diagnose_failure",
                                            "arguments": arguments}})
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


def test_an_empty_optional_prompt_argument_is_left_unfilled(server):
    listed = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "prompts/list"})
    checked = 0
    for prompt in listed.result["prompts"]:
        optional = [a for a in prompt.get("arguments", []) if not a.get("required")]
        required = {a["name"]: "x" for a in prompt.get("arguments", [])
                    if a.get("required")}
        for argument in optional:
            texts = []
            for arguments in (required, dict(required, **{argument["name"]: ""})):
                reply = post_modern(
                    server, {"jsonrpc": "2.0", "id": 2, "method": "prompts/get",
                             "params": {"name": prompt["name"], "arguments": arguments}})
                texts.append(reply.result["messages"])
            assert texts[0] == texts[1], (prompt["name"], argument["name"])
            checked += 1
    assert checked, "no prompt has an optional argument, so this proves nothing"


def test_a_stopped_listener_opens_nothing(mcp_module):
    """A request thread of a server that has stopped is told so."""
    from blender_addon.mcp import sessions, subscriptions, task_system  # noqa: PLC0415
    from blender_addon.mcp.listener import Listener  # noqa: PLC0415

    listener = Listener([])
    session = sessions.create_session(LEGACY_NEWEST, listener)
    sessions.delete_session(session.id)
    listener.closed = True
    for call in (lambda: sessions.create_session(LEGACY_NEWEST, listener),
                 lambda: subscriptions.open_subscription(1, listener),
                 lambda: task_system.post_mcp_task("_gate_echo", {}, listener)):
        with pytest.raises(Exception) as refused:
            call()
        assert refused.value.http_status == 503


# ------------------------------------------------------------ header fields


def _lines(port: int, fields: list, *, verb: str = "POST") -> tuple:
    """Send *fields* one header line each, so a name can repeat. (status, text)."""
    body = b""
    if verb == "POST":
        body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prompts/list",
                           "params": {"_meta": _meta()}}).encode()
    head = f"{verb} /mcp HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in fields)
    client = socket.create_connection(("127.0.0.1", port), timeout=10)
    try:
        client.sendall(f"{head}Content-Length: {len(body)}\r\n\r\n".encode() + body)
        data = b""
        while chunk := client.recv(65536):
            data += chunk
    finally:
        client.close()
    return int(data.split()[1]), data.split(b"\r\n\r\n", 1)[1].decode()


_STANDARD = [("Host", "127.0.0.1"), ("Accept", "application/json"),
             ("Content-Type", "application/json"),
             ("MCP-Protocol-Version", MODERN), ("Mcp-Method", "prompts/list")]


def test_space_around_a_header_value_is_not_part_of_it(server):
    padded = [(name, f" \t{value} \t") for name, value in _STANDARD]
    padded.append(("Origin", "http://localhost \t"))
    status, text = _lines(server, padded)
    assert status == 200, text


@pytest.mark.parametrize("name, good, second, status, code", [
    ("Mcp-Method", "prompts/list", "tools/list", 400, HEADER_MISMATCH),
    ("mcp-method", "prompts/list", "prompts/list", 400, HEADER_MISMATCH),
    ("Mcp-Name", "x", "y", 400, HEADER_MISMATCH),
    ("MCP-Protocol-Version", MODERN, "2025-11-25", 400, INVALID_REQUEST),
    ("Mcp-Session-Id", "x", "y", 400, INVALID_REQUEST),
    ("Host", "127.0.0.1", "localhost", 400, INVALID_REQUEST),
    ("Host", "127.0.0.1", "evil.example", 403, INVALID_REQUEST),
    ("Origin", "http://localhost", "http://evil.example", 403, INVALID_REQUEST),
])
def test_a_repeated_header_is_refused_in_either_order(
        server, name, good, second, status, code):
    """One line is served; a second is refused wherever it stands."""
    others = [f for f in _STANDARD if f[0].lower() != name.lower()]
    got, text = _lines(server, others + [(name, good)])
    assert got == 200, text
    for lines in ([good, second], [second, good]):
        got, text = _lines(server, others + [(name, value) for value in lines])
        assert got == status, text
        assert json.loads(text)["error"]["code"] == code, text


@pytest.mark.parametrize("verb", ["GET", "DELETE", "OPTIONS"])
def test_every_verb_refuses_a_repeated_header(server, verb):
    status, text = _lines(
        server, [("Host", "127.0.0.1"), ("Host", "localhost")], verb=verb)
    assert status == 400 and "more than once" in text, (status, text)


def test_a_204_answer_carries_no_content_length(server):
    """RFC 9110 8.6: a server MUST NOT send Content-Length in a 204. Ending a
    session answered 204 with ``Content-Length: 0``; the preflight already did
    not. A 202 states its empty body."""
    _, session_id = _initialize(server)
    reply = _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id})
    assert reply.status == 204 and reply.raw == b"", reply.raw
    assert "content-length" not in {k.lower() for k in reply.headers}, reply.headers
    reply = _request(server, "OPTIONS", "/mcp", None, {})
    assert reply.status == 204
    assert "content-length" not in {k.lower() for k in reply.headers}, reply.headers
    _, session_id = _initialize(server)
    note = {"jsonrpc": "2.0", "method": "notifications/initialized"}
    reply = post_legacy(server, note, session_id)
    assert reply.status == 202 and reply.headers.get("Content-Length") == "0", reply


def test_the_lines_of_content_encoding_and_expect_are_one_value(server):
    """A second line is part of the value, not something the first line hides:
    ``identity`` over one line and ``gzip`` over the next is ``identity, gzip``
    (a coding this server cannot undo), and a foreign expectation is not
    answered with an interim 100 because it came second."""
    plain = [f for f in _STANDARD]
    status, text = _lines(server, plain + [("Content-Encoding", "identity"),
                                           ("Content-Encoding", "gzip")])
    assert status == 415, (status, text)
    status, text = _lines(server, plain + [("Content-Encoding", "gzip"),
                                           ("Content-Encoding", "identity")])
    assert status == 415, (status, text)
    status, text = _lines(server, plain + [("Content-Encoding", "identity")])
    assert status == 200, text
    status, text = _lines(server, plain + [("Expect", "100-continue"),
                                           ("Expect", "200-ok")])
    assert status == 417, (status, text)
    # An empty element is no member (RFC 9110 5.6.1.2): an empty line of
    # either field adds no coding and no expectation, beside another or alone.
    for lines in ([("Content-Encoding", "")],
                  [("Content-Encoding", ""), ("Content-Encoding", "identity")],
                  [("Content-Encoding", "identity,")]):
        status, text = _lines(server, plain + lines)
        assert status == 200, (lines, status, text)
    status, text = _lines(server, plain + [("Expect", "100-continue,")])
    assert status == 100, (status, text)  # the interim answer that invites the body
    status, text = _lines(server, plain + [("Expect", "")])
    assert status == 417, (status, text)


def test_a_repeated_content_type_is_refused_in_either_order(server):
    """Two readers (a proxy that routes, this server that acts) could each take
    a different line of it, as for the other single-valued fields."""
    others = [f for f in _STANDARD if f[0] != "Content-Type"]
    for lines in (["application/json", "text/plain"], ["text/plain", "application/json"],
                  ["application/json", "application/json"]):
        status, text = _lines(server, others + [("Content-Type", v) for v in lines])
        assert status == 400 and "more than once" in text, (lines, status, text)
    status, text = _lines(server, others + [("Content-Type", "application/json")])
    assert status == 200, text


@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE", "OPTIONS"])
def test_an_http11_request_without_a_host_is_refused(server, verb):
    """RFC 9112 3.2: a request with no Host, or an empty one naming no host, is
    a 400 (it used to be served, on the reading that only HTTP/1.0 may omit it)."""
    others = [f for f in _STANDARD if f[0] != "Host"]
    got, text = _lines(server, others, verb=verb)
    assert got == 400 and "Missing Host" in text, (got, text)
    got, text = _lines(server, [("Host", "")] + others, verb=verb)
    assert got == 400 and "Empty Host" in text, (got, text)
    got, text = _lines(server, [("Host", " \t")] + others, verb=verb)
    assert got == 400 and "Empty Host" in text, (got, text)
    if verb == "POST":
        got, text = _lines(server, [("Host", "127.0.0.1")] + others)
        assert got == 200, text


def test_an_http10_request_may_leave_host_out(server):
    """The one version that may: the loopback check cannot be what refuses it."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prompts/list",
                       "params": {"_meta": _meta()}}).encode()
    fields = [f for f in _STANDARD if f[0] != "Host"]
    head = "POST /mcp HTTP/1.0\r\n" + "".join(f"{k}: {v}\r\n" for k, v in fields)
    client = socket.create_connection(("127.0.0.1", server), timeout=10)
    try:
        client.sendall(f"{head}Content-Length: {len(body)}\r\n\r\n".encode() + body)
        data = b""
        while chunk := client.recv(65536):
            data += chunk
    finally:
        client.close()
    assert int(data.split()[1]) == 200, data


def test_an_absolute_form_target_needs_a_host_field_but_not_a_filled_one(server):
    """RFC 9112 3.2.2: the authority of the target stands in for an empty Host."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prompts/list",
                       "params": {"_meta": _meta()}}).encode()
    fields = [("Host", "")] + [f for f in _STANDARD if f[0] != "Host"]
    head = f"POST http://127.0.0.1:{server}/mcp HTTP/1.1\r\n" + "".join(
        f"{k}: {v}\r\n" for k, v in fields)
    client = socket.create_connection(("127.0.0.1", server), timeout=10)
    try:
        client.sendall(f"{head}Content-Length: {len(body)}\r\n\r\n".encode() + body)
        data = b""
        while chunk := client.recv(65536):
            data += chunk
    finally:
        client.close()
    assert int(data.split()[1]) == 200, data


def test_the_lines_of_a_list_header_are_one_value(server):
    for accept in (["text/event-stream", "application/json"],
                   ["application/json", "text/event-stream"]):
        fields = [f for f in _STANDARD if f[0] != "Accept"]
        status, text = _lines(server, fields + [("Accept", a) for a in accept])
        assert status == 200, text


def test_bytes_after_a_request_do_not_hide_that_its_client_left(
        server, blocking_tool):
    """A modern client's close cancels its queued call, whatever it sent last."""
    from blender_addon.mcp import task_system  # noqa: PLC0415

    ran = []
    from blender_addon.mcp.decorators import _handler_registry  # noqa: PLC0415

    _handler_registry["_gate_queued"] = {
        "func": lambda args: ran.append(1) or {"status": "success"},
        "schema": {"name": "_gate_queued"},
    }

    def send(name, request_id):
        body = json.dumps({"jsonrpc": "2.0", "id": request_id, "method": "tools/call",
                           "params": {"_meta": _meta(), "name": name,
                                      "arguments": {}}}).encode()
        client = socket.create_connection(("127.0.0.1", server), timeout=10)
        client.sendall((
            "POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: application/json\r\n"
            "Content-Type: application/json\r\n"
            f"MCP-Protocol-Version: {MODERN}\r\nMcp-Method: tools/call\r\n"
            f"Mcp-Name: {name}\r\nContent-Length: {len(body)}\r\n\r\n"
        ).encode() + body)
        return client

    def wait_for(condition):
        deadline = time.monotonic() + 10
        while not condition():
            assert time.monotonic() < deadline
            time.sleep(0.01)

    _GATE_RELEASE.clear()
    try:
        holder = send(blocking_tool, 1)
        wait_for(lambda: task_system._mcp_running and not task_system._mcp_task_queue)
        queued = send("_gate_queued", 2)
        wait_for(lambda: len(task_system._mcp_task_queue) == 1)
        queued.sendall(b"\r\n")
        time.sleep(0.2)
        # Still connected: the extra bytes alone cancel nothing.
        assert len(task_system._mcp_task_queue) == 1
        queued.close()
        wait_for(lambda: not task_system._mcp_task_queue)
        _GATE_RELEASE.set()
        assert holder.recv(4096)
        holder.close()
        time.sleep(0.2)
        assert not ran
    finally:
        _GATE_RELEASE.set()
        _handler_registry.pop("_gate_queued", None)


@pytest.mark.parametrize("frames, status", [
    ("10", 200), ("0010", 200), ("1048574", 200),
    ("0", 400), ("000", 400), ("1", 400), ("9", 400), ("1048575", 400), ("9" * 5000, 400),
])
def test_prompt_frame_count_is_bounded(server, frames, status):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "prompts/get",
                                 "params": {"name": "run_simulation",
                                            "arguments": {"frames": frames}}})
    assert reply.status == status, reply.raw[:300]
    if status == 400:
        assert reply.error["code"] == INVALID_PARAMS


def test_a_burst_of_connections_waits_in_the_listener(mcp_module):
    """The listener holds a burst of clients while its accept loop is busy.

    Nothing accepts here: each connection that the kernel completes is one
    the listener keeps. With the socket server's default queue of 5 the rest
    sit in SYN retries, a second or more each, whatever the server does.
    """
    from blender_addon.mcp.listener import Listener  # noqa: PLC0415
    from blender_addon.mcp.tool_schemas import get_tools_list  # noqa: PLC0415

    httpd = mcp_module.MCPHTTPServer(("127.0.0.1", 0), Listener(get_tools_list()))
    port = httpd.server_address[1]
    socks = []
    try:
        for _ in range(60):
            s = socket.socket()
            s.setblocking(False)
            s.connect_ex(("127.0.0.1", port))
            socks.append(s)
        time.sleep(0.3)
        import select  # noqa: PLC0415

        _, writable, _ = select.select([], socks, [], 0)
        assert len(writable) == 60, f"only {len(writable)} of 60 connections were completed"
    finally:
        for s in socks:
            s.close()
        httpd.server_close()


# ------------------------------------------------- transport hardening (pass 19)


def _raw_exchange(port: int, head: bytes, body: bytes = b"") -> tuple:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        sock.sendall(head + b"\r\n\r\n" + body)
        chunks = []
        while True:
            data = sock.recv(65536)
            if not data:
                break
            chunks.append(data)
    raw = b"".join(chunks)
    status = int(raw.split(b" ", 2)[1])
    return status, raw.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in raw else b""


_DISCOVER = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "server/discover",
                        "params": {"_meta": _meta()}}).encode()


def _post_head(extra: list, length: int | None = None) -> bytes:
    lines = ["POST /mcp HTTP/1.1", "Host: 127.0.0.1", "Content-Type: application/json",
             "Accept: application/json", f"MCP-Protocol-Version: {MODERN}",
             "Mcp-Method: server/discover"]
    if length is not None:
        lines.append(f"Content-Length: {length}")
    return "\r\n".join(lines + extra).encode()


@pytest.mark.parametrize("verb", ["HEAD", "PUT", "PATCH", "TRACE"])
def test_a_verb_the_transport_does_not_define_is_405_with_allow(server, verb):
    reply = _request(server, verb, "/mcp", None, {})
    assert reply.status == 405
    assert "POST" in reply.headers.get("Allow", "")


@pytest.mark.parametrize("length", ["-1", "+5", "1_0", " ", "0x10", "1 2"])
def test_a_content_length_that_is_not_digits_is_refused(server, length):
    status, body = _raw_exchange(server, _post_head([f"Content-Length: {length}"]), b"hello")
    assert status == 400
    assert "Content-Length" in json.loads(body)["error"]["message"]


def test_a_content_length_of_digits_is_read(server):
    status, body = _raw_exchange(server, _post_head([], len(_DISCOVER)), _DISCOVER)
    assert status == 200


def _chunked(size: bytes, tail: bytes = b"\r\n0\r\n\r\n") -> bytes:
    return size + b"\r\n" + _DISCOVER + tail


@pytest.mark.parametrize("size", ["0x{}", "+{}", "{0}_{1}", " {}", "-0{}"])
def test_a_chunk_size_that_is_not_hex_digits_is_refused(server, size):
    """int(text, 16) also reads these; RFC 9112 7.1 does not."""
    digits = f"{len(_DISCOVER):x}"
    text = size.format(digits[0], digits[1:]) if "{0}" in size else size.format(digits)
    status, body = _raw_exchange(
        server, _post_head(["Transfer-Encoding: chunked"]), _chunked(text.encode()))
    assert status == 400
    assert json.loads(body)["error"]["message"] == "Malformed chunked body"


@pytest.mark.parametrize("size", ["{}", "{U}", "{} ;ext=1", "{};ext"])
def test_a_chunk_size_of_hex_digits_is_read(server, size):
    digits = f"{len(_DISCOVER):x}"
    text = size.format(digits, U=digits.upper())
    status, _ = _raw_exchange(
        server, _post_head(["Transfer-Encoding: chunked"]), _chunked(text.encode()))
    assert status == 200


def _framed_body(framing_bytes: int) -> bytes:
    """A chunked body whose chunk framing (every chunk-size line and every
    chunk's closing line, the last size line included) is *framing_bytes*."""
    # One-byte chunks cost 5 bytes of framing each ("1\r\n" and "\r\n"); the
    # last size line "0...0\r\n" takes the rest.
    count = (framing_bytes - 3) // 5
    last = framing_bytes - 5 * count          # "0" * (last - 2) + CRLF
    payload = _DISCOVER + b" " * (count - len(_DISCOVER))
    body = b"".join(b"1\r\n" + payload[i:i + 1] + b"\r\n" for i in range(count))
    return body + b"0" * (last - 2) + b"\r\n\r\n"


def test_chunk_framing_exactly_at_its_limit_is_read_and_one_byte_more_is_not(server, mcp_module):
    limit = mcp_module._MAX_CHUNK_FRAMING_BYTES
    head = _post_head(["Transfer-Encoding: chunked"])
    status, _ = _raw_exchange(server, head, _framed_body(limit))
    assert status == 200
    status, body = _raw_exchange(server, head, _framed_body(limit + 1))
    assert status == 400
    assert "chunk framing is over" in json.loads(body)["error"]["message"]


@pytest.mark.parametrize("tail", [b"\r\n0\r\n", b"\r\n0\r\nX-T: 1"])
def test_a_trailer_section_that_never_ends_is_truncated(server, tail):
    size = f"{len(_DISCOVER):x}".encode()
    request = _post_head(["Transfer-Encoding: chunked"]) + b"\r\n\r\n" + _chunked(size, tail)
    with socket.create_connection(("127.0.0.1", server), timeout=10) as sock:
        sock.sendall(request)
        sock.shutdown(socket.SHUT_WR)
        raw = b""
        while data := sock.recv(65536):
            raw += data
    assert raw.split(b" ", 2)[1] == b"400"
    assert json.loads(raw.split(b"\r\n\r\n", 1)[1])["error"]["message"] == "Truncated chunked body"


def test_wire_integers_are_matched_before_int():
    """A number read off the wire is matched whole before int() reads it.

    int() also takes a sign, underscores, surrounding space and, with a base,
    a prefix, so each call in the transport modules sits in a function that
    first checks the text with ``fullmatch`` or ``isdigit``.
    """
    import ast
    import pathlib

    root = pathlib.Path(__file__).resolve().parents[1] / "blender_addon" / "mcp"
    unguarded = []
    for name in ("http_handler.py", "protocol.py", "sessions.py", "subscriptions.py"):
        tree = ast.parse((root / name).read_text(encoding="utf-8"))
        for function in ast.walk(tree):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            calls = [node for node in ast.walk(function) if isinstance(node, ast.Call)]
            guarded = any(
                isinstance(call.func, ast.Attribute)
                and call.func.attr in ("fullmatch", "isdigit")
                for call in calls
            )
            for call in calls:
                if (isinstance(call.func, ast.Name) and call.func.id == "int"
                        and call.args and not isinstance(call.args[0], ast.Constant)
                        and not guarded):
                    unguarded.append(f"{name}:{call.lineno} in {function.name}")
    assert not unguarded, unguarded


def test_a_content_length_of_non_ascii_digits_is_refused(server):
    # "\xb2" (superscript two) is a digit to str.isdigit() and no number to int().
    head = _post_head([]) + b"\r\nContent-Length: \xb2"
    status, body = _raw_exchange(server, head, b"hello")
    assert status == 400
    assert "Content-Length" in json.loads(body)["error"]["message"]


def test_a_content_length_of_thousands_of_digits_is_judged_by_its_digits(server):
    # int() refuses to read thousands of digits (a ValueError); the length is
    # judged without it, and leading zeros are no digits of the number.
    status, body = _raw_exchange(
        server, _post_head([f"Content-Length: {'9' * 5000}"]), b"x")
    assert status == 400
    assert "too large" in json.loads(body)["error"]["message"]
    status, body = _raw_exchange(
        server, _post_head([f"Content-Length: {'0' * 5000}{len(_DISCOVER)}"]), _DISCOVER)
    assert status == 200


def test_a_content_length_of_twenty_one_digits_is_too_large(server):
    status, body = _raw_exchange(
        server, _post_head(["Content-Length: " + "1" + "0" * 20]), b"x")
    assert status == 400 and "too large" in json.loads(body)["error"]["message"]


def test_both_framings_are_refused(server):
    chunked = f"{len(_DISCOVER):x}".encode() + b"\r\n" + _DISCOVER + b"\r\n0\r\n\r\n"
    status, body = _raw_exchange(
        server, _post_head(["Transfer-Encoding: chunked", "Content-Length: 5"]), chunked)
    assert status == 400
    assert "not both" in json.loads(body)["error"]["message"]


def test_a_transfer_coding_other_than_chunked_is_501(server):
    status, body = _raw_exchange(
        server, _post_head(["Transfer-Encoding: gzip, chunked"]), b"0\r\n\r\n")
    assert status == 501


def test_a_content_coding_is_415_and_identity_is_read(server):
    status, _ = _raw_exchange(
        server, _post_head(["Content-Encoding: gzip"], len(_DISCOVER)), _DISCOVER)
    assert status == 415
    status, _ = _raw_exchange(
        server, _post_head(["Content-Encoding: identity"], len(_DISCOVER)), _DISCOVER)
    assert status == 200


def test_expect_100_continue_is_answered_before_the_body(server):
    """A client that waits for the interim answer must not have to time out."""
    head = _post_head(["Expect: 100-continue"], len(_DISCOVER))
    with socket.create_connection(("127.0.0.1", server), timeout=5) as sock:
        sock.sendall(head + b"\r\n\r\n")
        interim = sock.recv(64)
        assert b" 100 " in interim.split(b"\r\n", 1)[0]
        sock.sendall(_DISCOVER)
        rest = b""
        while True:
            data = sock.recv(65536)
            if not data:
                break
            rest += data
    assert b" 200 " in rest.split(b"\r\n", 1)[0]


@pytest.mark.parametrize("value", ["100-Continue", "100-CONTINUE", "100-continue  "])
def test_the_expectation_is_read_without_regard_to_case_or_trailing_space(server, value):
    head = _post_head([f"Expect: {value}"], len(_DISCOVER))
    with socket.create_connection(("127.0.0.1", server), timeout=5) as sock:
        sock.sendall(head + b"\r\n\r\n")
        assert b" 100 " in sock.recv(64).split(b"\r\n", 1)[0]
        sock.sendall(_DISCOVER)
        rest = b""
        while data := sock.recv(65536):
            rest += data
    assert b" 200 " in rest.split(b"\r\n", 1)[0]


def test_an_http_1_0_request_with_an_expectation_gets_no_interim_answer(server):
    """Only an HTTP/1.1 client can have an interim response."""
    head = _post_head(["Expect: 100-continue"], len(_DISCOVER)).replace(
        b"POST /mcp HTTP/1.1", b"POST /mcp HTTP/1.0", 1)
    with socket.create_connection(("127.0.0.1", server), timeout=5) as sock:
        sock.sendall(head + b"\r\n\r\n" + _DISCOVER)
        raw = b""
        while data := sock.recv(65536):
            raw += data
    assert raw.startswith(b"HTTP/1.") and b" 100 " not in raw.split(b"\r\n", 1)[0]
    assert raw.count(b"HTTP/1.") == 1 or b" 100 " not in raw.split(b"\r\n\r\n", 1)[0]
    assert b" 200 " in raw.split(b"\r\n", 1)[0]


def test_an_unknown_expectation_is_417(server):
    status, _ = _raw_exchange(server, _post_head(["Expect: 200-ok"], len(_DISCOVER)))
    assert status == 417


@pytest.mark.parametrize("framing, status", [
    (["Content-Length: 99999999999"], 400),
    (["Content-Length: 10485761"], 400),
    (["Content-Length: -1"], 400),
    (["Content-Length: 5", "Transfer-Encoding: chunked"], 400),
    (["Transfer-Encoding: gzip"], 501),
    (["Content-Length: 5", "Content-Encoding: gzip"], 415),
])
def test_a_body_refused_by_its_headers_is_not_invited_with_100(server, framing, status):
    """The final answer comes first: a client waiting for the interim 100
    would otherwise send the whole body of a request that cannot be read."""
    head = _post_head(["Expect: 100-continue"] + framing)
    with socket.create_connection(("127.0.0.1", server), timeout=5) as sock:
        sock.sendall(head + b"\r\n\r\n")
        first = b""
        while b"\r\n\r\n" not in first:
            data = sock.recv(65536)
            assert data, first
            first += data
    assert int(first.split(b" ", 2)[1]) == status, first[:80]


def test_an_acceptable_length_with_expect_is_still_invited(server):
    head = _post_head(["Expect: 100-continue"], 10 * 1024 * 1024)
    with socket.create_connection(("127.0.0.1", server), timeout=5) as sock:
        sock.sendall(head + b"\r\n\r\n")
        assert b" 100 " in sock.recv(64).split(b"\r\n", 1)[0]


@pytest.mark.parametrize("host", ["a@127.0.0.1", "127.0.0.1:abc", "127.0.0.1:99999"])
def test_a_malformed_host_is_refused(server, host):
    reply = _request(server, "POST", "/mcp",
                     {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
                     {"Host": host, "Content-Type": "application/json"})
    assert reply.status == 403


@pytest.mark.parametrize("origin", ["", "   ", "null"])
def test_an_origin_that_is_present_and_names_no_origin_is_refused(server, origin):
    reply = _request(server, "POST", "/mcp",
                     {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
                     {"Origin": origin, "Content-Type": "application/json"})
    assert reply.status == 403


@pytest.mark.parametrize(("header", "status"), [
    ("2025-11-25", 200),
    ("2025-06-18", 200),
    ("2025-03-26", 400),
    ("not-a-version", 400),
    ("", 400),
])
def test_initialize_checks_the_version_header(server, header, status):
    reply = post_raw(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "initialize",
         "params": {"protocolVersion": LEGACY_NEWEST, "capabilities": {},
                    "clientInfo": {"name": "gate", "version": "1.0"}}},
        headers={"MCP-Protocol-Version": header},
    )
    assert reply.status == status
    assert bool(reply.headers.get("Mcp-Session-Id")) == (status == 200)


def test_an_origin_with_userinfo_is_refused(server):
    reply = _request(server, "POST", "/mcp",
                     {"jsonrpc": "2.0", "id": 1, "method": "server/discover"},
                     {"Origin": "http://evil.example@localhost",
                      "Content-Type": "application/json"})
    assert reply.status == 403


def test_a_member_given_twice_is_a_parse_error(server):
    body = (b'{"jsonrpc":"2.0","id":1,"method":"server/discover","method":"tools/list",'
            b'"params":{"_meta":' + json.dumps(_meta()).encode() + b"}}")
    reply = post_raw(server, body, headers={
        "MCP-Protocol-Version": MODERN, "Mcp-Method": "server/discover"})
    assert reply.error["code"] == PARSE_ERROR


def test_prompts_get_without_a_name_says_so(load_addon_module_fn):
    prompts = load_addon_module_fn("mcp.prompts")
    for name in (None, "", 5):
        with pytest.raises(prompts.ProtocolError) as caught:
            prompts.get_prompt(name, {})
        assert caught.value.code == INVALID_PARAMS
        assert "'name'" in caught.value.message


# ------------------------------------------------ tool text is English (pass 19)


def test_a_tool_runs_with_translation_off_and_puts_it_back(load_addon_module_fn):
    """A refusal a tool shares with the panel must not arrive in the artist's language."""
    import bpy  # the conftest stub outside Blender

    decorators = load_addon_module_fn("mcp.decorators")
    view = bpy.context.preferences.view
    seen = {}

    @decorators.mcp_handler
    def _gate_text_probe() -> dict:
        """Report the translation switches while it runs."""
        seen["during"] = (view.use_translate_interface, view.use_translate_tooltips,
                          view.use_translate_reports, view.use_translate_new_dataname)
        return {"status": "success"}

    @decorators.mcp_handler
    def _gate_text_raises() -> dict:
        """Raise while the switches are off."""
        raise decorators.MCPError("refused")

    assert view.use_translate_interface is True
    reply = decorators.get_handler_registry()["_gate_text_probe"]["func"]({})
    assert reply["status"] == "success"
    assert seen["during"] == (False, False, False, False)
    assert (view.use_translate_interface, view.use_translate_tooltips,
            view.use_translate_reports, view.use_translate_new_dataname) == (True,) * 4
    reply = decorators.get_handler_registry()["_gate_text_raises"]["func"]({})
    assert reply["status"] == "error"
    assert view.use_translate_interface is True and view.use_translate_new_dataname is True


def test_a_switch_the_artist_left_off_stays_off(load_addon_module_fn):
    import bpy

    decorators = load_addon_module_fn("mcp.decorators")
    view = bpy.context.preferences.view
    view.use_translate_tooltips = False
    try:
        with decorators.english_text():
            assert view.use_translate_interface is False
        assert view.use_translate_interface is True
        assert view.use_translate_tooltips is False
    finally:
        view.use_translate_tooltips = True


# ------------------------------------------------- open streams and connections


def _open_streams(subscriptions) -> int:
    # Read through getattr so the test runs, and fails on what it checks,
    # against code from before the cap.
    return getattr(subscriptions, "_open_streams", 0)


def _open_get_stream(port: int, session_id: str) -> tuple:
    sock = socket.create_connection(("127.0.0.1", port), timeout=10)
    sock.sendall((f"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n"
                  f"Accept: text/event-stream\r\nMcp-Session-Id: {session_id}\r\n\r\n").encode())
    head = sock.recv(4096)
    status = int(head.split(b" ", 2)[1])
    while status != 200 and (more := sock.recv(4096)):
        head += more
    return sock, status, head


@pytest.mark.parametrize("cap", [0, 2])
def test_open_event_streams_are_capped_across_both_kinds(server, monkeypatch, cap):
    """Listen streams and session GET streams share one cap; past it a new
    one is refused 503 and nothing else changes. Under it, each opens."""
    from blender_addon.mcp import subscriptions  # noqa: PLC0415

    _wait_for(lambda: _open_streams(subscriptions) == 0, "earlier tests' streams to end")
    monkeypatch.setattr(subscriptions, "_MAX_STREAMS", cap, raising=False)
    _, session_id = _initialize(server)
    held = []
    try:
        if cap:
            conn, response = _open_listen(server, "cap-1", {"notifications": {}})
            held += [response, conn]
            assert response.status == 200
            assert _next_event(response)["method"] == "notifications/subscriptions/acknowledged"
            sock, status, _ = _open_get_stream(server, session_id)
            held.append(sock)
            assert status == 200
            assert _open_streams(subscriptions) == 2
        conn, refused = _open_listen(server, "cap-x", {"notifications": {}})
        held += [refused, conn]
        assert refused.status == 503
        error = json.loads(refused.read())["error"]
        assert error["code"] == -32603 and "Too many open event streams" in error["message"]
        sock, status, head = _open_get_stream(server, session_id)
        held.append(sock)
        assert status == 503 and b"Too many open event streams" in head
        assert _open_streams(subscriptions) == cap
    finally:
        for item in held:
            item.close()
    _wait_for(lambda: _open_streams(subscriptions) == 0, "the streams to give their places back")
    assert _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id}).status == 204


@pytest.mark.parametrize("kind", ["listen", "get"])
def test_a_stream_its_client_closed_ends_at_once(server, kind):
    """A closed stream gives its thread and its place back within a turn of
    the wait, not after the keep-alives (15 s each) that found it before."""
    from blender_addon.mcp import subscriptions  # noqa: PLC0415

    _wait_for(lambda: _open_streams(subscriptions) == 0, "earlier tests' streams to end")
    _, session_id = _initialize(server)
    before = set(threading.enumerate())
    if kind == "listen":
        conn, response = _open_listen(server, "gone-1", {"notifications": {}})
        assert response.status == 200
        _next_event(response)
        response.close()
        closer = conn
    else:
        closer, status, _ = _open_get_stream(server, session_id)
        assert status == 200
    stream_threads = {t for t in threading.enumerate() if t not in before
                      and "process_request_thread" in t.name}
    assert stream_threads, "no thread serves the stream"
    closer.close()
    _wait_for(lambda: not any(t.is_alive() for t in stream_threads),
              "the stream's thread to end", seconds=3.0)
    assert _open_streams(subscriptions) == 0
    _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id})


def test_connections_past_the_cap_wait_for_a_free_one(mcp_module, monkeypatch):
    """Past _MAX_CONNECTIONS no thread is started: the next client waits in
    the listen queue until a connection ends, and is then served. Stop lets
    an accept loop waiting for a slot go."""
    from blender_addon.mcp.listener import Listener  # noqa: PLC0415

    monkeypatch.setattr(mcp_module, "_MAX_CONNECTIONS", 2, raising=False)
    httpd = mcp_module.MCPHTTPServer(("127.0.0.1", 0), Listener([]))
    port = httpd.server_address[1]
    loop = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                            daemon=True)
    loop.start()
    before = set(threading.enumerate())

    def serving() -> int:
        return sum(1 for t in threading.enumerate() if t not in before and t.is_alive()
                   and "process_request_thread" in t.name)

    idle = [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(2)]
    waiting = None
    try:
        _wait_for(lambda: serving() == 2, "two connections served")
        waiting = socket.create_connection(("127.0.0.1", port), timeout=10)
        waiting.sendall(_post_head([f"Content-Length: {len(_DISCOVER)}"]) + b"\r\n\r\n"
                        + _DISCOVER)
        waiting.settimeout(0.6)
        with pytest.raises(socket.timeout):
            waiting.recv(64)
        assert serving() == 2, "a thread past the cap was started"
        idle.pop().close()
        waiting.settimeout(5.0)
        assert waiting.recv(64).startswith(b"HTTP/1.0 200"), "the waiting client was not served"
        # Full again, with one more waiting for a slot: Stop must not hang on it.
        _wait_for(lambda: serving() == 1, "the served client to end")
        idle.append(socket.create_connection(("127.0.0.1", port), timeout=10))
        idle.append(socket.create_connection(("127.0.0.1", port), timeout=10))
        _wait_for(lambda: serving() == 2, "two connections served again")
        third = socket.create_connection(("127.0.0.1", port), timeout=10)
        idle.append(third)
        time.sleep(0.2)
        stopper = threading.Thread(target=httpd.shutdown, daemon=True)
        stopper.start()
        stopper.join(3.0)
        assert not stopper.is_alive(), "shutdown waited on the full accept loop"
    finally:
        for sock in idle:
            sock.close()
        if waiting is not None:
            waiting.close()
        httpd.server_close()


def test_a_stopped_runs_connection_is_answered_503(mcp_module):
    """A connection a run accepted before its Stop, whose request arrives after
    it, is refused with 503: never answered by the stopped run, nor allowed to
    open a stream on or end a session of the run started after it."""
    from blender_addon.mcp import sessions  # noqa: PLC0415
    from blender_addon.mcp.listener import STOPPED_MESSAGE, Listener  # noqa: PLC0415

    old = Listener([{"name": "stale_tool"}])
    httpd = mcp_module.MCPHTTPServer(("127.0.0.1", 0), old)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                     daemon=True).start()
    early = [socket.create_connection(("127.0.0.1", port), timeout=10) for _ in range(6)]
    later = sessions.create_session(LEGACY, Listener([]))
    try:
        time.sleep(0.3)
        old.closed = True
        httpd.shutdown()
        httpd.server_close()
        answers = []
        listing = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list",
                              "params": {"_meta": _meta()}}).encode()
        session = f"Mcp-Session-Id: {later.id}\r\nMCP-Protocol-Version: {LEGACY}"
        requests = [
            _post_head([f"Content-Length: {len(_DISCOVER)}"]) + b"\r\n\r\n" + _DISCOVER,
            f"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nAccept: text/event-stream\r\n"
            f"{session}\r\n\r\n".encode(),
            f"DELETE /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n{session}\r\n\r\n".encode(),
            _post_head([f"Content-Length: {len(listing)}"]).replace(
                b"server/discover", b"tools/list") + b"\r\n\r\n" + listing,
            # A preflight and a verb the endpoint refuses are answers too.
            b"OPTIONS /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
            b"HEAD /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        ]
        for sock, request in zip(early, requests):
            sock.sendall(request)
            chunks = []
            while chunk := sock.recv(65536):
                chunks.append(chunk)
            answers.append(b"".join(chunks))
        for position, answer in enumerate(answers):
            assert answer.split(b" ", 2)[1] == b"503", answer[:300]
            if position != 5:  # a HEAD answer has no body to carry the reason
                assert STOPPED_MESSAGE.encode() in answer, answer[:600]
        assert b'"id": 1' in answers[0], answers[0][-300:]
        assert b"stale_tool" not in answers[3], answers[3][-300:]
        assert sessions.get_session(later.id) is later, "an old connection ended a later session"
        assert not later._streams, "an old connection opened a stream on a later session"
    finally:
        for sock in early:
            sock.close()
        sessions.delete_session(later.id)


@pytest.mark.parametrize("verb", ["GET", "DELETE", "POST", "OPTIONS", "HEAD", "PUT", "PATCH", "TRACE"])
def test_a_path_that_is_not_the_endpoint_is_404_whether_or_not_the_run_stopped(mcp_module, verb):
    """Every verb orders its refusals the same way: a path nothing serves is
    404, running or stopped, and only the endpoint's own path tells a stopped
    run's 503. OPTIONS and the verbs the endpoint refuses once answered 503
    for a path the run never served, where GET, DELETE and POST said 404."""
    from blender_addon.mcp.listener import Listener  # noqa: PLC0415

    listener = Listener([])
    httpd = mcp_module.MCPHTTPServer(("127.0.0.1", 0), listener)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.05},
                     daemon=True).start()
    try:
        def status(path):
            with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
                sock.sendall(f"{verb} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\n"
                             "Content-Length: 0\r\nConnection: close\r\n\r\n".encode())
                data = b""
                while chunk := sock.recv(65536):
                    data += chunk
            return int(data.split(b" ", 2)[1])

        assert status("/elsewhere") == 404, f"{verb} /elsewhere while running"
        listener.closed = True
        assert status("/elsewhere") == 404, f"{verb} /elsewhere after Stop"
        if verb != "POST":  # a POST needs a body to get as far as the stop; test above
            assert status("/mcp") == 503, f"{verb} /mcp after Stop"
    finally:
        httpd.shutdown()
        httpd.server_close()


@pytest.mark.parametrize("accept, served", [
    ("application/json;q=0", False),
    ("application/json;q=0, */*", False),
    ("*/*;q=0", False),
    ("application/*;q=0, text/event-stream", False),
    ("application/json;q=nope", False),
    ("application/json;q=2", False),
    ("application/json;q=0.5", True),
    ("APPLICATION/JSON", True),
    ("text/html, application/*", True),
    ("*/*", True),
    ("text/event-stream, application/json ; q=0.1", True),
])
def test_a_weight_of_zero_refuses_a_media_type(server, accept, served):
    """An Accept range weighted 0 says the type is not acceptable, and the most
    specific range that matches decides (RFC 9110 12.4.2, 12.5.1)."""
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                        extra={"Accept": accept})
    assert reply.status == (200 if served else 406), (accept, reply.status, reply.raw[:200])


@pytest.mark.parametrize("accept", ["application/json, text/event-stream;q=0",
                                    "application/json, */*", "application/json, text/*"])
def test_listen_needs_event_streams_named_as_acceptable(server, accept):
    conn, response = _open_listen(server, 9, {"notifications": {}}, accept=accept)
    try:
        assert response.status == 406, (accept, response.status)
    finally:
        conn.close()


@pytest.mark.parametrize("params", [None, [], [1], "x", 0, True])
def test_params_that_are_not_an_object_are_an_invalid_request(server, params):
    """JSON-RPC's params is a structured value when present, null included:
    refused as the envelope (-32600, 400) with the id, not read as absent."""
    message = {"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": params}
    reply = post_raw(server, message, headers={"MCP-Protocol-Version": MODERN,
                                               "Mcp-Method": "tools/list"})
    assert reply.status == 400, reply.raw[:300]
    assert reply.error["code"] == -32600 and reply.json.get("id") == 4, reply.json


@pytest.mark.parametrize("method, name", [("tools/call", "_gate_echo"),
                                          ("prompts/get", "run_simulation")])
def test_null_arguments_are_refused_and_absent_ones_are_none(server, echo_tool, method,
                                                             name):
    """`arguments` is an object when present: null is refused (-32602), not
    read as empty; left out, the call runs with no arguments."""
    refused = post_modern(server, {"jsonrpc": "2.0", "id": 5, "method": method,
                                   "params": {"name": name, "arguments": None}})
    assert refused.status == 400 and refused.error["code"] == INVALID_PARAMS, refused.raw[:300]
    assert "'arguments' must be an object" in refused.error["message"]
    served = post_modern(server, {"jsonrpc": "2.0", "id": 6, "method": method,
                                  "params": {"name": name}})
    assert served.status == 200, served.raw[:300]
    served.result


@pytest.mark.parametrize("verb", ["POST", "GET", "DELETE", "OPTIONS"])
@pytest.mark.parametrize("target, refused", [
    ("http://rebind.example/mcp", True), ("http://rebind.example:{port}/mcp", True),
    ("http://127.0.0.1:{port}/mcp", False), ("http://localhost/mcp", False)])
def test_an_absolute_form_target_is_held_to_the_host_rule(server, verb, target, refused):
    """`POST http://name/mcp` names its authority in place of Host (RFC 9112
    3.2.2): a foreign one is refused like a foreign Host, a loopback one served."""
    body = _DISCOVER if verb == "POST" else b""
    head = [f"{verb} {target.format(port=server)} HTTP/1.1", "Host: 127.0.0.1",
            "Content-Type: application/json", "Accept: application/json",
            f"MCP-Protocol-Version: {MODERN}", "Mcp-Method: server/discover",
            f"Content-Length: {len(body)}"]
    status, text = _raw_exchange(server, "\r\n".join(head).encode(), body)
    if refused:
        assert status == 403 and b"Request target not allowed" in text, (status, text[:200])
    else:
        assert status in (200, 204, 405), (status, text[:200])


# ------------------------------------------------- pass 24: wire settlements


def _refusal(status: int, body: bytes, expected: int) -> dict:
    """The JSON-RPC error of a refusal with no id, at *expected* status."""
    assert status == expected, (status, body[:300])
    payload = json.loads(body)
    assert "id" not in payload and payload["jsonrpc"] == "2.0", payload
    return payload["error"]


@pytest.mark.parametrize("content_type", [
    None, "", "text/plain", "application/x-www-form-urlencoded",
    "application/json-seq", "application/jsonx", "text/json",
    "application/json; charset=latin-1", 'application/json; charset="utf-16"'])
def test_a_body_not_declared_json_is_415(server, content_type):
    """RFC 9110 15.5.16: a body in a format the endpoint does not take is
    refused 415, here with the transport's JSON-RPC error and no id."""
    extra = {"Content-Type": content_type}
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 7, "method": "server/discover"},
                        extra=extra)
    error = _refusal(reply.status, reply.raw, 415)
    assert error["code"] == INVALID_REQUEST, error


@pytest.mark.parametrize("content_type", [
    "application/json", "Application/JSON", "application/json; charset=utf-8",
    'application/json;charset="UTF-8"', "application/json; charset=utf8",
    "application/json; profile=x"])
def test_a_body_declared_json_is_served(server, content_type):
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 7, "method": "server/discover"},
                        extra={"Content-Type": content_type})
    assert reply.status == 200, reply.raw[:300]
    reply.result


@pytest.mark.parametrize("where", ["id", "argument", "member name", "progress token"])
def test_an_unpaired_surrogate_is_an_invalid_request_without_its_id(server, where):
    """`"\\ud800"` is valid JSON syntax but no character: it cannot be echoed
    as UTF-8, so the message is refused (-32600) and nothing of it echoed."""
    request_id = '"\\ud800x"' if where == "id" else "9"
    arguments = '{"value": "\\udfff"}' if where == "argument" else "{}"
    if where == "member name":
        arguments = '{"\\ud800": 1}'
    meta = json.dumps(_meta())[:-1]
    if where == "progress token":
        meta += ', "progressToken": "\\ud800"'
    body = (f'{{"jsonrpc": "2.0", "id": {request_id}, "method": "tools/call", '
            f'"params": {{"name": "_gate_echo", "arguments": {arguments}, '
            f'"_meta": {meta}}}}}}}').encode()
    reply = post_raw(server, body, headers={
        "MCP-Protocol-Version": MODERN, "Mcp-Method": "tools/call",
        "Mcp-Name": "_gate_echo"})
    error = _refusal(reply.status, reply.raw, 400)
    assert error["code"] == INVALID_REQUEST and "surrogate" in error["message"], error
    assert b"\\ud800" not in reply.raw and b"\\udfff" not in reply.raw


def test_a_surrogate_pair_is_text_and_is_echoed(server):
    """A pair spelled as two escapes is one character, and the id comes back."""
    body = (b'{"jsonrpc": "2.0", "id": "\\ud83d\\ude00", "method": "server/discover", '
            b'"params": {"_meta": ' + json.dumps(_meta()).encode() + b'}}')
    reply = post_raw(server, body, headers={
        "MCP-Protocol-Version": MODERN, "Mcp-Method": "server/discover"})
    assert reply.status == 200 and reply.json["id"] == "\U0001F600", reply.raw[:300]


def test_a_method_header_outside_visible_ascii_is_a_header_error(server):
    """Mcp-Method has no Base64 form (the sentinel is defined for Mcp-Name and
    Mcp-Param-* only), and a value of other characters is refused -32020 even
    when the parser's Latin-1 reading of it equals the body's method."""
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "é",
                       "params": {"_meta": _meta()}}).encode()
    head = ("POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\n"
            f"Accept: application/json\r\nMCP-Protocol-Version: {MODERN}\r\n"
            f"Content-Length: {len(body)}\r\n").encode() + b"Mcp-Method: \xe9"
    status, text = _raw_exchange(server, head, body)
    error = json.loads(text)["error"]
    assert status == 400 and error["code"] == HEADER_MISMATCH, (status, text[:300])


def test_a_method_header_in_the_base64_form_is_not_decoded(server):
    encoded = "=?base64?" + base64.b64encode(b"tools/list").decode() + "?="
    reply = post_modern(server, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
                        extra={"Mcp-Method": encoded})
    assert reply.status == 400 and reply.error["code"] == HEADER_MISMATCH, reply.raw[:300]


@pytest.mark.parametrize("lines", [
    ["X-Note: one", " two"],          # obs-fold
    ["X-Note: one", "\ttwo"],         # obs-fold with a tab
    ["Host : 127.0.0.1"],             # space before the colon
    ["not a field"],                  # no colon: the parser stops reading fields
    ["X(Note): one"],                 # a name that is not a token
], ids=["obs-fold", "obs-fold-tab", "space-before-colon", "no-colon", "bad-name"])
def test_a_malformed_header_section_is_400(server, lines):
    """RFC 9112 5.1/5.2: reject, never fold in or skip, a line the parser
    would read differently from a proxy in front of it."""
    head = _post_head(lines, len(_DISCOVER))
    status, text = _raw_exchange(server, head, _DISCOVER)
    error = _refusal(status, text, 400)
    assert error["code"] == INVALID_REQUEST, error


def test_a_first_header_line_that_is_folded_is_400(server):
    head = (b"POST /mcp HTTP/1.1\r\n leading: x\r\n"
            + _post_head([], len(_DISCOVER)).split(b"\r\n", 1)[1])
    status, text = _raw_exchange(server, head, _DISCOVER)
    _refusal(status, text, 400)


def test_a_nul_in_a_header_value_is_400(server):
    status, text = _raw_exchange(server, _post_head(["X-Note: a\0b"], len(_DISCOVER)),
                                 _DISCOVER)
    _refusal(status, text, 400)


@pytest.mark.parametrize("head, expected", [
    (b"GET /mcp HTTP/x.y", 400),                     # a version that is not one
    (b"GET /mcp HTTP/1.1 extra", 400),               # four words
    (b"BREW /mcp HTTP/1.1\r\nHost: 127.0.0.1", 501),  # a verb nobody defines
    (b"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n"
     + b"\r\n".join(b"X-%d: v" % i for i in range(101)), 431),  # too many fields
    (b"GET /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\nX-Long: " + b"v" * 70_000, 431),
    (b"GET /mcp", 505),                              # HTTP/0.9
], ids=["bad-version", "four-words", "unknown-verb", "too-many-fields",
        "long-line", "http-0.9"])
def test_the_base_classes_refusals_carry_json_not_html(server, head, expected):
    """Every refusal, the request-line and header-section ones the standard
    library sends included, is a status line and a JSON-RPC error body."""
    with socket.create_connection(("127.0.0.1", server), timeout=10) as sock:
        sock.sendall(head + b"\r\n\r\n")
        raw = b""
        while chunk := sock.recv(65536):
            raw += chunk
    assert raw.startswith(b"HTTP/1."), raw[:200]
    status = int(raw.split(b" ", 2)[1])
    headers, _, body = raw.partition(b"\r\n\r\n")
    assert b"content-type: application/json" in headers.lower(), headers
    _refusal(status, body, expected)


@pytest.mark.parametrize("verb, path, expected", [
    ("GET", "/mcp", 405), ("DELETE", "/mcp", 405), ("PUT", "/mcp", 405),
    ("POST", "/elsewhere", 404)])
def test_the_transports_own_refusals_carry_json(server, verb, path, expected):
    reply = _request(server, verb, path, b"{}" if verb in ("POST", "PUT") else None,
                     {"Content-Type": "application/json"})
    assert reply.headers.get("Content-Type") == "application/json", reply.headers
    _refusal(reply.status, reply.raw, expected)


def test_a_head_refusal_has_no_body(server):
    """RFC 9110 9.3.2: HEAD is answered with the headers only."""
    status, text = _raw_exchange(server, b"HEAD /mcp HTTP/1.1\r\nHost: 127.0.0.1")
    assert status == 405 and text == b"", (status, text)


def _open_session_get(port: int, session_id: str, accept: str | None) -> tuple:
    """(status, content type, body) of a session GET, its stream left at once."""
    headers = {"Mcp-Session-Id": session_id}
    if accept is not None:
        headers["Accept"] = accept
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", "/mcp", headers=headers)
        response = conn.getresponse()
        kind = response.getheader("Content-Type")
        body = b"" if kind == "text/event-stream" else response.read()
        return response.status, kind, body
    finally:
        conn.close()


@pytest.mark.parametrize("accept, served", [
    ("text/event-stream", True), (None, True), ("*/*", True), ("text/*", True),
    ("application/json", False), ("text/event-stream;q=0", False)])
def test_a_session_get_refuses_only_a_client_that_cannot_read_the_stream(
        server, accept, served):
    """The stream exists, so a GET whose Accept excludes it is 406 (RFC 9110
    15.5.7), not the 405 that the revisions give to mean "no stream here"; an
    absent Accept or a range covering it admits the stream."""
    _, session_id = _initialize(server)
    try:
        status, kind, body = _open_session_get(server, session_id, accept)
        if served:
            assert status == 200 and kind == "text/event-stream", (status, kind, body)
        else:
            error = _refusal(status, body, 406)
            assert "text/event-stream" in error["message"], error
    finally:
        _request(server, "DELETE", "/mcp", None, {"Mcp-Session-Id": session_id})


# The methods of capabilities this server does not declare: resources is
# declared with subscribe false, and completions and logging not at all.
_UNOFFERED = [("resources/subscribe", {"uri": "blender://scene/current"}),
              ("resources/unsubscribe", {"uri": "blender://scene/current"}),
              ("completion/complete", {"ref": {"type": "ref/prompt", "name": "run_simulation"},
                                       "argument": {"name": "backend", "value": "s"}}),
              ("logging/setLevel", {"level": "info"})]


@pytest.mark.parametrize("method, params", _UNOFFERED)
def test_a_method_of_an_undeclared_capability_is_method_not_found(server, method, params):
    """Neither a success nor an empty answer: a client that called one anyway
    learns it is not there, in each era's way (modern 404, legacy 200)."""
    modern = post_modern(server, {"jsonrpc": "2.0", "id": 3, "method": method,
                                  "params": dict(params)})
    assert modern.status == 404 and modern.error["code"] == METHOD_NOT_FOUND, modern.raw[:300]
    _, session_id = _initialize(server)
    legacy = post_legacy(server, {"jsonrpc": "2.0", "id": 4, "method": method,
                                  "params": dict(params)}, session_id)
    assert legacy.status == 200 and legacy.error["code"] == METHOD_NOT_FOUND, legacy.raw[:300]
    assert legacy.json["id"] == 4


def test_listen_acknowledges_no_resource_subscription(server, mcp_module):
    """subscribe is false, so a listen naming a resource is acknowledged with
    an empty filter: nothing it asked for will be sent."""
    conn, response = _open_listen(server, 5, {"notifications": {
        "resourceSubscriptions": ["blender://scene/current"], "toolsListChanged": True}})
    try:
        assert response.status == 200
        ack = _next_event(response)
        assert ack["method"] == "notifications/subscriptions/acknowledged", ack
        assert ack["params"]["notifications"] == {}, ack
    finally:
        conn.close()


# ----------------------------------------------- the shape of `_meta` and identity


def post_raw_legacy_style(port, params):
    _, session_id = _initialize_as(port, LEGACY_NEWEST)
    return post_legacy(
        port,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": params},
        session_id,
    )


@pytest.mark.parametrize("meta", [5, "x", [1], True])
def test_a_legacy_meta_that_is_not_an_object_is_invalid_params(server, meta):
    """``request_meta`` reads such a member as absent, which served the
    request as if the client had sent none."""
    reply = post_raw_legacy_style(server, {"_meta": meta})
    assert reply.error["code"] == INVALID_PARAMS


@pytest.mark.parametrize("token", [[], {}, 1.5, True, None])
def test_a_progress_token_of_another_type_is_refused_for_every_method(server, token):
    reply = post_raw_legacy_style(server, {"_meta": {"progressToken": token}})
    assert reply.error["code"] == INVALID_PARAMS
    modern = post_modern(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list",
         "params": {"_meta": dict(_meta(), progressToken=token)}},
    )
    assert modern.status == 400
    assert modern.error["code"] == INVALID_PARAMS


@pytest.mark.parametrize("token", [0, "", "abc"])
def test_a_progress_token_of_a_served_type_is_accepted_for_every_method(server, token):
    assert post_raw_legacy_style(server, {"_meta": {"progressToken": token}}).result


@pytest.mark.parametrize(
    "change",
    [
        {"io.modelcontextprotocol/clientInfo": 5},
        {"io.modelcontextprotocol/clientInfo": {}},
        {"io.modelcontextprotocol/clientInfo": {"name": "gate"}},
        {"io.modelcontextprotocol/clientInfo": {"name": 1, "version": "1"}},
        {"io.modelcontextprotocol/clientInfo": {"name": "g", "version": "1", "title": 2}},
        {"io.modelcontextprotocol/logLevel": "loud"},
        {"io.modelcontextprotocol/logLevel": 3},
        {"io.modelcontextprotocol/clientCapabilities": {"roots": 5}},
        {"io.modelcontextprotocol/clientCapabilities": {"sampling": []}},
    ],
)
def test_a_modern_meta_member_of_the_wrong_shape_is_refused(server, change):
    reply = post_modern(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list",
         "params": {"_meta": dict(_meta(), **change)}},
    )
    assert reply.status == 400
    assert reply.error["code"] == INVALID_PARAMS


@pytest.mark.parametrize(
    "change",
    [
        {"io.modelcontextprotocol/clientInfo": {"name": "g", "version": "1", "title": "G"}},
        {"io.modelcontextprotocol/logLevel": "debug"},
        {"io.modelcontextprotocol/clientCapabilities": {"roots": {}, "experimental": {"x": 1}}},
    ],
)
def test_a_modern_meta_member_of_the_right_shape_is_accepted(server, change):
    reply = post_modern(
        server,
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list",
         "params": {"_meta": dict(_meta(), **change)}},
    )
    assert reply.status == 200


@pytest.mark.parametrize(
    ("member", "value"),
    [
        ("clientInfo", {}),
        ("clientInfo", {"name": "gate"}),
        ("clientInfo", {"name": 1, "version": "1"}),
        ("capabilities", {"roots": 5}),
        ("capabilities", {"elicitation": "yes"}),
    ],
)
def test_an_initialize_with_a_malformed_identity_or_capabilities_mints_no_session(
    server, member, value
):
    params = {"protocolVersion": LEGACY_NEWEST, "capabilities": {},
              "clientInfo": {"name": "gate", "version": "1.0"}}
    params[member] = value
    reply = post_raw(server, {"jsonrpc": "2.0", "id": 1, "method": "initialize",
                              "params": params})
    assert reply.error["code"] == INVALID_PARAMS
    assert not reply.headers.get("Mcp-Session-Id")


def _send_and_read(port: int, request: bytes, *, half_close: bool = True) -> tuple:
    with socket.create_connection(("127.0.0.1", port), timeout=20) as sock:
        sock.sendall(request)
        if half_close:
            sock.shutdown(socket.SHUT_WR)
        raw = b""
        while data := sock.recv(65536):
            raw += data
    status = int(raw.split(b" ", 2)[1])
    return status, raw.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in raw else b""


def _message(body: bytes) -> str:
    return json.loads(body)["error"]["message"]


def test_a_body_shorter_than_its_content_length_is_refused_as_truncated(server):
    half = _DISCOVER[: len(_DISCOVER) // 2]
    request = _post_head([], length=len(_DISCOVER)) + b"\r\n\r\n" + half
    status, body = _send_and_read(server, request)
    assert status == 400
    assert _message(body).startswith("Truncated body: Content-Length says")
    # whole, the same request is served
    status, _ = _raw_exchange(server, _post_head([], length=len(_DISCOVER)), _DISCOVER)
    assert status == 200


def test_a_body_that_stops_arriving_is_a_408_at_the_read_limit(server, mcp_module, monkeypatch):
    monkeypatch.setattr(mcp_module, "_REQUEST_READ_SECONDS", 0.4)
    request = _post_head([], length=len(_DISCOVER)) + b"\r\n\r\n" + _DISCOVER[:5]
    status, body = _send_and_read(server, request, half_close=False)
    assert status == 408
    assert "did not arrive within" in _message(body)


def _time_until_dropped(port: int, first: bytes, limit: float = 8.0) -> float:
    """Seconds until the server closes a connection that sent *first* and no more."""
    started = time.monotonic()
    with socket.create_connection(("127.0.0.1", port), timeout=limit) as sock:
        sock.sendall(first)
        try:
            while sock.recv(65536):
                pass
        except socket.timeout:
            return limit
    return time.monotonic() - started


def test_a_client_that_stops_in_the_header_section_is_dropped_at_the_header_bound(
        server, mcp_module, monkeypatch):
    # A client that connects and sends nothing, or stops inside its headers,
    # holds one of the connection slots; it is let go at the header bound,
    # while a client that finished its headers keeps the longer body bound.
    monkeypatch.setattr(mcp_module, "_HEADER_READ_SECONDS", 0.5)
    monkeypatch.setattr(mcp_module, "_REQUEST_READ_SECONDS", 6.0)
    assert _time_until_dropped(server, b"") < 3.0
    assert _time_until_dropped(server, b"POST /mcp HTTP/1.1\r\nHost: 127.0.0.1\r\n") < 3.0
    body_stalled = _post_head([], length=len(_DISCOVER)) + b"\r\n\r\n" + _DISCOVER[:5]
    assert _time_until_dropped(server, body_stalled, limit=3.0) >= 3.0


def _size_line(total: int) -> bytes:
    """A chunk-size line of *total* bytes, CRLF included, for the discover body."""
    size = f"{len(_DISCOVER):x}".encode()
    return size + b";" + b"x" * (total - len(size) - 3) + b"\r\n"


def test_a_chunk_size_line_of_exactly_its_limit_is_read_and_one_byte_more_is_not(server, mcp_module):
    limit = mcp_module._MAX_CHUNK_LINE_BYTES
    head = _post_head(["Transfer-Encoding: chunked"]) + b"\r\n\r\n"
    tail = _DISCOVER + b"\r\n0\r\n\r\n"
    status, _ = _send_and_read(server, head + _size_line(limit) + tail)
    assert status == 200
    status, body = _send_and_read(server, head + _size_line(limit + 1) + tail)
    assert status == 400
    assert "chunk-size line is over" in _message(body)


def _trailer_lines(*sizes: int) -> bytes:
    return b"".join(b"X-T: " + b"y" * (n - 7) + b"\r\n" for n in sizes)


def test_a_trailer_section_is_bounded_as_a_whole_and_by_its_line(server, mcp_module):
    limit = mcp_module._MAX_TRAILER_BYTES
    head = _post_head(["Transfer-Encoding: chunked"]) + b"\r\n\r\n"

    def request(trailer: bytes) -> bytes:
        return head + f"{len(_DISCOVER):x}".encode() + b"\r\n" + _DISCOVER + b"\r\n0\r\n" + trailer + b"\r\n"

    # at the limit, in one line and in two: read
    for sizes in ((limit,), (limit // 2, limit // 2)):
        status, _ = _send_and_read(server, request(_trailer_lines(*sizes)))
        assert status == 200, sizes
    # one byte over, in two lines: the section is refused with 431
    status, body = _send_and_read(server, request(_trailer_lines(limit // 2, limit // 2 + 1)))
    assert status == 431
    assert "trailer section is over" in _message(body)
    # many lines under the line limit, over it together
    status, body = _send_and_read(server, request(_trailer_lines(5000, 5000)))
    assert status == 431
    # one line over the limit: refused as a line, with 431
    status, body = _send_and_read(server, request(_trailer_lines(limit + 1)))
    assert status == 431
    assert "trailer line is over" in _message(body)


def test_the_chunks_together_are_bounded_by_the_body_limit(server, mcp_module):
    limit = mcp_module._MAX_POST_BYTES
    head = _post_head(["Transfer-Encoding: chunked"]) + b"\r\n\r\n"
    # a size past the limit is refused before any of it is read
    status, body = _send_and_read(server, head + f"{limit + 1:x}".encode() + b"\r\n", half_close=False)
    assert status == 400
    assert "Request body too large" in _message(body)
    # two chunks that are over it together: the second is the refused one
    first = 1024
    request = (head + f"{first:x}".encode() + b"\r\n" + b" " * first + b"\r\n"
               + f"{limit - first + 1:x}".encode() + b"\r\n")
    status, body = _send_and_read(server, request, half_close=False)
    assert status == 400
    assert "Request body too large" in _message(body)
    # a chunk of exactly the limit is not refused for its size
    request = head + f"{limit:x}".encode() + b"\r\n" + b" " * limit + b"\r\n0\r\n\r\n"
    status, body = _send_and_read(server, request)
    assert "too large" not in _message(body)


# ---------------------------------------- Host, Origin and list-field edges


@pytest.mark.parametrize("host", [
    "localhost#evil.example", "localhost?x=1", "localhost/mcp", "lo\tcalhost",
    "localhost:\t80", "localhost:65536", "localhost:+80", "127.0.0.1:8 0",
    "[::1]x", "::1", "localhost.", "127.0.0.1,evil.example",
])
def test_a_host_value_that_is_not_a_loopback_authority_is_refused(server, host):
    """Only ``host[:port]`` is a Host. A URL parser cut the value at a ``#``,
    ``?`` or ``/`` and dropped a tab, so ``localhost#evil.example`` read as
    ``localhost`` and was served."""
    others = [f for f in _STANDARD if f[0] != "Host"]
    got, text = _lines(server, [("Host", host)] + others)
    assert got == 403 and "Host not allowed" in text, (host, got, text)


@pytest.mark.parametrize("host", [
    "localhost", "LocalHost:8080", "127.0.0.1", "127.0.0.1:0", "127.0.0.1:65535",
    "[::1]", "[::1]:3000", "localhost:",
])
def test_a_loopback_authority_is_served(server, host):
    others = [f for f in _STANDARD if f[0] != "Host"]
    got, text = _lines(server, [("Host", host)] + others)
    assert got == 200, (host, got, text)


@pytest.mark.parametrize("origin", [
    "http://localhost/x", "http://localhost?x", "http://localhost#x", "//localhost",
    "ftp://localhost", "file://localhost", "null", "http://localhost:99999",
    "http://localhost@evil.example", "http://[::1]x",
])
def test_an_origin_that_is_not_scheme_and_loopback_authority_is_refused(server, origin):
    """An Origin is ``scheme://host[:port]`` and nothing after it, over http or https."""
    got, text = _lines(server, [("Origin", origin)] + _STANDARD)
    assert got == 403 and "Origin not allowed" in text, (origin, got, text)


@pytest.mark.parametrize("origin", [
    "http://localhost", "https://localhost:8443", "HTTP://LOCALHOST:80",
    "http://127.0.0.1:3000", "http://[::1]:3000",
])
def test_a_loopback_origin_is_served(server, origin):
    got, text = _lines(server, [("Origin", origin)] + _STANDARD)
    assert got == 200, (origin, got, text)


@pytest.mark.parametrize("lines", [
    ["", "identity"], ["identity", ""], ["identity, identity"], [","], ["identity,"],
    [",identity"], ["identity", "IDENTITY"],
])
def test_empty_and_repeated_identity_content_encoding_is_identity(server, lines):
    """RFC 9110 5.6.1.2: a recipient ignores an empty list element, and
    ``identity`` named twice is still no coding."""
    plain = [f for f in _STANDARD]
    got, text = _lines(server, plain + [("Content-Encoding", v) for v in lines])
    assert got == 200, (lines, got, text)


@pytest.mark.parametrize("lines", [["100-continue", "100-continue"], ["", "100-continue"],
                                   [",100-continue"], ["100-Continue, 100-continue"]])
def test_empty_and_repeated_expect_100_continue_is_one_expectation(server, lines):
    got, text = _lines(server, _STANDARD + [("Expect", v) for v in lines])
    assert got == 100, (lines, got, text)


@pytest.mark.parametrize("lines", [[""], ["100-continue", "200-ok"], ["200-ok"]])
def test_any_other_expectation_is_refused(server, lines):
    got, text = _lines(server, _STANDARD + [("Expect", v) for v in lines])
    assert got == 417, (lines, got, text)


@pytest.mark.parametrize("value, ok", [
    ('application/json; x="a;charset=latin1"', True),
    ('application/json; x="a\\";charset=latin1"', True),
    ('application/json; charset="utf-8"', True),
    ('application/json; charset="utf-8', False),
    ('application/json; charset=utf-8"', False),
    ("application/json; charset='utf-8'", False),
    ('application/json; charset="latin1"; x="a;charset=utf-8"', False),
    # A closed quoted string ends: what follows its semicolon is a parameter.
    ('application/json; x="a"; charset=latin1', False),
    ('application/json; x="a"; charset=utf-8', True),
])
def test_content_type_parameters_are_read_as_quoted_strings(server, value, ok):
    """A semicolon inside a quoted parameter value does not start a parameter,
    and a charset's quotes are a pair."""
    others = [f for f in _STANDARD if f[0] != "Content-Type"]
    got, text = _lines(server, others + [("Content-Type", value)])
    assert got == (200 if ok else 415), (value, got, text)


@pytest.mark.parametrize("verb", ["GET", "DELETE", "OPTIONS", "PUT", "PATCH", "TRACE", "HEAD", "POST"])
def test_every_verb_answers_a_path_that_is_not_the_endpoint_with_404(server, verb):
    """GET and DELETE said 404 for another path, while OPTIONS answered 204 (a
    preflight for a path nothing serves) and the verbs the transport does not
    define said 405 for it. ``OPTIONS *`` is the one target of the server as a
    whole."""
    fields = [("Host", "127.0.0.1"), ("Content-Type", "application/json")]
    for path in ("/other", "/MCP", "/mcp%2F"):
        head = f"{verb} {path} HTTP/1.1\r\n" + "".join(f"{k}: {v}\r\n" for k, v in fields)
        client = socket.create_connection(("127.0.0.1", server), timeout=10)
        try:
            client.sendall(f"{head}Content-Length: 0\r\n\r\n".encode())
            data = b""
            while chunk := client.recv(65536):
                data += chunk
        finally:
            client.close()
        assert int(data.split()[1]) == 404, (verb, path, data[:80])
    reply = _request(server, "OPTIONS", "*", None, {})
    assert reply.status == 204, reply.status
