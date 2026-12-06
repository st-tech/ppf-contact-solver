# File: scenarios/bl_mcp_legacy_era.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The initialize protocol era (2025-11-25 and 2025-06-18), against a real
# Blender.
#
# One endpoint answers two eras, and a request selects its era by its own
# shape. An initialize-era client sends no ``params._meta``: it opens with an
# ``initialize`` request, which negotiates 2025-11-25 or 2025-06-18, is handed
# an ``Mcp-Session-Id``, and names that session on every later request, on a
# GET event stream and on the DELETE that ends it. That whole path is invisible to the modern-era scenarios,
# which never mint a session and are answered 405 on both verbs.
#
# The host-side gate in ``addon_host_tests/_mcp_protocol_.py`` drives the
# handshake, the session-bound follow-up and the DELETE with ``bpy`` stubbed.
# This scenario covers what only a real Blender can show: the same rules with
# every handler registered and a populated tool registry, plus the GET event
# stream, which the gate does not open at all.
#
# The event stream is read on a raw socket rather than through urllib. The
# server pushes nothing and paces its keep-alive comments a full interval
# apart, so the first body byte is one keep-alive interval away while the
# response head arrives at once. Reading the head with a short socket timeout
# and closing establishes that the stream opened, and cannot stall the driver.
#
# Assertions:
#   A. ``initialize_mints_a_session`` -- the handshake answers 200, echoes its
#      id, reports protocolVersion 2025-11-25 (the version it asked for) with
#      the three capabilities, the server identity and the instructions, and
#      mints an Mcp-Session-Id header.
#   B. ``session_header_admits_a_follow_up`` -- tools/list carrying only that
#      header, with no _meta and no version header, is served the real tool
#      registry.
#   C. ``legacy_results_carry_no_modern_fields`` -- no legacy result carries
#      resultType, ttlMs or cacheScope, which the 2025-06-18 schema has no
#      place for, including on the two methods that are cacheable in the
#      modern era. (The 2025-11-25 schema has no place for them either.)
#   D. ``get_opens_a_legacy_event_stream`` -- a GET naming the session with
#      Accept: text/event-stream answers 200 with a text/event-stream body.
#   E. ``delete_ends_the_session`` -- DELETE naming the session answers 204,
#      after which a request naming the same id is answered 404, the status
#      that tells an initialize-era client to open a new session.
#   F. ``request_without_session_or_meta_is_refused`` -- a request that is
#      neither session-bound nor self-describing is refused by name, and the
#      message says which of the two to send.
#   G. ``discover_answers_without_a_session`` -- server/discover is served
#      with no session, names both eras, and mints nothing. Unlike every other
#      method here its result IS a modern result, carrying resultType and the
#      caching hints: the method exists only in 2026-07-28, so there is no
#      legacy shape for it to take.
#   H. ``older_revision_still_negotiates`` -- an initialize asking for
#      2025-06-18 is answered with 2025-06-18 and a session.
#   I. ``unserved_version_gets_the_newest`` -- an initialize asking for a
#      version this era does not serve (2024-11-05) is answered with
#      2025-11-25, which is how negotiation in this era works.
#   J. ``ping_answers_empty`` -- ping, which this era defines and 2026-07-28
#      removed, answers an empty result on a session.
#   K. ``unknown_resource_is_32002`` -- a resources/read of a URI the server
#      does not serve is -32002 naming the URI, the code this era defines,
#      with HTTP 200.
#   L. ``method_errors_travel_with_200`` -- an unknown method on a session is
#      -32601 with HTTP 200: this era fixes no status for a method's own error,
#      and its clients read any non-2xx answer as a transport failure.
#   M. ``bad_version_header_is_400`` -- a version header naming no version the
#      server negotiates is refused with 400.
#   N. ``ended_session_stream_is_404`` -- a GET naming the ended session is
#      404 too, not the 405 of a GET naming none.
#   O. ``malformed_initialize_mints_nothing`` -- an initialize missing
#      protocolVersion, capabilities and clientInfo is -32602 and mints no
#      session.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. It drives the addon's in-process MCP server and never asks the solver to
# step, so nothing in it is backend-specific. A rig run against a CPU build
# passed it, and that run is the evidence this line rests on.
BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
# Declaring it here rather than returning a pass from run() keeps a
# scenario that never executed from being counted as one that passed.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def legacy_header(resp, name):
    # RFC 9110 field names are case-insensitive, so a response header is
    # never matched by its exact spelling.
    lowered = name.lower()
    for key, value in (resp.get("headers") or {}).items():
        if key.lower() == lowered:
            return value
    return ""


def legacy_post(url, body, session_id=None, version=None):
    # The initialize-era request shape: no params._meta, no
    # MCP-Protocol-Version header unless asked for, and the session id once
    # the handshake has minted one.
    headers = {"Content-Type": "application/json", "Accept": "application/json"}
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    if version:
        headers["MCP-Protocol-Version"] = version
    resp = mcp_post(url, body, headers)
    return mcp_parse(resp), resp


def legacy_initialize(url, version, request_id):
    env, resp = legacy_post(
        url,
        {
            "jsonrpc": "2.0",
            "id": request_id,
            "method": "initialize",
            "params": {
                "protocolVersion": version,
                "capabilities": {},
                "clientInfo": {"name": "bl_mcp_legacy_era", "version": "0.1"},
            },
        },
    )
    return env, resp, legacy_header(resp, "Mcp-Session-Id")


def legacy_modern_fields(payload):
    # The three members a 2025-06-18 client's schema does not admit.
    return sorted(
        key for key in ("resultType", "ttlMs", "cacheScope") if key in (payload or {})
    )


def legacy_stream_head(host, port, session_id, timeout=5.0):
    # Open the session event stream and read only the response head. The
    # stream stays open by design, so it is read on a raw socket with a
    # bounded timeout and closed immediately.
    request = (
        "GET /mcp HTTP/1.1\r\n"
        "Host: %s:%d\r\n"
        "Accept: text/event-stream\r\n"
        "Mcp-Session-Id: %s\r\n"
        "Connection: close\r\n"
        "\r\n"
    ) % (host, port, session_id)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(timeout)
    head = b""
    error = None
    try:
        sock.connect((host, port))
        sock.sendall(request.encode("ascii"))
        deadline = time.time() + timeout
        while b"\r\n\r\n" not in head and time.time() < deadline:
            try:
                chunk = sock.recv(4096)
            except Exception as exc:
                error = "recv: %s" % (exc,)
                break
            if not chunk:
                break
            head += chunk
    except Exception as exc:
        error = "%s: %s" % (type(exc).__name__, exc)
    finally:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except Exception:
            pass
        sock.close()

    text = head.decode("latin-1").split("\r\n\r\n", 1)[0]
    lines = text.split("\r\n")
    status = -1
    if lines and lines[0].startswith("HTTP/"):
        parts = lines[0].split(" ")
        if len(parts) > 1 and parts[1].isdigit():
            status = int(parts[1])
    headers = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    return {"status": status, "headers": headers, "error": error}


try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))

    # ----- A. the handshake mints a session -----------------------
    init_env, init_resp = legacy_post(
        url,
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": MCP_LEGACY_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "bl_mcp_legacy_era", "version": "0.1"},
            },
        },
    )
    session_id = legacy_header(init_resp, "Mcp-Session-Id")
    init_res = init_env.get("result") or {}
    init_ok, init_why = mcp_envelope_ok(init_env, 1, require_result_type=False)
    init_info = init_res.get("serverInfo") or {}
    mcp_check(
        result, "A_initialize_mints_a_session",
        init_resp["status"] == 200
        and init_ok
        and init_res.get("protocolVersion") == MCP_LEGACY_VERSION
        and {"tools", "resources", "prompts"} <= set(init_res.get("capabilities") or {})
        and bool(init_info.get("name"))
        and bool(init_info.get("version"))
        and bool(init_res.get("instructions"))
        and bool(session_id),
        {
            "status": init_resp["status"],
            "envelope_ok": init_ok,
            "why": init_why,
            "protocolVersion": init_res.get("protocolVersion"),
            "capabilities": sorted(init_res.get("capabilities") or {}),
            "serverInfo": init_info,
            "instructions_present": bool(init_res.get("instructions")),
            "session_id_minted": bool(session_id),
        },
    )

    # ----- B. the session id is what admits the next request ------
    tools_env, tools_resp = legacy_post(
        url,
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
        session_id=session_id,
    )
    tools_res = tools_env.get("result") or {}
    tools_ok, tools_why = mcp_envelope_ok(tools_env, 2, require_result_type=False)
    tool_names = [
        tool.get("name")
        for tool in (tools_res.get("tools") or [])
        if isinstance(tool, dict)
    ]
    mcp_check(
        result, "B_session_header_admits_a_follow_up",
        tools_resp["status"] == 200
        and tools_ok
        and len(tool_names) > 0
        and all(isinstance(name, str) and name for name in tool_names),
        {
            "status": tools_resp["status"],
            "envelope_ok": tools_ok,
            "why": tools_why,
            "tool_count": len(tool_names),
            "first_tools": sorted(name for name in tool_names if name)[:5],
        },
    )

    # ----- C. nothing modern rides along in this era --------------
    prompts_env, prompts_resp = legacy_post(
        url,
        {"jsonrpc": "2.0", "id": 3, "method": "prompts/list"},
        session_id=session_id,
    )
    prompts_res = prompts_env.get("result") or {}
    stray = {
        "initialize": legacy_modern_fields(init_res),
        "tools/list": legacy_modern_fields(tools_res),
        "prompts/list": legacy_modern_fields(prompts_res),
    }
    mcp_check(
        result, "C_legacy_results_carry_no_modern_fields",
        prompts_resp["status"] == 200
        and len(prompts_res.get("prompts") or []) > 0
        and not any(stray.values()),
        {
            "prompts_status": prompts_resp["status"],
            "prompt_count": len(prompts_res.get("prompts") or []),
            "stray_modern_fields": stray,
        },
    )

    # ----- D. the session event stream ----------------------------
    stream = legacy_stream_head("127.0.0.1", actual_port, session_id)
    content_type = stream["headers"].get("content-type", "")
    mcp_check(
        result, "D_get_opens_a_legacy_event_stream",
        stream["status"] == 200
        and content_type.split(";", 1)[0].strip() == "text/event-stream"
        and "no-cache" in stream["headers"].get("cache-control", ""),
        {
            "status": stream["status"],
            "content_type": content_type,
            "cache_control": stream["headers"].get("cache-control"),
            "read_error": stream["error"],
        },
    )

    # ----- E. DELETE ends it, and the id stops working ------------
    deleted = mcp_verb(url, "DELETE", {"Mcp-Session-Id": session_id})
    after_env, after_resp = legacy_post(
        url,
        {"jsonrpc": "2.0", "id": 4, "method": "tools/list"},
        session_id=session_id,
    )
    after_error = after_env.get("error") or {}
    mcp_check(
        result, "E_delete_ends_the_session",
        deleted["status"] == 204
        and after_resp["status"] == 404
        and after_error.get("code") == -32600,
        {
            "delete_status": deleted["status"],
            "reuse_status": after_resp["status"],
            "reuse_error": after_error,
        },
    )

    # ----- F. neither session-bound nor self-describing -----------
    bare_env, bare_resp = legacy_post(
        url, {"jsonrpc": "2.0", "id": 5, "method": "tools/list"}
    )
    bare_error = bare_env.get("error") or {}
    bare_message = bare_error.get("message") or ""
    mcp_check(
        result, "F_request_without_session_or_meta_is_refused",
        bare_resp["status"] == 400
        and bare_error.get("code") == -32600
        and "Mcp-Session-Id" in bare_message
        and MCP_LEGACY_VERSION in bare_message
        and MCP_PROTOCOL_VERSION in bare_message,
        {
            "status": bare_resp["status"],
            "code": bare_error.get("code"),
            "message": bare_message,
        },
    )

    # ----- G. discover, before the client knows the era -----------
    disc_env, disc_resp = legacy_post(
        url, {"jsonrpc": "2.0", "id": 6, "method": "server/discover"}
    )
    disc_res = disc_env.get("result") or {}
    versions = disc_res.get("supportedVersions") or []
    caps = disc_res.get("capabilities") or {}
    # server/discover is defined only by 2026-07-28, so unlike every other
    # method in this scenario its result is a modern result whatever era the
    # request was written in: there is no legacy shape for it to take. It must
    # still answer without a session, because a client calls it precisely when
    # it does not yet know what to send.
    mcp_check(
        result, "G_discover_answers_without_a_session",
        disc_resp["status"] == 200
        and MCP_LEGACY_VERSION in versions
        and MCP_PROTOCOL_VERSION in versions
        and {"tools", "resources", "prompts"} <= set(caps)
        and disc_res.get("resultType") == "complete"
        and isinstance(disc_res.get("ttlMs"), int)
        and disc_res.get("cacheScope") in ("public", "private")
        and not legacy_header(disc_resp, "Mcp-Session-Id"),
        {
            "status": disc_resp["status"],
            "versions": versions,
            "capabilities": sorted(caps),
            "resultType": disc_res.get("resultType"),
            "ttlMs": disc_res.get("ttlMs"),
            "cacheScope": disc_res.get("cacheScope"),
            "session_id_minted": bool(legacy_header(disc_resp, "Mcp-Session-Id")),
        },
    )

    # ----- H. the older revision is still negotiated ---------------
    old_env, old_resp, old_session = legacy_initialize(url, MCP_LEGACY_VERSIONS[1], 7)
    mcp_check(
        result, "H_older_revision_still_negotiates",
        old_resp["status"] == 200
        and (old_env.get("result") or {}).get("protocolVersion") == MCP_LEGACY_VERSIONS[1]
        and bool(old_session),
        {
            "status": old_resp["status"],
            "protocolVersion": (old_env.get("result") or {}).get("protocolVersion"),
            "session_id_minted": bool(old_session),
        },
    )

    # ----- I. an unserved version is answered with the newest ------
    new_env, new_resp, new_session = legacy_initialize(url, "2024-11-05", 8)
    mcp_check(
        result, "I_unserved_version_gets_the_newest",
        new_resp["status"] == 200
        and (new_env.get("result") or {}).get("protocolVersion") == MCP_LEGACY_VERSION
        and bool(new_session),
        {
            "status": new_resp["status"],
            "protocolVersion": (new_env.get("result") or {}).get("protocolVersion"),
        },
    )

    # ----- J. ping --------------------------------------------------
    ping_env, ping_resp = legacy_post(
        url, {"jsonrpc": "2.0", "id": 9, "method": "ping"}, session_id=new_session
    )
    mcp_check(
        result, "J_ping_answers_empty",
        ping_resp["status"] == 200 and ping_env.get("result") == {},
        {"status": ping_resp["status"], "envelope": ping_env},
    )

    # ----- K. the era's own resource-not-found code -----------------
    absent_uri = "blender://scene/absent"
    res_env, res_resp = legacy_post(
        url,
        {"jsonrpc": "2.0", "id": 10, "method": "resources/read",
         "params": {"uri": absent_uri}},
        session_id=new_session,
    )
    res_error = res_env.get("error") or {}
    mcp_check(
        result, "K_unknown_resource_is_32002",
        res_resp["status"] == 200
        and res_error.get("code") == -32002
        and (res_error.get("data") or {}).get("uri") == absent_uri,
        {"status": res_resp["status"], "error": res_error},
    )

    # ----- L. a method's own error travels with 200 -----------------
    unk_env, unk_resp = legacy_post(
        url, {"jsonrpc": "2.0", "id": 11, "method": "no/such/method"},
        session_id=new_session,
    )
    mcp_check(
        result, "L_method_errors_travel_with_200",
        unk_resp["status"] == 200
        and (unk_env.get("error") or {}).get("code") == -32601,
        {"status": unk_resp["status"], "error": unk_env.get("error")},
    )

    # ----- M. a version header naming no served version -------------
    bad_env, bad_resp = legacy_post(
        url, {"jsonrpc": "2.0", "id": 12, "method": "tools/list"},
        session_id=new_session, version="2024-11-05",
    )
    mcp_check(
        result, "M_bad_version_header_is_400",
        bad_resp["status"] == 400
        and (bad_env.get("error") or {}).get("code") == -32600,
        {"status": bad_resp["status"], "error": bad_env.get("error")},
    )

    # ----- N. the ended session's stream ----------------------------
    ended_get = mcp_verb(
        url, "GET", {"Accept": "text/event-stream", "Mcp-Session-Id": session_id}
    )
    mcp_check(
        result, "N_ended_session_stream_is_404",
        ended_get["status"] == 404,
        {"status": ended_get["status"]},
    )

    # ----- O. a malformed handshake ---------------------------------
    mal_env, mal_resp = legacy_post(
        url, {"jsonrpc": "2.0", "id": 13, "method": "initialize", "params": {}}
    )
    mcp_check(
        result, "O_malformed_initialize_mints_nothing",
        (mal_env.get("error") or {}).get("code") == -32602
        and not legacy_header(mal_resp, "Mcp-Session-Id"),
        {"status": mal_resp["status"], "error": mal_env.get("error")},
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
