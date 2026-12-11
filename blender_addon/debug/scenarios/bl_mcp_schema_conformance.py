# File: scenarios/bl_mcp_schema_conformance.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every message shape the running server sends, against the official schema
# of the revision it answers in.
#
# The host gate validates the same shapes against a stub registry. Only a real
# Blender serves the add-on's whole tool list, its real resource body and its
# real tool results, and those are what a client actually validates. So the
# driver captures one response of each kind in each era, and run() validates
# the capture on the host, because Blender's Python may lack jsonschema:
#
#   - 2026-07-28 (stateless): server/discover, tools/list, three tools/call
#     results (success, a refused argument, a tool that ran and failed),
#     resources/list, resources/templates/list, resources/read, prompts/list,
#     prompts/get of every prompt, the subscriptions/listen acknowledgment,
#     and the HeaderMismatch, UnsupportedProtocolVersion, unknown-method and
#     unknown-resource errors.
#   - 2025-11-25 and 2025-06-18 (one session each): initialize, the same list,
#     read and call results, ping, and the unknown-resource error, each
#     validated against THAT revision's schema.
#
# Assertions recorded by the driver (they need no schema):
#   A. ``every_request_was_answered`` -- each capture holds a JSON-RPC object.
#   B. ``initialize_echoes_each_legacy_version`` -- each legacy session was
#      negotiated at the version it asked for.
#   C. ``listen_acknowledges_first`` -- the first event of a listen stream is
#      the acknowledgment carrying the request id as its subscription id.
#
# Assertions added by run() on the host, when the schemas are available:
#   S. ``responses_validate_against_their_revision`` -- every capture
#      validates against its revision's schema.json definition.
#   U. ``every_default_validates_against_its_property`` -- every ``default``
#      in a tool's inputSchema passes the keywords beside it (a null default
#      on an integer property does not).
#   T. ``tool_schemas_are_valid_json_schema`` -- every tool's inputSchema (and
#      outputSchema, where declared) is valid against its dialect's
#      metaschema, 2020-12 by default.
#
# The schemas are upstream's, vendored in addon_host_tests/mcp_spec (see
# ``_mcp_schema``). On a host that cannot load them (no jsonschema), S and T
# are NOT reported as passed: they are left out of the checks and the run's
# notes say they did not run, and why.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _mcp_schema as schema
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

_VERSIONS = ("2026-07-28", "2025-11-25", "2025-06-18")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
result["captures"] = []

ABSENT_GROUP_UUID = "00000000-0000-4000-8000-00000000dead"


def capture(label, version, type_name, envelope):
    result["captures"].append(
        {"label": label, "version": version, "type": type_name, "instance": envelope}
    )
    return envelope


def legacy_call(url, method, params, request_id, session_id, version):
    body = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        body["params"] = params
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json, text/event-stream",
        "MCP-Protocol-Version": version,
    }
    if session_id:
        headers["Mcp-Session-Id"] = session_id
    resp = mcp_drive(pkg, url, body, headers)
    return mcp_parse(resp), resp


try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    result["phases"].append((time.time(), "mcp_started port=%d" % actual_port))
    MODERN = MCP_PROTOCOL_VERSION
    prompts = []

    # ----- 2026-07-28 -------------------------------------------------
    request_id = 1
    for method, params, type_name in (
        ("server/discover", None, "DiscoverResultResponse"),
        ("tools/list", None, "ListToolsResultResponse"),
        ("tools/call", {"name": "get_active_groups", "arguments": {}},
         "CallToolResultResponse"),
        ("tools/call", {"name": "get_active_groups", "arguments": {"undeclared": 1}},
         "CallToolResultResponse"),
        ("tools/call", {"name": "delete_group",
                        "arguments": {"group_uuid": ABSENT_GROUP_UUID}},
         "CallToolResultResponse"),
        ("resources/list", None, "ListResourcesResultResponse"),
        ("resources/templates/list", None, "ListResourceTemplatesResultResponse"),
        ("resources/read", {"uri": "blender://scene/current"},
         "ReadResourceResultResponse"),
        ("resources/read", {"uri": "blender://scene/absent"}, "JSONRPCErrorResponse"),
        ("prompts/list", None, "ListPromptsResultResponse"),
        ("no/such/method", None, "JSONRPCErrorResponse"),
    ):
        env, _ = mcp_call(pkg, url, method, params, request_id=request_id)
        capture("modern %s #%d" % (method, request_id), MODERN, type_name, env)
        if method == "tools/list":
            result["tools"] = (env.get("result") or {}).get("tools") or []
        if method == "prompts/list":
            prompts = (env.get("result") or {}).get("prompts") or []
        request_id += 1

    for prompt in prompts:
        arguments = {
            argument["name"]: "a value for %s" % argument["name"]
            for argument in prompt.get("arguments") or []
            if argument.get("required")
        }
        env, _ = mcp_call(pkg, url, "prompts/get",
                          {"name": prompt["name"], "arguments": arguments},
                          request_id=request_id)
        capture("modern prompts/get %s" % prompt["name"], MODERN,
                "GetPromptResultResponse", env)
        request_id += 1

    env, _ = mcp_call(pkg, url, "tools/list", request_id=request_id,
                      extra_headers={"Mcp-Method": None})
    capture("modern missing Mcp-Method", MODERN, "HeaderMismatchError", env)
    request_id += 1
    env, _ = mcp_call(pkg, url, "tools/list", request_id=request_id,
                      version="1900-01-01")
    capture("modern unsupported version", MODERN, "UnsupportedProtocolVersionError", env)
    request_id += 1

    ack = mcp_listen_first_event(
        "127.0.0.1", actual_port, "listen-schema",
        {"toolsListChanged": True, "promptsListChanged": True},
    )["event"]
    capture("modern subscriptions/listen ack", MODERN,
            "SubscriptionsAcknowledgedNotification", ack)
    mcp_check(
        result, "C_listen_acknowledges_first",
        ack.get("method") == "notifications/subscriptions/acknowledged"
        and ((ack.get("params") or {}).get("_meta") or {}).get(
            "io.modelcontextprotocol/subscriptionId") == "listen-schema",
        {"first_event": ack},
    )

    # ----- the initialize era, one session per revision ------------------
    negotiated = {}
    for version, envelope, error_envelope in (
        ("2025-11-25", "JSONRPCResultResponse", "JSONRPCErrorResponse"),
        ("2025-06-18", "JSONRPCResponse", "JSONRPCError"),
    ):
        init_env, init_resp = legacy_call(
            url, "initialize",
            {"protocolVersion": version, "capabilities": {},
             "clientInfo": {"name": "bl_mcp_schema_conformance", "version": "0.1"}},
            1, None, version,
        )
        capture("%s initialize" % version, version, envelope, init_env)
        capture("%s initialize result" % version, version, "InitializeResult",
                init_env.get("result"))
        negotiated[version] = (init_env.get("result") or {}).get("protocolVersion")
        session_id = ""
        for key, value in (init_resp.get("headers") or {}).items():
            if key.lower() == "mcp-session-id":
                session_id = value
        for request_id, (method, params, type_name) in enumerate((
            ("tools/list", None, "ListToolsResult"),
            ("tools/call", {"name": "get_active_groups", "arguments": {}},
             "CallToolResult"),
            ("resources/list", None, "ListResourcesResult"),
            ("resources/templates/list", None, "ListResourceTemplatesResult"),
            ("resources/read", {"uri": "blender://scene/current"},
             "ReadResourceResult"),
            ("prompts/list", None, "ListPromptsResult"),
            ("prompts/get", {"name": "run_simulation", "arguments": {}},
             "GetPromptResult"),
            ("ping", None, "EmptyResult"),
        ), start=2):
            env, _ = legacy_call(url, method, params, request_id, session_id, version)
            capture("%s %s" % (version, method), version, envelope, env)
            capture("%s %s result" % (version, method), version, type_name,
                    env.get("result"))
        env, _ = legacy_call(url, "resources/read", {"uri": "blender://scene/absent"},
                             50, session_id, version)
        capture("%s unknown resource" % version, version, error_envelope, env)

    # ping's result is legitimately empty; every other capture has members.
    unanswered = [
        c["label"] for c in result["captures"]
        if not isinstance(c["instance"], dict)
        or (not c["instance"] and c["type"] != "EmptyResult")
    ]
    mcp_check(
        result, "A_every_request_was_answered",
        not unanswered,
        {"unanswered": unanswered, "captures": len(result["captures"])},
    )
    mcp_check(
        result, "B_initialize_echoes_each_legacy_version",
        negotiated == {"2025-11-25": "2025-11-25", "2025-06-18": "2025-06-18"},
        negotiated,
    )

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def _schema_checks(result: dict) -> tuple[dict, list[str]]:
    """S and T, validated here on the host, or a note saying why they did not run."""
    check, reason = schema.load_checker(_VERSIONS)
    if check is None:
        return {}, [f"S and T not run: {reason}"]
    captures = result.get("captures") or []
    failures = {}
    for capture in captures:
        violations = check(capture["version"], capture["instance"], capture["type"])
        if violations:
            failures[capture["label"]] = violations[:3]
    tools = result.get("tools") or []
    bad_schemas = {}
    for tool in tools:
        for member in ("inputSchema", "outputSchema"):
            if member not in tool:
                continue
            violations = schema.schema_violations(tool[member])
            if violations:
                bad_schemas[f"{tool.get('name')}.{member}"] = violations[:3]
    bad_defaults = {}
    for tool in tools:
        violations = schema.default_violations(tool.get("inputSchema", {}))
        if violations:
            bad_defaults[tool.get("name")] = violations[:3]
    checks = {
        "U_every_default_validates_against_its_property": {
            "ok": bool(tools) and not bad_defaults,
            "details": {"tools": len(tools), "invalid": dict(list(bad_defaults.items())[:12]),
                        "count": len(bad_defaults)},
        },
        "S_responses_validate_against_their_revision": {
            "ok": bool(captures) and not failures,
            "details": {"captures": len(captures), "failures": failures},
        },
        "T_tool_schemas_are_valid_json_schema": {
            "ok": bool(tools) and not bad_schemas,
            "details": {"tools": len(tools), "invalid": bad_schemas},
        },
    }
    return checks, [f"schemas from {schema.spec_roots()}"]


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    schema_checks, notes = _schema_checks(result)
    checks.update(schema_checks)
    verdict = r.report_named_checks(checks)
    verdict["notes"].extend(notes)
    return verdict
