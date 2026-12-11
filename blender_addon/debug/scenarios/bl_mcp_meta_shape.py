# File: scenarios/bl_mcp_meta_shape.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A request whose protocol metadata has the wrong shape is refused as invalid
# params, in both protocol eras, against a real Blender.
#
# Background: ``params._meta`` of the initialize era was read as absent when it
# was not an object, so the request was served as if the client had sent none;
# a progress token of another type was refused only by tools/call; and the
# client identity and capabilities of ``initialize``, and the identity, the
# capabilities and the log level of a 2026-07-28 request's ``_meta``, were not
# held to the schema's types at all.
#
#   A. legacy_meta_not_an_object -- a session request with ``_meta`` 5, "x",
#      [1] or true is -32602 and a well-formed one still answers.
#   B. progress_token_checked_for_every_method -- tools/list with a token that
#      is a list, an object, 1.5, true or null is -32602 in both eras; a
#      string and an integer (0 included) are served.
#   C. modern_meta_members_checked -- a 2026-07-28 request whose clientInfo
#      lacks its version or is not an object, whose logLevel is not a
#      LoggingLevel, or whose clientCapabilities holds a non-object member is
#      400 with -32602; the right shapes are served.
#   D. initialize_identity_checked -- an initialize whose clientInfo lacks
#      name or version, or whose capabilities hold a non-object member, is
#      -32602 and mints no session.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def legacy_post(body, session_id=None):
        headers = {"Content-Type": "application/json",
                   "Accept": "application/json"}
        if session_id:
            headers["Mcp-Session-Id"] = session_id
        resp = mcp_post(url, body, headers)
        return mcp_parse(resp), resp

    def initialize(params):
        env, resp = legacy_post(
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": params})
        sid = ""
        for key, value in (resp.get("headers") or {}).items():
            if key.lower() == "mcp-session-id":
                sid = value
        return env, sid

    GOOD = {"protocolVersion": "2025-11-25", "capabilities": {},
            "clientInfo": {"name": "bl_mcp_meta_shape", "version": "0.1"}}
    env, sid = initialize(GOOD)
    assert sid, env

    def code_of(env):
        return (env.get("error") or {}).get("code")

    def legacy_list(params):
        env, resp = legacy_post(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": params},
            sid)
        return env

    def modern_list(**changes):
        meta = mcp_meta()
        meta.update(changes)
        env, resp = mcp_call(pkg, url, "tools/list", request_id=3, meta=meta)
        return env, resp

    # ----- A. a legacy _meta that is not an object --------------------
    a_codes = {repr(m): code_of(legacy_list({"_meta": m}))
               for m in (5, "x", [1], True)}
    a_ok = "result" in legacy_list({"_meta": {}})
    mcp_check(result, "A_legacy_meta_not_an_object",
              all(c == -32602 for c in a_codes.values()) and a_ok,
              {"codes": a_codes, "empty_object_served": a_ok})

    # ----- B. a progress token on a method that reports no progress ----
    bad_tokens = ([], {}, 1.5, True, None)
    b_legacy = {repr(t): code_of(legacy_list({"_meta": {"progressToken": t}}))
                for t in bad_tokens}
    b_modern = {}
    for t in bad_tokens:
        env, resp = modern_list(progressToken=t)
        b_modern[repr(t)] = [resp["status"], code_of(env)]
    good = {repr(t): "result" in legacy_list({"_meta": {"progressToken": t}})
            for t in (0, "", "abc")}
    mcp_check(result, "B_progress_token_checked_for_every_method",
              all(c == -32602 for c in b_legacy.values())
              and all(v == [400, -32602] for v in b_modern.values())
              and all(good.values()),
              {"legacy": b_legacy, "modern": b_modern, "served": good})

    # ----- C. the members of a modern _meta ---------------------------
    INFO = "io.modelcontextprotocol/clientInfo"
    LEVEL = "io.modelcontextprotocol/logLevel"
    CAPS = "io.modelcontextprotocol/clientCapabilities"
    bad_meta = [
        {INFO: 5}, {INFO: {}}, {INFO: {"name": "g"}},
        {INFO: {"name": 1, "version": "1"}}, {LEVEL: "loud"}, {LEVEL: 3},
        {CAPS: {"roots": 5}}, {CAPS: {"sampling": []}},
    ]
    c_bad = []
    for change in bad_meta:
        env, resp = modern_list(**change)
        c_bad.append([sorted(change)[0][-10:], resp["status"], code_of(env)])
    c_good = []
    for change in ({INFO: {"name": "g", "version": "1", "title": "G"}},
                   {LEVEL: "debug"},
                   {CAPS: {"roots": {}, "experimental": {"x": 1}}}):
        env, resp = modern_list(**change)
        c_good.append(resp["status"])
    mcp_check(result, "C_modern_meta_members_checked",
              all(row[1:] == [400, -32602] for row in c_bad)
              and c_good == [200, 200, 200],
              {"refused": c_bad, "served": c_good})

    # ----- D. initialize identity and capabilities --------------------
    d_rows = []
    for member, value in (("clientInfo", {}), ("clientInfo", {"name": "g"}),
                          ("clientInfo", {"name": 1, "version": "1"}),
                          ("capabilities", {"roots": 5}),
                          ("capabilities", {"elicitation": "yes"})):
        params = dict(GOOD)
        params[member] = value
        env, minted = initialize(params)
        d_rows.append([member, code_of(env), bool(minted)])
    mcp_check(result, "D_initialize_identity_checked",
              all(row[1] == -32602 and row[2] is False for row in d_rows),
              {"rows": d_rows})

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
