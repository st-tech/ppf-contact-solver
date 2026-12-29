# File: scenarios/bl_mcp_encode_progress.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The progress notifications of a call that encodes the scene say which step
# the panel's progress bar shows.
#
# While a staged tool encodes, no other call is answered but the cancel, so its
# notifications are where a client can read what the panel shows. The server is
# the stub of bl_mcp_staged_tools_yield: nothing is solved. The request goes
# over HTTP.
#
#   A. progress_names_the_step: a transfer_data call slow enough to stream
#      sends notifications naming an encoding step and a percentage, with
#      `progress` increasing, then its result.

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from .bl_mcp_staged_tools_yield import STUB

NEEDS_BLENDER = True
BACKENDS = ("real",)
# The subject is Blender's event loop, which `--background` has none of.
NEEDS_EVENT_LOOP = True

_CHECKS = ("A_progress_names_the_step",)

_BODY = r"""
import re


def script():
    global DELAY_S
    setup_scene()
    yield
    # Slow enough that the encode outlasts two notification intervals.
    DELAY_S = 0.5
    port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % port
    prepare("transfer_data")
    meta = dict(mcp_meta(), progressToken="encode")
    body, headers = mcp_build(
        "tools/call", {"name": "transfer_data", "arguments": {}}, 1, meta=meta)
    box = {}
    call = threading.Thread(
        target=lambda: box.update(mcp_post(url, body, headers, timeout=60.0)),
        daemon=True)
    call.start()
    start = time.monotonic()
    while call.is_alive():
        if time.monotonic() - start > 40.0:
            raise RuntimeError("the call was not answered")
        yield
    notes = [json.loads(e) for e in box.get("events", [])]
    notes = [n["params"] for n in notes
             if n.get("method") == "notifications/progress"]
    named = [n["message"] for n in notes
             if re.fullmatch(r"transfer_data still running: .+\.\.\. \d+%",
                             n.get("message", ""))]
    values = [n["progress"] for n in notes]
    reply = mcp_tool_payload(mcp_parse(box))
    dh.record(
        "A_progress_names_the_step",
        bool(named) and values == sorted(set(values))
        and reply.get("status") == "success" and len(sent) == 1,
        {"notes": notes, "reply": reply, "sent": len(sent),
         "error": box.get("error")})
    mcp_mod.stop_mcp_server()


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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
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
