# File: scenarios/bl_mcp_refused_under_button_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A button's long operation (Arrange, a bake) holds back the artist's keys and
# clicks while it runs in slices. A tool call arriving in between was carried
# out, so a client could delete or edit what the run was working on.
#
# Assertions:
#   A. ``edits_are_refused`` -- with a run claimed, a creating call and a
#      deleting one are refused by name and change nothing.
#   B. ``reads_and_stops_answer`` -- a reading call and every stop tool are not.
#   C. ``accepted_once_it_ends`` -- the same creating call then goes through.
#
# Pure UI scenario: no server, no solver.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bpy

    dh = DriverHelpers(pkg, result)

    decorators = __import__(pkg + ".mcp.decorators", fromlist=["x"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments):
        return registry[name]["func"](arguments)

    bpy.ops.mesh.primitive_cube_add()
    bpy.context.object.name = "Kept"
    stepped = __import__(pkg + ".core.stepped", fromlist=["x"])

    actions = __import__(pkg + ".nodes.actions", fromlist=["x"])
    job = stepped.Job("Arrange")
    stepped.claim(job)
    try:
        made = tool("create_group", {"type": "SHELL"})
        gone = tool("delete_all_groups", {})
        read = tool("get_active_groups", {})
        stop = tool("stop_node_actions", {})
        # What the actions of a graph send at once, a run under way or not.
        stops = {n: tool(n, {}) for n in sorted(actions.STOPS)}
    finally:
        stepped.release(job)

    def held(reply):
        return reply.get("status") == "error" and "Arrange is running" in reply.get("message", "")

    dh.record(
        "A_edits_are_refused",
        held(made) and held(gone) and read.get("groups", read.get("active_groups")) == [],
        {"made": made, "gone": gone, "read": read})
    dh.record(
        "B_reads_and_stops_answer",
        not held(read) and read.get("status") != "error" and not held(stop)
        and not any(held(reply) for reply in stops.values()),
        {"read": read, "stop": stop, "stops": stops})
    after = tool("create_group", {"type": "SHELL"})
    dh.record("C_accepted_once_it_ends", bool(after.get("group_uuid")), after)

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
