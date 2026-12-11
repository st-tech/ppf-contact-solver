# File: scenarios/bl_mcp_example_whole_float.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# populate_example and set_connection_settings read an INT value sent as a
# whole float.
#
# JSON does not tell 2.0 from 2, and every integer argument of every tool takes
# a whole number sent as a float. An INT parameter of populate_example was
# refused for it ("takes an integer, got 2.0"), so a client whose JSON writer
# prints every number with a point could not set one.
#
#   A. whole_float_is_that_integer: n_links 2.0 builds the chain of two links,
#      and the reply reports the integer 2.
#   B. fraction_still_refused: n_links 2.5 is refused and makes no scene.
#   C. connection_port_whole_float: set_connection_settings takes docker_port
#      9091.0 as the port 9091 (it was refused "takes a int"), as the
#      docker_port argument of the connect tools takes it.
#   D. connection_port_fraction_refused: 9092.5 is refused and the port keeps
#      9091.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import bpy
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, passed, details):
        result["checks"][name] = {"ok": bool(passed), "details": details}

    scenes = len(bpy.data.scenes)
    built = tool("populate_example", {"example": "pdrd_chain", "target": "NEW",
                                      "parameters": {"n_links": 2.0}})
    scene = bpy.data.scenes.get(str(built.get("scene")))
    links = sorted(o.name for o in scene.objects) if scene is not None else None
    check("A_whole_float_is_that_integer",
          built.get("status") != "error" and scene is not None
          and built["parameters"]["n_links"] == 2
          and type(built["parameters"]["n_links"]) is int
          and len(links) == 2,
          {"reply": built, "objects": links})

    scenes = len(bpy.data.scenes)
    refused = tool("populate_example", {"example": "pdrd_chain", "target": "NEW",
                                        "parameters": {"n_links": 2.5}})
    check("B_fraction_still_refused",
          refused.get("status") == "error"
          and "takes an integer" in str(refused.get("message"))
          and len(bpy.data.scenes) == scenes,
          {"reply": refused, "scenes": [scenes, len(bpy.data.scenes)]})

    props = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]).get_addon_data(
        bpy.context.scene).ssh_state
    port = tool("set_connection_settings", {"settings": {"docker_port": 9091.0}})
    check("C_connection_port_whole_float",
          port.get("status") == "success" and props.docker_port == 9091
          and port.get("settings", {}).get("docker_port") == 9091,
          {"reply": port, "held": props.docker_port})
    half = tool("set_connection_settings", {"settings": {"docker_port": 9092.5}})
    check("D_connection_port_fraction_refused",
          half.get("status") == "error" and "docker_port" in str(half.get("message"))
          and props.docker_port == 9091,
          {"reply": half, "held": props.docker_port})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
