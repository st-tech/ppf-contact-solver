# File: scenarios/_nodes_lib.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the bl_nodes_* drivers share: a small scene, tool calls recorded as the
# MCP server records them, graphs written as short lists, and the verdict.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NODES_LIB = r"""
import importlib
import json
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def mod(name):
    return importlib.import_module(pkg + "." + name)


_registry = mod("mcp.decorators").get_handler_registry()
_undo = mod("mcp.undo_steps")


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details if details is not None else {}}


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc) + " | " + traceback.format_exc()[-1500:])


def tool(name, /, **args):
    # As the MCP server runs it: with the undo step, and no exception.
    return _undo.run_recorded(name, _registry[name]["func"], args)


def must(name, /, **args):
    reply = tool(name, **args)
    if reply.get("status") == "error":
        raise RuntimeError(name + ": " + reply["message"])
    return reply


def node(node_id, kind, props=None, /, **values):
    return {"id": node_id, "type": kind, "props": props or {}, "values": values}


def graph(name, nodes, links):
    must("create_node_graph", name=name, graph={
        "nodes": [node("Setup", "output")] + nodes, "links": [list(k) for k in links]})


def changes(name):
    reply = must("check_node_graph", name=name)
    if reply["errors"]:
        raise RuntimeError("graph %s: %r" % (name, reply["errors"]))
    return [c["change"] for c in reply["changes"]]


def edit(name, *edits):
    return must("edit_node_graph", name=name, edits=list(edits))


def link(source, target):
    return {"op": "link", "from": source, "to": target}


def groups():
    return {g["name"]: g for g in must("get_active_groups")["groups"]}


def members(group):
    return sorted(o["name"] for o in group["assigned_objects"])


def sheets(count=3, cuts=4):
    # Small grids in a row, a floor cube, and nothing else in the scene.
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for i in range(count):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=cuts, y_subdivisions=cuts, location=(3.0 * i, 0.0, 1.0))
        bpy.context.object.name = "Cloth%d" % i
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0.0, 6.0, 0.0))
    bpy.context.object.name = "Floor"


"""


def driver(body: str, **replace: str) -> str:
    for key, value in replace.items():
        body = body.replace(f"<<{key}>>", value)
    return dl.DRIVER_LIB + NODES_LIB + body


def verdict(ctx: r.ScenarioContext, names, timeout: float = 120.0) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, timeout))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in names:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    out = r.report_named_checks(checks)
    if result.get("errors"):
        out["status"] = "fail"
        out.setdefault("violations", []).extend(result["errors"][:2])
    return out
