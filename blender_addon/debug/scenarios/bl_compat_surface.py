# File: scenarios/bl_compat_surface.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Nothing of a released add-on may disappear or change meaning unrecorded.
# ``core/compat/released_surface.json`` holds what the releases declared: every
# stored property, enum item number and default, operator argument, and MCP
# tool argument. Each one this add-on no longer has, or has differently, must
# be named by an entry of ``core/compat/registry``.
#
#   A. surface_recorded -- no released item is gone or changed without an entry.
#   B. covers_are_real -- every name an entry covers was released, so a typo
#      cannot stand in for one.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import json
import os
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    compat = __import__(pkg + ".core.compat", fromlist=["x"])
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["x"])
    with open(os.path.join(os.path.dirname(compat.__file__),
                           "released_surface.json"), encoding="utf-8") as f:
        released = json.load(f)

    def struct(name):
        if name in ("Scene", "Object", "WindowManager"):
            return getattr(bpy.types, name).bl_rna
        found = bpy.types.bpy_struct.__subclasses__()
        cls = getattr(bpy.types, name, None)
        for base in (bpy.types.NodeTree, bpy.types.Node, bpy.types.NodeSocket):
            cls = cls or base.bl_rna_get_subclass_py(name)
        if cls is not None:
            return cls.bl_rna
        stack = list(found)
        while stack:
            cls = stack.pop()
            if cls.__name__ == name and cls.__module__.startswith(pkg):
                return cls.bl_rna
            stack.extend(cls.__subclasses__())
        return None

    def live(key):
        type_name, prop = key.split(".", 1)
        rna = struct(type_name)
        return None if rna is None else rna.properties.get(prop)

    def default_of(p):
        if p.type == "ENUM":
            return sorted(p.default_flag) if p.is_enum_flag else p.default
        if p.type in ("FLOAT", "INT", "BOOLEAN"):
            if getattr(p, "is_array", False):
                return [round(float(x), 5) for x in p.default_array]
            return round(float(p.default), 5)
        return p.default

    gone = []
    for key in released["props"]:
        if live(key) is None:
            gone.append("prop:" + key)
    for item, number in released["enums"].items():
        key, name = item.split("=", 1)
        p = live(key)
        if p is None or p.type != "ENUM" or not len(p.enum_items):
            continue  # gone (said above), or a menu built at run time
        now = p.enum_items.get(name)
        if now is None or now.value != number:
            gone.append("enum:" + item)
    for key, defaults in released["defaults"].items():
        p = live(key)
        if p is None:
            continue
        now = json.dumps(default_of(p))
        if any(d != now for d in defaults):
            gone.append("default:" + key)
    for op, args in released["ops"].items():
        category, name = op.split(".", 1)
        operators = getattr(bpy.ops, category)
        if name not in dir(operators):
            gone.append("op:" + op)
            continue
        have = getattr(operators, name).get_rna_type().properties.keys()
        gone += [f"oparg:{op}.{a}" for a in args if a not in have]
    registry = decorators.get_handler_registry()
    for tool, args in released["tools"].items():
        if tool not in registry:
            gone.append("tool:" + tool)
            continue
        have = registry[tool]["schema"]["inputSchema"].get("properties", {})
        gone += [f"arg:{tool}.{a}" for a in args if a not in have]

    entries = compat.registry.ENTRIES
    covered = {name for e in entries for name in e.covers}
    # A retired argument of an operator is still taken, so it is not in
    # ``gone``; what an entry covers need only have been released.
    missing = sorted(set(gone) - covered)
    result["checks"]["A_surface_recorded"] = {
        "ok": not missing, "details": {"unrecorded": missing[:40], "count": len(missing)}}

    def was_released(name):
        kind, key = name.split(":", 1)
        if kind == "prop":
            return key in released["props"]
        if kind == "default":
            return key in released["defaults"]
        if kind == "enum":
            return key in released["enums"]
        if kind == "op":
            return key in released["ops"]
        if kind == "tool":
            return key in released["tools"]
        owner, arg = key.rsplit(".", 1)
        table = released["tools" if kind == "arg" else "ops"]
        return arg in table.get(owner, [])

    unknown = sorted(n for n in covered if not was_released(n))
    result["checks"]["B_covers_are_real"] = {
        "ok": not unknown, "details": {"unknown": unknown}}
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
