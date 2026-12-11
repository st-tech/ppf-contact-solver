# File: scenarios/bl_mcp_descriptions_state_their_limits.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The number an argument's description gives for its limit or its default is
# the number its schema declares, and the handler enforces the schema.
#
# A description is what a client reads before it calls, and the schema is what
# it validates against, so the two must give one answer. The scenario reads
# every tool of tools/list and compares, for each argument:
#
#   A. at_least_is_minimum -- "at least N" names the schema's minimum.
#   B. at_most_is_maximum -- "at most N" names the schema's maximum.
#   C. default_is_default -- "default N" / "Defaults to N" names the schema's
#      default.
#   D. range_is_limits -- "A to B" in a description that gives both limits
#      matches the schema's minimum and maximum.
#   E. schema_default_inside_limits -- a default is not below the minimum or
#      above the maximum, and an enum default is a member.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: the checks read the registry and call nothing.

BACKENDS = ("real",)

_DRIVER = r"""
import re, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})
try:
    sm = __import__(pkg + ".mcp.tool_schemas", fromlist=["get_tools_list"])
    tools = sm.get_tools_list()
    NUM = r"(-?\d+(?:\.\d+)?)"
    # A limit that holds for one kind of object only, said so in its sentence.
    CONDITIONAL = {("add_pin_vertex_group", "weights")}
    bad = {"A": [], "B": [], "C": [], "D": [], "E": []}
    seen = 0
    for t in tools:
        for k, v in t["inputSchema"].get("properties", {}).items():
            d = v.get("description", "")
            seen += 1
            if (t["name"], k) in CONDITIONAL:
                continue
            # A list's limit holds for each element, so its items carry it.
            b = v.get("items", {}) if v.get("type") == "array" else v
            for m in re.finditer(r"at least " + NUM, d):
                if b.get("minimum") is None or float(b["minimum"]) != float(m.group(1)):
                    bad["A"].append([t["name"], k, m.group(0), b.get("minimum")])
            for m in re.finditer(r"at most " + NUM, d):
                if b.get("maximum") is None or float(b["maximum"]) != float(m.group(1)):
                    bad["B"].append([t["name"], k, m.group(0), b.get("maximum")])
            for m in re.finditer(r"\b(?:[Dd]efaults? (?:to|is|of)?|default:?) \(?`?" + NUM, d):
                dv = v.get("default", None)
                try:
                    same = float(dv) == float(m.group(1))
                except (TypeError, ValueError):
                    same = False
                if not same:
                    bad["C"].append([t["name"], k, m.group(0), dv])
            m = re.search(NUM + r" to " + NUM + r"\b", d)
            if m and (v.get("minimum") is not None or v.get("maximum") is not None):
                lo, hi = float(m.group(1)), float(m.group(2))
                if float(v.get("minimum", lo)) != lo or float(v.get("maximum", hi)) != hi:
                    bad["D"].append([t["name"], k, m.group(0), v.get("minimum"), v.get("maximum")])
            dv = v.get("default")
            if isinstance(dv, (int, float)) and not isinstance(dv, bool):
                if ("minimum" in v and dv < v["minimum"]) or ("maximum" in v and dv > v["maximum"]):
                    bad["E"].append([t["name"], k, "default outside limits", dv])
            if "enum" in v and dv is not None and dv not in v["enum"]:
                bad["E"].append([t["name"], k, "default not in enum", dv])
    names = {
        "A": "A_at_least_is_minimum", "B": "B_at_most_is_maximum",
        "C": "C_default_is_default", "D": "D_range_is_limits",
        "E": "E_schema_default_inside_limits",
    }
    for key, check in names.items():
        result["checks"][check] = {"ok": not bad[key], "details": bad[key][:12]}
    result["checks"]["swept_arguments"] = {"ok": seen > 500, "details": seen}
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
