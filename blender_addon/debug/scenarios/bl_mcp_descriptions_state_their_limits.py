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
#   F. vector_arguments_state_their_length -- an argument whose description
#      names an "[x, y, z]" vector declares minItems and maxItems 3, at the
#      level of the list of numbers (a list of vectors on its inner list), so
#      a client does not send a length the handler refuses.
#   G. annotation_families_carry_every_hint -- every get_ and list_ tool
#      carries readOnlyHint and idempotentHint, an override that drops one
#      (a bare readOnlyHint) is a family member left half annotated.
#   H. group_type_lists_name_the_real_parameters -- the per-type list of
#      set_group_material_properties' description is the parameters each type
#      reports (less the contact, intersection and force field ones named in
#      their own paragraphs), and its prose gives no type a setting it does
#      not carry (PDRD has no stitch_stiffness).
#   I. window_count_is_the_constant -- add_collision_window's description
#      gives the most windows an object carries, and it is the number the
#      handler refuses a window past.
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
    # ----- F. a vector states its length ---------------------------------
    vector_gaps = []

    def innermost(schema):
        # The list of numbers inside any depth of lists of lists.
        while (schema.get("type") == "array"
               and isinstance(schema.get("items"), dict)
               and schema["items"].get("type") == "array"):
            schema = schema["items"]
        return schema

    for t in tools:
        for k, v in t["inputSchema"].get("properties", {}).items():
            if v.get("type") != "array" or "[x, y, z]" not in v.get("description", ""):
                continue
            inner = innermost(v)
            if (inner.get("items") or {}).get("type") not in ("number", "integer"):
                continue
            if inner.get("minItems") != 3 or inner.get("maxItems") != 3:
                vector_gaps.append([t["name"], k, inner.get("minItems"), inner.get("maxItems")])
    result["checks"]["F_vector_arguments_state_their_length"] = {
        "ok": not vector_gaps, "details": vector_gaps[:12]}

    # ----- G. the families carry every hint ------------------------------
    family_gaps = []
    for t in tools:
        hints = t.get("annotations") or {}
        if t["name"].startswith(("get_", "list_")):
            if hints != {"readOnlyHint": True, "idempotentHint": True}:
                family_gaps.append([t["name"], hints])
    result["checks"]["G_annotation_families_carry_every_hint"] = {
        "ok": not family_gaps, "details": family_gaps[:12]}

    # ----- H. the per-type parameter lists --------------------------------
    dec = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = dec.get_handler_registry()
    description = next(t["description"] for t in tools
                       if t["name"] == "set_group_material_properties")
    listed = {}
    block = re.search(r"Supported properties by group type:\n\n(.*?)\n\n", description, re.S)
    for line in (block.group(1).splitlines() if block else []):
        m = re.match(r"- (\w+): (.*)", line)
        if m:
            joined = re.sub(r"\s*\(.*?\)", "", m.group(2)).replace(". Also ", ", ")
            items = joined.split(". ")[0].rstrip(".")
            listed[m.group(1)] = {w.strip() for w in items.split(",")}
    # Named in their own paragraphs, not in the per-type lists.
    SHARED = re.compile(
        r"^(allow_|contact_|use_group_bounding|rest_proximity|force_field_weight|fluid_sim"
        r"|sand_grain_radius)")
    type_gaps = []
    for kind in ("SHELL", "SOLID", "ROD", "PDRD", "SAND", "STATIC"):
        made = registry["create_group"]["func"]({"name": "L_" + kind, "type": kind})
        uuid = made.get("group_uuid")
        reported = registry["get_group_material_properties"]["func"]({"group_uuid": uuid})
        names = {n for n in (reported.get("properties") or {}) if not SHARED.match(n)}
        said = {n for n in listed.get(kind, set()) if not SHARED.match(n)}
        if names != said:
            type_gaps.append([kind, sorted(names - said), sorted(said - names)])
        if kind == "PDRD":
            sentence = re.search(r"PDRD groups carry only[^.]*\.", description, re.S)
            carried_stitch = any("stitch" in n for n in (reported.get("properties") or {}))
            if sentence and "stitch" in sentence.group(0) and not carried_stitch:
                type_gaps.append([kind, "prose names a stitch setting the type does not carry"])
        registry["delete_group"]["func"]({"group_uuid": uuid})
    result["checks"]["H_group_type_lists_name_the_real_parameters"] = {
        "ok": bool(listed) and not type_gaps, "details": {"listed_types": sorted(listed), "gaps": type_gaps}}

    # ----- I. the window count ---------------------------------------------
    defaults_mod = __import__(pkg + ".models.defaults", fromlist=["MAX_COLLISION_WINDOWS"])
    window_text = next(t["description"] for t in tools if t["name"] == "add_collision_window")
    said = re.search(r"at most (\d+) windows", window_text)
    result["checks"]["I_window_count_is_the_constant"] = {
        "ok": bool(said) and int(said.group(1)) == defaults_mod.MAX_COLLISION_WINDOWS,
        "details": [said.group(0) if said else None, defaults_mod.MAX_COLLISION_WINDOWS]}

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
