# File: scenarios/bl_feature_markers_live.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The feature markers (docs/tools/feature_markers.py) are found by reading the
# sources. Blender is the authority on what the add-on registers, so this
# compares the two: a panel, operator, list or property Blender registers that
# the markers do not list is a feature the docs check would never ask about,
# and a marked one Blender does not register is a marker for dead code.
#
#   A. panels_match: registered panels and the panel markers name the same ids.
#   B. operators_match: the same for operators, minus the exempt internals.
#   C. lists_match: the same for UI lists.
#   D. properties_match: every property a registered group, operator or
#      preferences class declares is marked, and every marked one is declared.
#      A family made in a loop is one marker with a name pattern.
#   E. tool_operators_match_tools: the add-on makes one operator per MCP tool
#      under its own namespace; they are the tool markers.
#
# Pure Blender scenario: no server, no solver, no transfer.

from __future__ import annotations

from pathlib import Path

from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, importlib.util, os, sys, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def every_subclass(base):
    seen, todo = set(), [base]
    while todo:
        for sub in todo.pop().__subclasses__():
            if sub not in seen:
                seen.add(sub)
                todo.append(sub)
    return seen


def diff(live, marked, where=None):
    where = where or {}
    return {"registered_not_marked": [f"{k} ({where.get(k, '')})" for k in sorted(live - marked)],
            "marked_not_registered": sorted(marked - live)}


try:
    tool = TOOL_PATH
    spec = importlib.util.spec_from_file_location("feature_markers_live", tool)
    markers = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = markers
    spec.loader.exec_module(markers)
    features, problems = markers.inventory()
    ours = lambda cls: cls.__module__.startswith(pkg)

    def marked(kind):
        return {f.id.split(":", 1)[1] for f in features if f.id.startswith(kind + ":")}

    panels = {c.bl_idname for c in every_subclass(bpy.types.Panel)
              if ours(c) and "bl_idname" in vars(c)}
    record("A_panels_match", panels == marked("panel"), diff(panels, marked("panel")))

    exempt = {k.split(":", 1)[1] for k in markers.EXEMPT if k.startswith("op:")}
    op_class = {c.bl_idname: f"{c.__module__.rsplit('.', 1)[-1]}.{c.__name__}"
                for c in every_subclass(bpy.types.Operator)
                if ours(c) and "bl_idname" in vars(c)}
    # One operator per MCP tool is generated under the add-on's own namespace.
    prefix = "zozo_contact_solver."
    operators = set(op_class) - {k for k in op_class if k.startswith(prefix)
                                 and k not in marked("op")} - exempt
    record("B_operators_match", operators == marked("op") - exempt,
           diff(operators, marked("op") - exempt, op_class))
    tool_ops = {k[len(prefix):] for k in op_class
                if k.startswith(prefix) and k not in marked("op") and k not in exempt}
    record("E_tool_operators_match_tools", tool_ops == marked("tool"),
           diff(tool_ops, marked("tool")))

    lists = {vars(c).get("bl_idname") or c.__name__ for c in every_subclass(bpy.types.UIList)
             if ours(c) and not c.__name__.startswith("_")}
    record("C_lists_match", lists == marked("list"), diff(lists, marked("list")))

    declared = set()
    for base in (bpy.types.PropertyGroup, bpy.types.Operator, bpy.types.AddonPreferences,
                 bpy.types.NodeTree):
        for cls in every_subclass(base):
            if not ours(cls) or (cls.__name__.startswith("ZOZO_CTS_OT_")
                                 and getattr(cls, "bl_idname", "") not in marked("op")):
                continue  # the generated tool operators take their tool's arguments
            if issubclass(cls, bpy.types.Operator):
                idname = cls.__dict__.get("bl_idname", "")
                if idname.startswith("object.ppf_") and idname in exempt:
                    continue  # an older name takes the arguments of the current one
                if "bl_idname" not in vars(cls):
                    continue  # an abstract base: its subclasses register what it declares
                module, _, name = cls.bl_idname.partition(".")
                rna = getattr(getattr(bpy.ops, module), name).get_rna_type()
            else:
                rna = cls.bl_rna
            registered = {p.identifier for p in rna.properties}
            for klass in cls.__mro__:
                if not ours(klass):
                    continue
                for attr in vars(klass).get("__annotations__", {}):
                    if attr in registered:
                        declared.add(f"{klass.__name__}.{attr}")
    import fnmatch
    families = {f.id.split(":", 1)[1]: f.pattern for f in features if f.pattern}
    literal = {p for p in marked("prop") if p not in families}
    in_family = {d for d in declared if d not in literal
                 if any(d.split(".")[0] == fam.split(".")[0] and fnmatch.fnmatchcase(d.split(".")[1], pat)
                        for fam, pat in families.items())}
    dead = [fam for fam, pat in families.items()
            if not any(d.split(".")[0] == fam.split(".")[0] and fnmatch.fnmatchcase(d.split(".")[1], pat)
                       for d in declared)]
    live_literal = declared - in_family
    details = diff(live_literal, literal)
    details["marked_not_registered"] += dead
    record("D_properties_match", live_literal == literal and not dead, details)
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    # The add-on Blender runs is a copy in the worker folder; the marker tool
    # is read from the tree this scenario file belongs to.
    tool = Path(__file__).resolve().parents[1] / "feature_markers.py"
    return _DRIVER_TEMPLATE.replace("TOOL_PATH", repr(str(tool)))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
