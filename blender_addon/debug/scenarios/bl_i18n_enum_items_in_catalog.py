# File: scenarios/bl_i18n_enum_items_in_catalog.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every item of every dropdown the add-on registers is in the translation
# catalog.
#
# Background: Blender translates an enum item's name and tooltip only when
# the catalog holds them verbatim. The host-side catalog check reads enum
# items written inline in an EnumProperty, and the material map's Parameter
# and Source dropdowns take theirs from module-level lists, so their names
# and tooltips never reached the catalog and stayed English in every
# language. This reads the items as Blender registered them instead.
#
#   A. enum_items_in_catalog: the name and the tooltip of every item of every
#      visible enum property of the add-on's operators, panels and property
#      groups is a key of i18n/en.json.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, json, os, sys, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    root = os.path.dirname(sys.modules[pkg].__file__)
    with open(os.path.join(root, "i18n", "en.json"), encoding="utf-8") as f:
        keys = set(json.load(f))

    def subclasses(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from subclasses(sub)

    owned = set()
    for base in (bpy.types.Operator, bpy.types.PropertyGroup, bpy.types.Panel,
                 bpy.types.Menu, bpy.types.UIList, bpy.types.AddonPreferences):
        for cls in subclasses(base):
            if cls.__module__.startswith(pkg) and hasattr(cls, "bl_rna"):
                owned.add(cls)

    missing, seen, structs = [], 0, set()
    for cls in sorted(owned, key=lambda c: c.__name__):
        srna = cls.bl_rna
        # A class Blender never registered (a shared base) reads as the
        # built-in type it derives from, which has no base of its own.
        if srna.base is None or srna.identifier in structs:
            continue
        structs.add(srna.identifier)
        inherited = {p.identifier for p in srna.base.properties}
        for prop in srna.properties:
            if prop.type != "ENUM" or prop.identifier in inherited:
                continue
            if prop.is_hidden:
                continue
            for item in prop.enum_items:
                for text in (item.name, item.description):
                    if not text:
                        continue
                    seen += 1
                    if text not in keys:
                        missing.append(
                            f"{cls.__name__}.{prop.identifier}[{item.identifier}]: {text}"
                        )
    result["checks"]["A_enum_items_in_catalog"] = {
        "ok": seen > 0 and not missing,
        "details": {"texts_checked": seen, "missing": sorted(set(missing))[:40]},
    }
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
