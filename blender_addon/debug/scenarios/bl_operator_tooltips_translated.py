# File: scenarios/bl_operator_tooltips_translated.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every operator tooltip the add-on shows is translated when the interface
# language is Japanese.
#
# Background: Blender looks a tooltip up in the catalogs verbatim, and an
# operator's docstring kept the line breaks it has in the source, while each
# catalog key is the docstring on one line. Every wrapped docstring (37 of
# them) therefore stayed English. A second gap hid behind it: operators built
# on a base class whose name only ends in ``Operator`` (Run, Resume, Start
# Server, ...) were never added to the catalog at all.
#
#   A. every_operator_tooltip_translates: under ja_JP, each registered add-on
#      operator's description translates to something other than itself.
#   B. no_tooltip_keeps_source_line_breaks: no description holds a line break.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

# These are modal helpers with no button, so they show no tooltip.
NEVER_SHOWN = {"object.stitch_line_cut", "ppf.frame_pump", "ppf.tool_steps"}
# The scripting API's operators are generated from the MCP tool schemas and
# carry their English documentation, which goes to a client program, as the
# catalog coverage test also treats the MCP server's strings.
API_CATEGORY = "zozo_contact_solver"

try:
    from bpy.app.translations import pgettext, contexts
    view = bpy.context.preferences.view
    before = (view.language, view.use_translate_tooltips)
    view.language = "ja_JP"
    view.use_translate_tooltips = True
    untranslated, wrapped, seen = [], [], 0
    for cat in dir(bpy.ops):
        if cat == API_CATEGORY:
            continue
        for op in dir(getattr(bpy.ops, cat)):
            idname = cat + "." + op
            if idname in NEVER_SHOWN:
                continue
            rna = getattr(getattr(bpy.ops, cat), op).get_rna_type()
            module = getattr(bpy.types, rna.identifier, None)
            if module is None or not module.__module__.startswith(pkg):
                continue
            seen += 1
            desc = rna.description
            if "\n" in desc:
                wrapped.append(idname)
            if pgettext(desc, contexts.operator_default) == desc:
                untranslated.append(idname)
    view.language, view.use_translate_tooltips = before
    result["checks"]["A_every_operator_tooltip_translates"] = {
        "ok": seen > 100 and not untranslated,
        "details": {"seen": seen, "untranslated": untranslated},
    }
    result["checks"]["B_no_tooltip_keeps_source_line_breaks"] = {
        "ok": seen > 100 and not wrapped,
        "details": {"seen": seen, "wrapped": wrapped},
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
