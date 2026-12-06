# File: scenarios/bl_handlers_survive_file_load.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every application handler the add-on installs is still installed after a
# file is opened.
#
# Background: Blender drops every handler not marked persistent when a file
# loads, and the add-on installs its handlers once, at registration. Two of
# them were not marked, so after the first File > Open moved objects kept
# their pin dots at the old place and undo stopped re-applying group tints.
# This check covers every handler, so a new one cannot repeat it.
#
#   A. every_handler_survives_load: the add-on's handlers, list by list, are
#      the same before and after opening a saved file.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

# The rig's own probe (debug/probe.py) installs bound methods for a single
# run; they are the harness's, not the add-on's.
def is_addon(h):
    mod = getattr(h, "__module__", "") or ""
    return mod.startswith(pkg) and not mod.startswith(pkg + ".debug")

def addon_handlers():
    out = {}
    for name in dir(bpy.app.handlers):
        lst = getattr(bpy.app.handlers, name)
        if isinstance(lst, list):
            names = sorted(h.__name__ for h in lst if is_addon(h))
            if names:
                out[name] = names
    return out

try:
    before = addon_handlers()
    path = os.path.join(tempfile.mkdtemp(), "handlers.blend")
    bpy.ops.wm.save_as_mainfile(filepath=path, copy=True)
    bpy.ops.wm.open_mainfile(filepath=path)
    after = addon_handlers()
    result["checks"]["A_every_handler_survives_load"] = {
        "ok": bool(before) and before == after,
        "details": {"lost": {k: sorted(set(v) - set(after.get(k, [])))
                             for k, v in before.items()
                             if set(v) - set(after.get(k, []))},
                    "lists": sorted(before)},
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
