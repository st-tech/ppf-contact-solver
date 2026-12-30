# File: scenarios/bl_enum_items_survive_getter.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Behavior guard for the Snap and Merge dropdowns that drew blank or garbled
# names. Blender holds pointers into the strings an items callback returned.
# The getter of a kept-by-name dropdown asked the callback again while the
# drawn list was still in use, so the new list replaced the old one and freed
# its strings.
#
#   A. snap_items_survive_getter: after repeated getter calls and GC, every
#      string of the first returned list is still held by the callback.
#   B. snap_items_names_intact: the list names both objects, Japanese included.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, gc, time, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def string_ids(items):
    return {id(x) for item in items for x in item if isinstance(x, str)}


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    enum_mod = __import__(pkg + ".models.enum_props", fromlist=["kept_by_name"])
    state_mod = __import__(pkg + ".ui.state", fromlist=["get_snap_objects"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    names = ["PatchA", "\u30d1\u30c3\u30c1B"]
    for n in names:
        bpy.ops.mesh.primitive_cube_add()
        bpy.context.active_object.name = n
    grp = solver_api.create_group("SnapGroup", "SHELL")
    for n in names:
        grp.add(n)

    state = groups_mod.get_addon_data(bpy.context.scene).state
    drop = enum_mod.kept_by_name("snap_object_a", state_mod.get_snap_objects)
    first = drop["items"](state, bpy.context)
    shown = [item[1] for item in first]
    ids = string_ids(first)
    del first
    # What a draw does: the getter and the setter ask for the items again.
    for _ in range(5):
        drop["get"](state)
        junk = ["fill-" + str(i) * 9 for i in range(20000)]
        del junk
        gc.collect()
    held = drop["items"]._ppf_enum_items_holder[0]
    record("A_snap_items_survive_getter", ids and ids <= string_ids(held),
           {"first": len(ids), "lost": len(ids - string_ids(held))})
    record("B_snap_items_names_intact",
           all(n in shown for n in names), {"shown": shown})
except Exception as exc:
    import traceback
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
