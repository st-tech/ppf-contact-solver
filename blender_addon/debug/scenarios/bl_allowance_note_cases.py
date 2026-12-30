# File: scenarios/bl_allowance_note_cases.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Behavior guard for the note under an Allow Intersections list. With one
# listed object whose Include was off, the box showed the row and "No objects
# listed", which is false. The note must say what is true in each case.
#
#   A. empty_list_says_none_listed: nothing listed reads "No objects listed".
#   B. excluded_entry_says_include_off: one listed object with Include off
#      reads that Include is off, not that nothing is listed.
#   C. stale_entry_says_none_reaches: a listed uuid that is no member reads
#      that no entry reaches the solver.
#   D. reaching_entry_has_no_note: an included listed object shows no note.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    allow = __import__(pkg + ".models.intersection_allowances", fromlist=["x"])
    notes = __import__(pkg + ".ui.dynamics.status_notes", fromlist=["x"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    bpy.ops.mesh.primitive_cube_add()
    bpy.context.active_object.name = "AllowCube"
    grp = solver_api.create_group("AllowGroup", "SHELL")
    grp.add("AllowCube")
    root = groups_mod.get_addon_data(bpy.context.scene)
    group = next(g for g in (getattr(root, "object_group_" + str(i)) for i in range(32))
                 if g.uuid == grp.uuid)

    spec = allow.SELF_ALLOWANCE
    setattr(group, spec.enable_prop, True)
    setattr(group, spec.all_objects_prop, False)
    listed = getattr(group, spec.objects_prop)
    member = group.assigned_objects[0]

    def note():
        return notes.allowance_note(group, spec)

    record("A_empty_list_says_none_listed",
           note() == ("ERROR", "No objects listed; this allowance covers none", {}),
           {"note": note()})

    item = listed.add()
    item.uuid = member.uuid
    member.included = False
    got = note()
    record("B_excluded_entry_says_include_off",
           got is not None and "Include off" in got[1] and "No objects listed" not in got[1],
           {"note": got})

    member.included = True
    item.uuid = "00000000-0000-0000-0000-000000000000"
    got = note()
    record("C_stale_entry_says_none_reaches",
           got is not None and "No listed entry reaches the solver" in got[1], {"note": got})

    item.uuid = member.uuid
    record("D_reaching_entry_has_no_note", note() is None, {"note": note()})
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
