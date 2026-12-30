# File: scenarios/bl_snap_coincident_message.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Behavior guard for the Snap A to B status message. Two coincident objects
# have no direction to move along, so nothing moves, yet the report said
# "was 0.0000 apart, positioned at gap ...". The message must say nothing
# moved, and a pair that does move must still report its distance and gap.
#
#   A. coincident_snap_reports_no_move: coincident sheets keep their place and
#      the report names the coincidence, not a gap.
#   B. apart_snap_reports_gap: sheets a unit apart move, and the report keeps
#      the distance and gap wording.
#
# The snap generator is driven directly with a recording operator: no server,
# no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, types, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def snap(snap_mod, a, b):
    reports = []
    op = types.SimpleNamespace(report=lambda level, text: reports.append(text))
    job = types.SimpleNamespace(progress=0.0, wrote=False, stale=False)
    gen = snap_mod._snap_pair_steps(op, bpy.context, a, b, job)
    try:
        while True:
            next(gen)
    except StopIteration as done:
        return done.value, reports


try:
    snap_mod = __import__(pkg + ".mesh_ops.snap_ops", fromlist=["_snap_pair_steps"])
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    made = {}
    for name, z in (("PatchA", 0.0), ("PatchB", 0.0), ("PatchC", 1.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                        size=2, location=(0, 0, z))
        bpy.context.active_object.name = name
        made[name] = bpy.context.active_object
    grp = solver_api.create_group("SnapGroup", "SHELL")
    for name in made:
        grp.add(name)

    done, reports = snap(snap_mod, made["PatchA"], made["PatchB"])
    text = " ".join(reports)
    record("A_coincident_snap_reports_no_move",
           done == {"FINISHED"} and tuple(made["PatchA"].location) == (0.0, 0.0, 0.0)
           and "coincide" in text and "positioned at gap" not in text,
           {"done": sorted(done), "reports": reports})

    done, reports = snap(snap_mod, made["PatchC"], made["PatchB"])
    text = " ".join(reports)
    record("B_apart_snap_reports_gap",
           done == {"FINISHED"} and made["PatchC"].location.z < 1.0
           and "was 1.0000 apart" in text and "positioned at gap" in text,
           {"done": sorted(done), "reports": reports, "z": made["PatchC"].location.z})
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
