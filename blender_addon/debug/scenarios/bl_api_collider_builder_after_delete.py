# File: scenarios/bl_api_collider_builder_after_delete.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A wall or sphere builder from the Python API keeps acting on its own
# collider after other colliders are deleted or added.
#
# Background: each builder held a reference into the scene's collider list.
# Blender's list references point at a position in the list's storage, so
# deleting an earlier collider slid a later one under the reference, and
# adding colliders could move the storage altogether. A builder then keyed,
# set parameters on, or deleted a different collider than the one it made.
#
#   A. delete_after_earlier_delete: three walls; deleting the first and then
#      the second leaves exactly the third.
#   B. param_after_earlier_delete: two spheres; after the first is deleted,
#      setting the second's friction changes that sphere.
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


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    solver_api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    state = groups_mod.get_addon_data(bpy.context.scene).state

    def names():
        return [c.name for c in state.invisible_colliders]

    solver_api.clear()
    w1 = solver_api.add_wall((0, 0, 0), (0, 0, 1))
    w2 = solver_api.add_wall((0, 0, 1), (0, 0, 1))
    w3 = solver_api.add_wall((0, 0, 2), (0, 0, 1))
    made = names()
    w1.delete()
    w2.delete()
    left = names()
    record("A_delete_after_earlier_delete",
           len(made) == 3 and left == made[2:],
           {"made": made, "left": left})

    solver_api.clear()
    s1 = solver_api.add_sphere((0, 0, 0), 0.5)
    s2 = solver_api.add_sphere((0, 0, 3), 0.5)
    s2_name = names()[1]
    s1.delete()
    s2.param.friction = 0.75
    frictions = {c.name: round(c.friction, 6) for c in state.invisible_colliders}
    record("B_param_after_earlier_delete",
           frictions == {s2_name: 0.75},
           {"frictions": frictions, "sphere": s2_name})

    solver_api.clear()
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
