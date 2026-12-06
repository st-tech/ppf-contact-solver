# File: scenarios/bl_api_dyn_param_after_clear.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A dynamic-parameter builder from the scripting API writes its own
# parameter after another parameter's entry was removed from the list.
#
# Background: ``solver.param.dyn(key)`` held the list entry it found or made,
# and that entry stands at a row of the scene's dynamic-parameter list.
# Removing an entry above it moves every later entry up a row, so the held
# entry then named whichever parameter took its row, and the builder's
# keyframes landed in that parameter.
#
#   A. builder_writes_own_parameter: gravity and then wind are keyed through
#      two builders; gravity's entry is removed through a third builder. The
#      wind builder then adds a keyframe, which lands in the wind entry, and
#      no gravity entry reappears.
#   B. cleared_parameter_refuses: a builder whose parameter was removed
#      through another builder refuses to add a keyframe, as the builder
#      that removed it does, rather than writing another parameter's entry.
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
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_addon_data"])
    state = groups_mod.get_addon_data(bpy.context.scene).state
    solver_api.param.dyn("gravity").clear()
    solver_api.param.dyn("wind").clear()

    def rows():
        return [(item.param_type, [int(kf.frame) for kf in item.keyframes])
                for item in state.dyn_params]

    gravity = solver_api.param.dyn("gravity")
    wind = solver_api.param.dyn("wind")
    solver_api.param.dyn("gravity").clear()
    error = ""
    try:
        wind.time(30).change((0.0, 1.0, 0.0), strength=2.0)
    except Exception as exc:
        error = type(exc).__name__ + ": " + str(exc)
    after_wind = rows()
    record("A_builder_writes_own_parameter",
           not error and after_wind == [("WIND", [1, 30])],
           {"error": error, "rows": after_wind})

    refused = ""
    try:
        gravity.time(40).change((0.0, 0.0, -9.8))
    except ValueError as exc:
        refused = str(exc)
    after_gravity = rows()
    record("B_cleared_parameter_refuses",
           bool(refused) and after_gravity == [("WIND", [1, 30])],
           {"refused": refused, "rows": after_gravity})
    solver_api.param.dyn("wind").clear()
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
