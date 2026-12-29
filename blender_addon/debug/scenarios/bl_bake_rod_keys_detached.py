# File: scenarios/bl_bake_rod_keys_detached.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The keys a rod bake writes go into an action the curve does not hold until
# the bake ends. An assigned action has the dependency graph rebuilt over all
# its curves after every slice that adds some, which grows with the square of
# the point count.
#
#   A. curves_are_written_off_the_curve -- between two slices the curve holds
#      no action, and the action off it has the curves written so far.
#   B. the_end_gives_the_action_back -- LINEAR keys, assigned, no fake user.
#   C. an_abort_leaves_no_action -- the curve is as it was.
#   D. an_action_given_meanwhile_stays -- the artist's assignment is kept.
#   E. a_deleted_action_stops_the_bake -- with a reason, and the abort ends.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from .bl_bake_rod_finalize import SCENE


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = SCENE + r"""
def rod(keyed):
    build()
    cu = bpy.data.objects["Rod"].data
    if not keyed:
        cu.animation_data_clear()
        for action in list(bpy.data.actions):
            bpy.data.actions.remove(action)
    queue = bake._build_queue(bpy.context)
    ok, error = bake._start_job(queue, "all")
    assert ok, error
    return cu, queue[0]


def held(cu):
    ad = cu.animation_data
    return None if ad is None or ad.action is None else ad.action.name


def one_slice(entry):
    bake._process_one_frame(entry)


def actions():
    return sorted((a.name, a.use_fake_user) for a in bpy.data.actions)


try:
    bake._CURVE_SLICE_S = 0.0  # one point a slice

    cu, entry = rod(keyed=False)
    one_slice(entry)
    one_slice(entry)
    off = list(bpy.data.actions)
    curves = len(off[0].layers[0].strips[0].channelbags[0].fcurves)
    dh.record("A_curves_are_written_off_the_curve",
              held(cu) is None and len(off) == 1 and curves == 2 * 4,
              {"held": held(cu), "actions": actions(), "curves": curves})
    while bake._tick_job():
        pass
    result_ = bake._finalize_job(bpy.context)
    dh.record("B_the_end_gives_the_action_back",
              result_[0] == 1 and held(cu) == off[0].name
              and actions() == [(off[0].name, False)]
              and kinds() == [["LINEAR"]] * (4 * POINTS) and members() == []
              and not bake._bake_job["cleanup_failures"],
              {"result": result_, "held": held(cu), "actions": actions(),
               "failures": bake._bake_job["cleanup_failures"]})
    bake._reset_job()

    cu, entry = rod(keyed=False)
    one_slice(entry)
    bake._abort_job()
    bake._reset_job()
    dh.record("C_an_abort_leaves_no_action",
              cu.animation_data is None and actions() == []
              and members() == ["Rod"] and cache_exists(),
              {"held": held(cu), "actions": actions()})

    cu, entry = rod(keyed=False)
    one_slice(entry)
    theirs = bpy.data.actions.new("Theirs")
    cu.animation_data.action = theirs
    while bake._tick_job():
        pass
    bake._finalize_job(bpy.context)
    bake._reset_job()
    dh.record("D_an_action_given_meanwhile_stays",
              held(cu) == "Theirs" and members() == [],
              {"held": held(cu), "actions": actions()})

    cu, entry = rod(keyed=False)
    one_slice(entry)
    bpy.data.actions.remove(list(bpy.data.actions)[0])
    try:
        one_slice(entry)
        reason = ""
    except ValueError as exc:
        reason = str(exc)
    bake._abort_job()
    bake._reset_job()
    dh.record("E_a_deleted_action_stops_the_bake",
              "was deleted" in reason and members() == ["Rod"]
              and cache_exists() and actions() == [],
              {"reason": reason, "actions": actions()})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
