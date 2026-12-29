# File: scenarios/bl_unregister_closes_suspended_apply.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Disabling the add-on closes a frame apply left between two ticks.
#
# The frame pump writes a frame over several ticks, and the suspended apply
# puts the playhead back where it found it when it is closed. Disabling the
# add-on left it open, so that restore ran whenever Python collected it.
#
#   A. nothing_suspended: a disable with no apply under way leaves the playhead
#      where it is.
#   B. suspended_apply_closed: a disable with an apply part way closes it
#      before returning, with the playhead back on the frame the apply found.
#
# No server, no solver: the real frame apply on a queued frame.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

# headless-ok: the add-on is disabled and enabled with no event loop.

BACKENDS = ("real",)

_DRIVER_TEMPLATE = r"""
import importlib
import sys
import traceback

import bpy
import numpy

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def cycle():
    for name in [n for n in sys.modules if n == pkg or n.startswith(pkg + ".")]:
        del sys.modules[name]
    importlib.invalidate_caches()
    bpy.ops.preferences.addon_enable(module=pkg)


try:
    scene = bpy.context.scene
    client = importlib.import_module(pkg + ".core.client")
    scene.frame_set(3)
    idle = client._suspended is None
    bpy.ops.preferences.addon_disable(module=pkg)
    record("A_nothing_suspended", idle and scene.frame_current == 3,
           {"idle": idle, "frame": scene.frame_current})
    cycle()

    client = importlib.import_module(pkg + ".core.client")
    runner = importlib.import_module(pkg + ".core.facade").runner
    with runner._anim_lock:
        runner._anim_frames.append(
            (7, numpy.zeros((1, 3), dtype=numpy.float32), [], None))
    scene.frame_set(3)
    client.apply_animation(budget_s=0.0)
    held = client._suspended
    # The playhead moves between two ticks.
    scene.frame_set(9)
    bpy.ops.preferences.addon_disable(module=pkg)
    closed = held is not None and held[0].gi_frame is None
    record("B_suspended_apply_closed",
           closed and client._suspended is None and scene.frame_current == 3,
           {"part_way": held is not None, "closed": closed,
            "frame": scene.frame_current})
    cycle()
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
    checks = dict(result.get("checks", {}))
    for name in ("A_nothing_suspended", "B_suspended_apply_closed"):
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
