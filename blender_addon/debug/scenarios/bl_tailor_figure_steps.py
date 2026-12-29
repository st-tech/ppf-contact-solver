# File: scenarios/bl_tailor_figure_steps.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the tailoring figures wear moves with them, without a jump.
#
# ``Body.pose`` keys the figure and all it wears, and holds worn cloth off the
# skin where a bend draws the skin together. A point that lay a rounding error
# too close was once put on another place of the skin, up to 3.5 mm away, from
# one key to the next: a collider that hits the garment. Each worn point may
# leave the motion of the figure only by what it is missing.
#
# Subtests, once for each figure:
#   A. <figure>_worn_moves: shoes and tee get a key for each step of the motion.
#   B. <figure>_no_jump: between two keys no worn point leaves the motion of the
#      figure by more than JUMP_MM.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Reads geometry; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import importlib.util
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

# 0.2 mm is what the skin really asks for in this motion; the jumps were 0.8 to 3.5 mm.
JUMP_MM = 0.5
# An example script with each figure, and the shoes that figure wears.
FIGURES = {"female": ("tailor-dress", "flats"), "male": ("tailor-jacket", "shoes")}


def keys_of(obj):
    out = []
    for block in obj.data.shape_keys.key_blocks:
        co = np.empty(3 * len(block.data), np.float32)
        block.data.foreach_get("co", co)
        out.append(co.reshape(-1, 3).astype(float))
    return out


try:
    dh = DriverHelpers(pkg, result)
    for kind, (stem, shoes) in FIGURES.items():
        for obj in list(bpy.data.objects):
            bpy.data.objects.remove(obj)
        path = os.path.join(r"<<LOCAL_PATH>>", "examples", "blender", stem + ".py")
        spec = importlib.util.spec_from_file_location("rig_figure_" + kind, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        body = module.build_body(kind, name="Figure")
        body.tee()
        getattr(body, shoes)()
        body.pose(kind="stand", begin=20, frames=60)
        _, _, shares, arms, stance, more, turn = body._motion
        jumps, counts = {}, {}
        for obj in body._worn():
            if obj.data.shape_keys is None:
                counts[obj.name] = 0
                continue
            keys = keys_of(obj)
            counts[obj.name] = len(keys)
            off = [key - body._pose_map(keys[0], share, arms, stance, more, turn)
                   for key, share in zip(keys, shares)]
            jumps[obj.name] = 1e3 * max(
                float(np.linalg.norm(b - a, axis=1).max())
                for a, b in zip(off, off[1:]))
        dh.record(kind + "_worn_moves",
                  len(counts) >= 2 and set(counts.values()) == {len(shares)},
                  {"keys": counts, "steps": len(shares)})
        dh.record(kind + "_no_jump",
                  bool(jumps) and max(jumps.values()) <= JUMP_MM,
                  {"largest_mm": {n: round(v, 3) for n, v in jumps.items()},
                   "limit_mm": JUMP_MM})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE.replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
