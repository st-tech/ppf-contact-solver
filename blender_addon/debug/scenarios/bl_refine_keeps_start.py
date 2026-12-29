# File: scenarios/bl_refine_keeps_start.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A start given to a refined piece is on that mesh alone. Refining anew and the
# passes both start from the original mesh, so they refuse instead of taking it
# back. It needs no solver: the animation and the solved frame are made up.
#
#   A. a_new_start_is_kept: Start From on the refined mesh, and both refuse.
#   B. restore_gives_it_up: Restore Original Mesh is asked for and goes back.
#   C. an_older_start_is_carried: a start from before the refinement is on both
#      meshes, and refining anew is accepted.
#   D. the_first_start_stays: Back to the First Start on the refined mesh is
#      not undone by refining anew either.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_new_start_is_kept",
    "B_restore_gives_it_up",
    "C_an_older_start_is_carried",
    "D_the_first_start_stays",
)

_DRIVER_BODY = r"""
import os

import numpy as np

try:
    dh = DriverHelpers(pkg, result)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "refine_keeps_start.blend")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4, size=1.0)
    sheet = bpy.context.object
    mod("ops.api").solver.create_group("Cloth", type="SHELL").add(sheet.name)
    state = mod("models.groups").get_addon_data(bpy.context.scene).state
    state.frame_count = 10
    pc2 = mod("core.pc2")
    starts = mod("ui.dynamics.start_frame_ops")
    refine = mod("mesh_ops.refine_ops")
    passes = mod("nodes.passes")

    def points():
        out = np.empty(3 * len(sheet.data.vertices), dtype=np.float32)
        sheet.data.vertices.foreach_get("co", out)
        return out.reshape(-1, 3)

    def pretend():
        x = points()
        wave = np.zeros_like(x)
        wave[:, 2] = 0.05 * np.sin(9.0 * x[:, 0])
        path = pc2.get_pc2_path(pc2.object_pc2_key(sheet))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [x + k * wave for k in range(state.frame_count)])
        pc2.setup_mesh_cache_modifier(sheet, path)
        for k in range(state.frame_count):
            state.add_fetched_frame(k)

    def start_at(height, frame):
        at = points().astype(np.float64)
        at[:, 2] += height
        starts.start_from(bpy.context, {starts.get_object_uuid(sheet): at}, frame)

    def refined():
        pretend()
        must("refine_shells", max_increase=2.0)

    def refusals():
        pretend()
        again = tool("refine_shells", max_increase=2.0)
        mod("core.animation").clear_animation_data(bpy.context)
        return again, passes.refusal(bpy.context.scene)

    refined()
    start_at(0.5, 9)
    before = points()
    again, why = refusals()
    record("A_a_new_start_is_kept",
           again.get("status") == "error" and "another start" in again["message"] and "another start" in why
           and np.array_equal(points(), before) and starts.start_frame_of(sheet) == 9,
           {"refine": again, "passes": why})

    must("restore_original_meshes")
    record("B_restore_gives_it_up",
           starts.start_frame_of(sheet) is None and float(np.abs(points()[:, 2]).max()) == 0.0, {})

    start_at(0.5, 9)
    refined()
    again, why = refusals()
    record("C_an_older_start_is_carried",
           again.get("status") != "error" and "another start" not in why and starts.start_frame_of(sheet) == 9,
           {"refine": again, "passes": why})

    starts.back_to_first(bpy.context, [sheet])
    again, why = refusals()
    record("D_the_first_start_stays",
           again.get("status") == "error" and "another start" in again["message"] and "another start" in why,
           {"refine": again, "passes": why})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=120.0)
