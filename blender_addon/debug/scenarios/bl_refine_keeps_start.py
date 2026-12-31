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
#   E. writing_a_mesh_is_in_steps: the event loop can turn between the parts of
#      writing a refined mesh, and ending the run there leaves nothing of it.
#   F. an_undone_run_ends_quietly: an undo frees the meshes being made, and
#      ending the run then does not touch them.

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
    "E_writing_a_mesh_is_in_steps",
    "F_an_undone_run_ends_quietly",
)

_DRIVER_BODY = r"""
import os
import types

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

    # The event loop can turn between the parts of writing a refined mesh.
    must("restore_original_meshes")
    sheet.vertex_groups.new(name="Half").add(list(range(len(sheet.data.vertices))), 0.5, "REPLACE")
    ticks, seen, real = [0], [], {}
    refine._VERTICES = 8

    def staged(name):
        real[name] = getattr(refine, name)

        def wrapper(*args, **kwargs):
            seen.append((name, ticks[0]))
            return real[name](*args, **kwargs)

        setattr(refine, name, wrapper)

    def step_through(until=None, undone=False):
        pretend()
        ticks[0] = 0
        del seen[:]
        job = types.SimpleNamespace(progress=0.0, wrote=False, stale=False)
        before = set(bpy.data.meshes)
        steps = refine.refine_steps(bpy.context, [sheet], 2.0, job)
        try:
            while not seen or seen[-1][0] != until:
                next(steps)
                ticks[0] += 1
        except StopIteration:
            pass
        if undone:
            for made in set(bpy.data.meshes) - before:
                bpy.data.meshes.remove(made)
            job.stale = True
        try:
            steps.close()
        except ReferenceError as exc:
            return str(exc)
        return ""

    parts = ("_plain_mesh", "_carry_attributes", "_carry_shape_keys", "_give_meshes")
    for name in parts:
        staged(name)
    try:
        coarse, held = sheet.data, len(bpy.data.meshes)
        step_through("_carry_attributes")
        left = (sheet.data == coarse, len(bpy.data.meshes) - held)
        undone = (step_through("_carry_attributes", True), sheet.data == coarse,
                  len(bpy.data.meshes) - held)
        step_through()
    finally:
        for name in parts:
            setattr(refine, name, real[name])
    at = [tick for _name, tick in seen]
    weights = {round(g.weight, 4) for v in sheet.data.vertices for g in v.groups}
    many = len(sheet.data.vertices)
    record("E_writing_a_mesh_is_in_steps",
           [name for name, _tick in seen] == list(parts) and at == sorted(set(at))
           and at[1] - at[0] >= many // 8 and weights == {0.5}
           and many > len(coarse.vertices) and left == (True, 0),
           {"seen": list(seen), "vertices": many, "weights": sorted(weights), "canceled": left})
    record("F_an_undone_run_ends_quietly", undone == ("", True, 0), {"undone": undone})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY)


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=120.0)
