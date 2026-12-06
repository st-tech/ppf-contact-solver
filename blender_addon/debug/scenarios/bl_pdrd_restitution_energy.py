# File: scenarios/bl_pdrd_restitution_energy.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A PDRD body with a Restitution never comes back from a bounce with more
# energy than it brought in.
#
# THE SCENE is the case that gained the most before the solver's energy guard
# (`driver/restitution.rs`): Restitution 1, frictionless, under gravity, over
# an invisible wall, at the rig's step of 0.01 s. A ball is dropped, and a
# tilted cube is dropped onto it from higher up, so the two strike each other
# and the wall in turn. Without the guard such a pair ended a run with over
# twice the energy it was dropped with. Kept small for CI: two coarse bodies,
# short drops, 60 frames.
#
# THE WITNESS is the solver's own record, `restitution.energy`: the summed
# kinetic and gravitational energy of the bodies with a Restitution, written at
# every step where none of them touches anything. There the bodies hold no
# contact energy, so the record is their whole energy, exactly.
#
# Subtests:
#   A_energy_recorded      the run finishes and the record holds enough free
#                          steps to judge (at least 10).
#   B_energy_never_rises   no record exceeds the one before it, nor the first,
#                          by more than float32 rounding (1e-5 of the first).
#   C_keeps_bouncing       the guard removes only what was gained: the bodies
#                          still hold at least 30% of their energy at the end.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
BACKENDS = ("real",)
NOT_PARALLELIZABLE = True


_DRIVER_BODY = r"""
import glob
import os
import time
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
START = time.time()
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT_NAME = "<<PROJECT_NAME>>"
PROJECT_ROOT = "<<PROJECT_ROOT>>"
FRAMES = 60
RADIUS = 0.1
# Float32 rounding of the carried velocity: the largest rise the guard leaves
# was measured at 2e-6 of the energy (Metal and CUDA), the smallest gain the
# guard removes at 1e-3.
ROUNDING = 1e-5


def phase(name):
    result["phases"].append([name, round(time.time() - START, 2)])


def energy_record():
    # The newest `restitution.energy.out` under the project: one line per
    # record, the time first and the energy last.
    hits = glob.glob(os.path.join(PROJECT_ROOT, "**", "restitution.energy.out"),
                     recursive=True)
    if not hits:
        return []
    hits.sort(key=os.path.getmtime, reverse=True)
    values = []
    for line in open(hits[0]):
        parts = line.replace(",", " ").split()
        try:
            values.append(float(parts[-1]))
        except (ValueError, IndexError):
            pass
    return values


def add_cube(name, location, tilt):
    bpy.ops.mesh.primitive_cube_add(size=2 * RADIUS, location=location,
                                    rotation=tilt)
    obj = bpy.context.object
    obj.name = name
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    return obj


try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = FRAMES

    bpy.ops.mesh.primitive_ico_sphere_add(subdivisions=2, radius=RADIUS,
                                          location=(0.0, 0.0, 0.3))
    ball = bpy.context.object
    ball.name = "Ball"
    bpy.context.view_layer.update()
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    add_cube("Cube", (0.09, 0.03, 0.6), (0.26, 0.0, 0.44))

    dh.save_blend(PROBE_DIR, "pdrd_restitution_energy.blend")
    root = dh.configure_state(project_name=PROJECT_NAME, frame_count=FRAMES,
                              gravity=(0.0, 0.0, -9.8))
    root.state.disable_contact = False
    dh.api.solver.add_wall((0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
    groups_mod = __import__(pkg + ".models.groups",
                            fromlist=["get_group_slot_index"])
    addon_root = dh.groups.get_addon_data(scene)
    for name in ("Ball", "Cube"):
        group = dh.api.solver.create_group(name + "Group", "PDRD")
        group.add(name)
        rna = getattr(addon_root, "object_group_%d"
                      % groups_mod.get_group_slot_index(scene, group.uuid))
        rna.friction = 0.0
        rna.pdrd_restitution = 1.0
    phase("scene")

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    data_bytes, param_bytes = dh.encode_payload()
    built, text, frame, energy = True, "", None, []
    try:
        dh.build_and_wait(data_bytes, param_bytes,
                          message="restitution energy", timeout=240.0)
    except RuntimeError as error:
        built, text = False, str(error)
    phase("build")
    if built:
        dh.run_and_wait(timeout=900.0)
        phase("run")
        dh.force_frame_query(expected_frames=FRAMES - 1, timeout=60.0)
        state = dh.facade.engine.state
        frame = int(state.frame) if state.solver.name != "FAILED" else -1
        phase("query to frame %d" % frame)
        energy = energy_record()

    E = np.asarray(energy, dtype=np.float64)
    first = float(E[0]) if E.size else None
    rises = np.diff(E) if E.size > 1 else np.zeros(0)
    worst_step = float(rises.max()) if rises.size else None
    worst_total = float(E.max() - E[0]) if E.size else None
    dh.record("A_energy_recorded",
              built and frame is not None and frame >= FRAMES - 1 and E.size >= 10,
              {"error": text[-600:], "frame": frame, "records": int(E.size)})
    dh.record("B_energy_never_rises",
              E.size >= 10 and first > 0.0
              and worst_step <= ROUNDING * first and worst_total <= ROUNDING * first,
              {"first": first,
               "worst_rise_over_first": None if first is None else worst_step / first,
               "peak_over_first": None if first is None else float(E.max()) / first,
               "rises": int((rises > 0.0).sum())})
    dh.record("C_keeps_bouncing",
              E.size >= 10 and first > 0.0 and float(E[-1]) >= 0.3 * first,
              {"last_over_first": None if first is None else float(E[-1]) / first})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
        .replace("<<PROJECT_NAME>>", ctx.project_name)
        .replace("<<PROJECT_ROOT>>", ctx.project_root.replace("\\", "/"))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 1200.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    verdict.setdefault("notes", []).append(
        "phases: " + ", ".join("%s %.1f" % (n, t) for n, t in result.get("phases", [])))
    return verdict
