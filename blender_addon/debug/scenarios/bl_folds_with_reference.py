# File: scenarios/bl_folds_with_reference.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Keeps Folds beside a pressed fold (Rest Angle: From Reference Geometry). Two
# strips start folded by 60 degrees across the middle, as their reference is. The
# fold is held while the half beyond it is bent, then both are let go without
# gravity. One Keeps Folds.
# Two more start flat beside the same reference, and one of them Keeps Folds.
#
#   A. the_solver_reads_it: the bend plasticity of half the strips, and no
#      other, is in the parameters the solver prints (param_summary.txt).
#   B. a_pressed_fold_takes_new_ones: both strips end folded across the middle;
#      only the one that Keeps Folds stays bent beside the fold as well.
#   C. a_pressed_fold_opens_from_flat: Keeps Folds does not take the flat start
#      for a bend. The strip folds as far as the one without it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: the emulator has no elasticity.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

FRAME_COUNT = 200
CLOSED, LET_GO = 40, 50
NX, NY, STEP = 5, 25, 0.005
LENGTH = (NY - 1) * STEP
BACK = 0.08 * LENGTH


def strip(name, x):
    # A flat strip along Y. The first two rows stay held, those up to just past the
    # middle are held for a while, and the last two are moved.
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x + i * STEP, k * STEP, 0.0) for k in range(NY) for i in range(NX)], [],
                     [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
                      for k in range(NY - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.vertex_groups.new(name="Held").add(list(range(2 * NX)), 1.0, "REPLACE")
    obj.vertex_groups.new(name="Clamped").add(list(range(2 * NX, (NY // 2 + 3) * NX)), 1.0, "REPLACE")
    obj.vertex_groups.new(name="Moved").add(list(range((NY - 2) * NX, NY * NX)), 1.0, "REPLACE")
    return obj


try:
    dh = DriverHelpers(pkg, result)
    import glob, os
    uuid_of = __import__(pkg + ".core.uuid_registry", fromlist=["x"]).get_or_create_object_uuid
    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    dh.save_blend(PROBE_DIR, "folds_with_reference.blend")
    root = dh.configure_state(project_name="folds_with_reference", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    root.state.step_size = 0.002
    root.state.vertex_air_damp = 0.001
    solver = dh.api.solver

    MIDDLE = NY // 2

    def press_fold(obj):
        for v in obj.data.vertices:
            past = v.co.y - MIDDLE * STEP
            if past > 0.0:
                v.co.y = MIDDLE * STEP + 0.5 * past
                v.co.z = past * 3.0 ** 0.5 / 2.0

    strips = {}
    for k, name in enumerate(("Pressed", "Worn", "Opens", "Opens and keeps")):
        obj, folded = strip(name, k), strip(name + " cut", k)
        strips[name] = obj
        press_fold(folded)
        if not name.startswith("Opens"):
            press_fold(obj)
        group = solver.create_group(name, "SHELL")
        for key, value in dict(shell_density=1.0, shell_young_modulus=5000.0, bend=6.2,
                               bending_damping=0.1, enable_strain_limit=False).items():
            setattr(group.param, key, value)
        group.add(obj.name)
        rna = groups.get_group_by_uuid(bpy.context.scene, group.uuid)
        rna.bend_rest_angle_source = "FROM_REFERENCE"
        rna.assigned_objects[0].bend_ref_uuid = uuid_of(folded)
        if name in ("Worn", "Opens and keeps"):
            rna.keep_folds, rna.fold_radius = True, 0.040
        group.create_pin(obj.name, "Held")
        if name.startswith("Opens"):
            continue
        moved = group.create_pin(obj.name, "Moved")
        # To one side and a little back towards the fold, so that it bends without crumpling.
        moved.move_by((0.0, -0.5 * BACK - 0.2 * LENGTH, -0.5 * 3.0 ** 0.5 * BACK), 1, CLOSED)
        group.create_pin(obj.name, "Clamped").unpin(LET_GO)
        moved.unpin(LET_GO)

    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "folds_with_reference:build", timeout=120.0)
    dh.run_and_wait(timeout=240.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    # ----- A ------------------------------------------------------
    with open(os.path.join(dh.facade.engine.state.remote_root, "session", "param_summary.txt")) as fh:
        read = [line.strip() for line in fh if "plasticity" in line]
    bent = [line for line in read if line.startswith("bend-plasticity:")]
    dh.record("A_the_solver_reads_it", len(bent) == 1 and "max: 1.0000e3, min: 0.0000e0, mean: 5.0000e2" in bent[0],
              {"read": read})

    # ----- B ------------------------------------------------------
    def turns(rows):
        # Degrees the strip turns through at each row but the first and last.
        middle = rows.reshape(NY, NX, 3).mean(axis=1)
        way = np.diff(middle, axis=0)
        way /= np.linalg.norm(way, axis=1)[:, None]
        return np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1.0, 1.0)))

    moved = {n: dh.read_pc2(dh.find_pc2_for(o)) for n, o in strips.items()}
    fold, beside, bent, rest = {}, {}, {}, {}
    for n, m in moved.items():
        bent[n] = [round(float(x), 1) for x in turns(m[LET_GO - 2])]
        at_rest = np.mean([turns(f) for f in m[-15:]], axis=0)
        rest[n] = [round(float(x), 1) for x in at_rest]
        fold[n] = float(at_rest[MIDDLE - 1])
        # The sharpest bend past the fold, without the two rows that were moved.
        beside[n] = float(at_rest[MIDDLE:-2].max())
    dh.record("B_a_pressed_fold_takes_new_ones",
              all(abs(fold[n] - 60.0) < 12.0 for n in ("Pressed", "Worn"))
              and beside["Worn"] > 30.0 and beside["Pressed"] < 0.5 * beside["Worn"],
              {"fold_deg": fold, "beside_deg": beside, "bent": bent, "at_rest": rest, "solver": dh.facade.engine.state.solver.name})

    # ----- C ------------------------------------------------------
    dh.record("C_a_pressed_fold_opens_from_flat",
              fold["Opens"] > 30.0 and abs(fold["Opens and keeps"] - fold["Opens"]) < 10.0,
              {"fold_deg": fold})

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
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 400.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
