# File: scenarios/bl_keep_folds.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Keeps Folds: one switch that sends a plastic bend, which keeps what is bent
# past the curvature of the Fold Radius.
#
#   A. radius_is_sent: rate 1000, no threshold angle, and the curvature
#      1 / Fold Radius; a group with the switch off sends no plastic bend.
#   B. only_the_tight_fold_stays: three equal flat strips are bent to a loop by
#      moving one end over the other, then let go without gravity. The plain one
#      and the one whose Fold Radius is smaller than the loop get flat again;
#      the one whose Fold Radius is larger than the loop stays bent.
#   C. same_radius_whatever_the_cells: the strips of that group are wound
#      onto a cylinder, held and let go. A curvature of 1 / Fold Radius springs
#      back and the rest stays, in the 6 mm and the 12 mm mesh and in both halves
#      of the graded one.
#   D. friction_holds_its_curvature: two more strips wound on the same cylinder,
#      with Keeps Folds off. The one with Bend Friction keeps about that
#      curvature, the one without gets flat.
#   E. half_a_share_keeps_half: a strip wound like those of C, with a Fold Share
#      of 0.5, keeps half of the curvature that they keep.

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

FRAME_COUNT = 150
CLOSED, LET_GO = 40, 50
NX, NY, STEP = 5, 25, 0.005
LENGTH = (NY - 1) * STEP
# One group, three meshes: cells of 6 mm, of 12 mm, and rows of both in one.
CYLINDER, TURNS = 0.030, 13
CELLS = {"Fine": [k * 0.006 for k in range(29)], "Coarse": [k * 0.012 for k in range(15)],
         "Graded": [k * 0.006 for k in range(14)] + [k * 0.012 for k in range(7, 15)]}


CELL_RADIUS = 0.060
# Two strips of the fine cells: the Bend Friction of each, 1/m.
FRICTION = {"Rubs": 10.0, "Slides": 0.0}
CLOTH = dict(shell_density=0.2, shell_young_modulus=5000.0, bend=20.0, bending_damping=0.02, enable_strain_limit=False)


def flat_rows(name, x, rows, step):
    # A flat strip with its rows at *rows* along Y, one vertex group for each row.
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x + i * step, y, 0.0) for y in rows for i in range(NX)], [],
                     [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
                      for k in range(len(rows) - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    for k in range(len(rows)):
        obj.vertex_groups.new(name=f"Row {k}").add(list(range(k * NX, (k + 1) * NX)), 1.0, "REPLACE")
    return obj


def wind(group, name, rows):
    # Onto the cylinder a little at a time, hold, and let go. Cloth that starts
    # bent does not crease from that, so it has to be bent here.
    def at(y, turn):
        k = turn / CYLINDER
        return np.array([0.0, np.sin(k * y) / k, (1.0 - np.cos(k * y)) / k]) if k else np.array([0.0, y, 0.0])

    for k, y in enumerate(rows):
        pin = group.create_pin(name, f"Row {k}")
        for q in range(1, TURNS + 1):
            step = at(y, q / TURNS) - at(y, (q - 1) / TURNS)
            first = 1 + (q - 1) * (CLOSED - 1) // TURNS
            if np.abs(step).max() > 0.0:
                pin.move_by(tuple(float(v) for v in step), first, 1 + q * (CLOSED - 1) // TURNS)
        pin.unpin(LET_GO)


def strip(name, x):
    # A flat strip along Y. The first two rows are held, the last two moved.
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x + i * STEP, k * STEP, 0.0) for k in range(NY) for i in range(NX)], [],
                     [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
                      for k in range(NY - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.vertex_groups.new(name="Held").add(list(range(2 * NX)), 1.0, "REPLACE")
    obj.vertex_groups.new(name="Moved").add(list(range((NY - 2) * NX, NY * NX)), 1.0, "REPLACE")
    return obj


try:
    dh = DriverHelpers(pkg, result)
    uuid_of = __import__(pkg + ".core.uuid_registry", fromlist=["x"]).get_or_create_object_uuid
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    dh.save_blend(PROBE_DIR, "keep_folds.blend")
    root = dh.configure_state(project_name="keep_folds", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    solver = dh.api.solver

    # The loop has a radius of about 15 mm. 4 mm is tighter than it ever gets.
    radii = {"Plain": None, "Gentle": 0.004, "Keeps": 0.040}
    strips = {}
    for k, (name, radius) in enumerate(radii.items()):
        obj = strips[name] = strip(name, 0.1 * k)
        group = solver.create_group(name, "SHELL")
        for key, value in CLOTH.items():
            setattr(group.param, key, value)
        if radius is not None:
            group.param.keep_folds = True
            group.param.fold_radius = radius
        group.add(obj.name)
        group.create_pin(obj.name, "Held")
        # Up and over, so that the flat strip leaves its plane in one direction.
        moved = group.create_pin(obj.name, "Moved")
        moved.move_by((0.0, -0.3 * LENGTH, 0.3 * LENGTH), 1, CLOSED // 2)
        moved.move_by((0.0, -0.5 * LENGTH, -0.25 * LENGTH), CLOSED // 2, CLOSED)
        moved.unpin(LET_GO)
    cells = solver.create_group("Cells", "SHELL")
    for key, value in CLOTH.items():
        setattr(cells.param, key, value)
    cells.param.keep_folds = True
    cells.param.fold_radius = CELL_RADIUS
    for k, (name, rows) in enumerate(CELLS.items()):
        strips[name] = flat_rows(name, 0.4 + 0.1 * k, rows, 0.012 if name == "Coarse" else 0.006)
        cells.add(name)
        wind(cells, name, rows)
    for k, (name, friction) in enumerate(FRICTION.items()):
        strips[name] = flat_rows(name, 0.8 + 0.1 * k, CELLS["Fine"], 0.006)
        group = solver.create_group(name, "SHELL")
        for key, value in CLOTH.items():
            setattr(group.param, key, value)
        group.param.bend_friction = friction
        group.param.bend_friction_range = 5.0
        group.add(name)
        wind(group, name, CELLS["Fine"])

    strips["Half"] = flat_rows("Half", 1.0, CELLS["Fine"], 0.006)
    half = solver.create_group("Half", "SHELL")
    for key, value in CLOTH.items():
        setattr(half.param, key, value)
    half.param.keep_folds = True
    half.param.fold_radius = CELL_RADIUS
    half.param.fold_share = 0.5
    half.add("Half")
    wind(half, "Half", CELLS["Fine"])

    # ----- A ------------------------------------------------------
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    params = DriverHelpers.decode_addon_blob(param_bytes)["group"]
    keys = ("bend-plasticity", "bend-plasticity-threshold", "bend-plasticity-curvature")

    def sent(name):
        values = next(p for p, _names, uuids in params if uuid_of(strips[name]) in uuids)
        return [float(values[k]) for k in keys]

    share = {n: float(next(p for p, _names, uuids in params if uuid_of(strips[n]) in uuids)["bend-plasticity-share"]) for n in strips}
    want = {n: [1000.0, 0.0, 1.0 / r] for n, r in dict(radii, **dict.fromkeys(CELLS, CELL_RADIUS)).items() if r}
    seen = {n: sent(n) for n in strips}
    dh.record("A_radius_is_sent", seen["Plain"][0] == seen["Plain"][2] == 0.0
              and all(np.allclose(seen[n], want[n], rtol=1e-6) for n in want)
              and all(v == (0.5 if n == "Half" else 1.0) for n, v in share.items()),
              {"sent": seen, "expected": want, "share": share})

    # ----- B ------------------------------------------------------
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "keep_folds:build", timeout=120.0)
    dh.run_and_wait(timeout=240.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def turned(rows):
        # Degrees the strip turns through from one end to the other.
        middle = rows.reshape(-1, NX, 3).mean(axis=1)
        way = np.diff(middle, axis=0)
        way /= np.linalg.norm(way, axis=1)[:, None]
        return float(np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1.0, 1.0)).sum()))

    moved = {n: dh.read_pc2(dh.find_pc2_for(o)) for n, o in strips.items()}
    closed = {n: turned(m[LET_GO - 2]) for n, m in moved.items()}
    after = {n: float(np.mean([turned(f) for f in m[-15:]])) for n, m in moved.items()}
    dh.record("B_only_the_tight_fold_stays",
              min(closed[n] for n in radii) > 180.0
              # Not to zero: the sum counts every little wave of a strip that still swings.
              and all(after[n] < 0.1 * closed[n] for n in ("Plain", "Gentle"))
              and abs(after["Gentle"] - after["Plain"]) < 0.02 * closed["Plain"]
              and after["Keeps"] > 0.5 * closed["Keeps"],
              {"closed_deg": closed, "after_deg": after, "solver": dh.facade.engine.state.solver.name})

    # ----- C ------------------------------------------------------
    def bends(rows):
        # The curvature at each row but the first and the last, 1/m.
        middle = rows.reshape(-1, NX, 3).mean(axis=1)
        way = np.diff(middle, axis=0)
        size = np.linalg.norm(way, axis=1)
        turn = np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1) / (size[1:] * size[:-1]), -1.0, 1.0))
        return 2.0 * turn / (size[1:] + size[:-1])

    kept = {}
    for n, rows in CELLS.items():
        held, free = bends(moved[n][LET_GO - 2]), np.mean([bends(f) for f in moved[n][-15:]], axis=0)
        at, cell = np.array(rows[1:-1]), np.diff(rows)
        # The free ends unbend a little further, and between the two sizes there is no one angle.
        inside = (at > 0.035) & (at < rows[-1] - 0.035)
        for part, size in (("6 mm", 0.006), ("12 mm", 0.012)):
            here = inside & (abs(cell[:-1] - size) < 1e-6) & (abs(cell[1:] - size) < 1e-6)
            if here.any():
                kept[f"{n}, {part}"] = [float(1.0 / held[here].mean()), float(1.0 / free[here].mean())]
    want = 1.0 / (1.0 / CYLINDER - 1.0 / CELL_RADIUS)
    # 10 % is allowed: the diagonal edge of each cell also takes a part of the
    # bend, and how large a part depends on the shape of the cell.
    dh.record("C_same_radius_whatever_the_cells",
              len(kept) == 4 and all(abs(after_ / want - 1.0) < 0.1 for _held, after_ in kept.values()),
              {"held_and_kept_radius_m": kept, "expected": want})

    # ----- D ------------------------------------------------------
    bent = {}
    for n in FRICTION:
        rows = np.array(CELLS["Fine"])[1:-1]
        inside = (rows > 0.035) & (rows < CELLS["Fine"][-1] - 0.035)
        bent[n] = float(np.mean([bends(f)[inside].mean() for f in moved[n][-15:]]))
    dh.record("D_friction_holds_its_curvature",
              abs(bent["Rubs"] / FRICTION["Rubs"] - 1.0) < 0.2 and bent["Slides"] < 0.2 * FRICTION["Rubs"],
              {"kept_1_per_m": bent, "friction_1_per_m": FRICTION})

    # ----- E ------------------------------------------------------
    rows = np.array(CELLS["Fine"])[1:-1]
    inside = (rows > 0.035) & (rows < CELLS["Fine"][-1] - 0.035)
    half_kept, all_kept = (float(np.mean([bends(f)[inside].mean() for f in moved[n][-15:]])) for n in ("Half", "Fine"))
    dh.record("E_half_a_share_keeps_half", abs(half_kept / all_kept - 0.5) < 0.1,
              {"kept_1_per_m": half_kept, "with_share_1": all_kept})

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
