# File: scenarios/bl_solid_skin_strain_limit.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A solid skin's STRAIN LIMIT (issue #169, requested after the skin shipped):
# with Skin and Skin Strain Limit on, a Solid group's surface triangles take
# the shell strain limiter, so a very soft body cannot stretch its skin past
# the limit. The skin needs no stiffness for it: Skin Young's Modulus is 0 here,
# so the limit is the only thing the skin does.
#
# Two identical soft balls (icospheres, Stable NeoHookean, Poisson 0.45, a very
# low Young's modulus) fall onto a static floor under gravity, each in its own
# Solid group. Ball "Limited" has Skin on with Skin Young's Modulus 0 and a
# Skin Strain Limit; ball "Plain" has neither. Both flatten on the floor.
#
#   A. encodes_skin_strain_limit_for_solid_only - the Limited group ships
#                                    skin-strain-limit as a fraction and
#                                    skin-young-mod 0, the Plain group ships
#                                    skin-strain-limit 0, and a Shell group
#                                    ships neither skin key.
#   B. build_and_run               - the solver builds and runs every frame.
#   C. both_settle_on_the_floor    - both balls end finite, resting on the
#                                    floor (lowest point within 2 cm of it).
#   D. skin_limit_holds            - THE RESULT IS ADMITTED, not just
#                                    dispatched: the Plain ball's surface
#                                    stretches past the limit (so the scene
#                                    can tell), and the Limited ball's does not.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 60
TAIL = 15
RADIUS = 0.25
LIFT = 0.01
LIMIT_PERCENT = 2.0
# What the check leaves the limiter: the barrier holds the strain under the
# limit, and an edge of the ball's surface mesh is measured against its
# length in frame 0.
SLACK = 0.01


def make_ball(name, x):
    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=3, radius=RADIUS, location=(x, 0.0, RADIUS + LIFT)
    )
    obj = bpy.context.active_object
    obj.name = name
    return obj


def raw_group(dh, name):
    for g in dh.groups.iterate_active_object_groups(bpy.context.scene):
        if g.name == name:
            return g
    return None


def edge_pairs(obj):
    mesh = obj.data
    pairs = np.empty(len(mesh.edges) * 2, dtype=np.int64)
    mesh.edges.foreach_get("vertices", pairs)
    return pairs.reshape(-1, 2)


def edge_stretch(p, pairs):
    # The largest edge length over its length in the first frame.
    rest = np.linalg.norm(p[0][pairs[:, 0]] - p[0][pairs[:, 1]], axis=1)
    worst = 0.0
    for f in p[-TAIL:]:
        length = np.linalg.norm(f[pairs[:, 0]] - f[pairs[:, 1]], axis=1)
        worst = max(worst, float((length / rest).max()))
    return worst


try:
    dh = DriverHelpers(pkg, result)
    encoder_pkg = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = FRAME_COUNT
    scene.frame_set(1)

    bpy.ops.mesh.primitive_plane_add(size=4.0, location=(0.0, 0.0, 0.0))
    floor = bpy.context.active_object
    floor.name = "Floor"
    plain = make_ball("PlainBall", -0.6)
    limited = make_ball("LimitedBall", 0.6)
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=4, y_subdivisions=4, size=0.5, location=(0.0, 2.0, 1.0)
    )
    sheet = bpy.context.active_object
    sheet.name = "SkinSheet"

    dh.save_blend(PROBE_DIR, "solid_skin_strain_limit.blend")
    root = dh.configure_state(
        project_name="solid_skin_strain_limit",
        frame_count=FRAME_COUNT,
        gravity=(0.0, 0.0, -9.8),
    )
    root.state.disable_contact = False

    dh.api.solver.create_group("Floor", "STATIC").add(floor.name)
    dh.api.solver.create_group("Plain", "SOLID").add(plain.name)
    dh.api.solver.create_group("Limited", "SOLID").add(limited.name)
    dh.api.solver.create_group("Sheets", "SHELL").add(sheet.name)
    for gname in ("Plain", "Limited"):
        g = raw_group(dh, gname)
        g.solid_model = "STABLE_NEOHOOKEAN"
        g.solid_young_modulus = 5.0
        g.solid_poisson_ratio = 0.45
        g.deformation_damping = 0.01
    lg = raw_group(dh, "Limited")
    lg.enable_skin = True
    lg.skin_young_modulus = 0.0
    lg.enable_skin_strain_limit = True
    lg.skin_strain_limit_percent = LIMIT_PERCENT
    # A Shell group with both on ships neither: the strip loop keeps the keys
    # for Solid groups only.
    shell = raw_group(dh, "Sheets")
    shell.enable_skin = True
    shell.enable_skin_strain_limit = True

    # --- A: what ships ---
    _data, param_bytes, _d, _h = encoder_pkg.prepare_upload(bpy.context)
    params = DriverHelpers.decode_addon_blob(param_bytes)
    by_name = {}
    for group_params, names, _uuids in params.get("group", []):
        for n in names:
            by_name[n] = group_params
    lp = by_name.get(limited.name, {})
    pp = by_name.get(plain.name, {})
    hp = by_name.get(sheet.name, {})
    ok_a = (
        abs(float(lp.get("skin-strain-limit", -1)) - LIMIT_PERCENT / 100.0) < 1e-6
        and float(lp.get("skin-young-mod", -1)) == 0.0
        and float(pp.get("skin-strain-limit", -1)) == 0.0
        and "skin-strain-limit" not in hp
        and "skin-young-mod" not in hp
    )
    dh.record("A_encodes_skin_strain_limit_for_solid_only", ok_a, {
        "limited": {k: float(v) for k, v in lp.items() if k.startswith("skin")},
        "plain": {k: float(v) for k, v in pp.items() if k.startswith("skin")},
        "shell_keys": sorted(k for k in hp if k.startswith("skin")),
    })
    # The sheet only checked the strip loop; it takes no part in the run.
    shell.active = False

    # --- B/C/D: run it, and read what the solver did ---
    data_bytes, param_bytes, _d2, _h2 = encoder_pkg.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "skin_limit:build", timeout=300.0)
    saw_running = dh.run_and_wait(timeout=600.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT, timeout=60.0)
    frame = dh.facade.engine.state.frame
    dh.record("B_build_and_run",
              bool(saw_running) and frame >= FRAME_COUNT - 1,
              {"frame": int(frame), "solver": dh.facade.engine.state.solver.name})

    applied, total = dh.fetch_and_drain()
    pairs = edge_pairs(plain)
    out = {}
    for label, obj in (("plain", plain), ("limited", limited)):
        p = dh.read_pc2(dh.find_pc2_for(obj))
        out[label] = {
            "finite": bool(np.isfinite(p).all()),
            # The PC2 holds object-local positions; the floor is at world 0.
            "lowest": float(p[-1][:, 2].min() + obj.location.z),
            "edge_stretch": edge_stretch(p, pairs),
            "frames": int(p.shape[0]),
        }
    pl, lm = out["plain"], out["limited"]
    dh.record(
        "C_both_settle_on_the_floor",
        pl["finite"] and lm["finite"]
        and abs(pl["lowest"]) < 0.02 and abs(lm["lowest"]) < 0.02,
        {"plain_lowest": pl["lowest"], "limited_lowest": lm["lowest"],
         "applied": applied, "total": total},
    )
    bound = 1.0 + LIMIT_PERCENT / 100.0 + SLACK
    dh.record(
        "D_skin_limit_holds",
        pl["edge_stretch"] > bound and lm["edge_stretch"] <= bound,
        dict(out, bound=bound),
    )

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 900.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
