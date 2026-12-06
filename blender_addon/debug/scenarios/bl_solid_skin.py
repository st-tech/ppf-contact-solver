# File: scenarios/bl_solid_skin.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A solid's taut skin (issue #169): with Skin on, a Solid group's surface takes
# a stretch stiffness of its own, a membrane over the interior the tetrahedra
# carry, so a soft body can sit inside a taut surface like a water skin.
#
# Two identical soft balls (icospheres, Stable NeoHookean, Poisson 0.45, a low
# Young's modulus) rest on a static floor under gravity, each in its own Solid
# group. Ball "Skinned" has Skin on; ball "Plain" does not. Both start a
# hair above the floor and settle on it. The checks:
#
#   A. encodes_skin_for_solid_only - the Skinned group ships its
#                                    skin-young-mod and skin-poiss-rat, the
#                                    Plain group ships skin-young-mod 0, and a
#                                    Shell group ships neither.
#   B. build_and_run               - the solver builds and runs every frame.
#   C. both_settle_on_the_floor    - both balls end finite, resting on the
#                                    floor (lowest point within 2 cm of it).
#   D. skin_holds_the_shape        - THE RESULT IS ADMITTED, not just
#                                    dispatched: averaged over the last
#                                    frames, the Skinned ball sags by at most
#                                    80% of what the Plain ball does, and its
#                                    surface stretches less.
#
# Each ball's enclosed volume relative to its start is recorded in D's
# details for the volume-preservation measurement, without a pass bound.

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
FRAME_COUNT = 120
TAIL = 20
RADIUS = 0.25
LIFT = 0.01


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


def tri_faces(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    tris = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
    mesh.loop_triangles.foreach_get("vertices", tris)
    return tris.reshape(-1, 3)


def area_volume(p, tris):
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1).sum()
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    return float(area), float(abs(volume))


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
    skinned = make_ball("SkinnedBall", 0.6)
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=4, y_subdivisions=4, size=0.5, location=(0.0, 2.0, 1.0)
    )
    sheet = bpy.context.active_object
    sheet.name = "SkinSheet"

    dh.save_blend(PROBE_DIR, "solid_skin.blend")
    root = dh.configure_state(
        project_name="solid_skin",
        frame_count=FRAME_COUNT,
        gravity=(0.0, 0.0, -9.8),
    )
    root.state.disable_contact = False

    dh.api.solver.create_group("Floor", "STATIC").add(floor.name)
    dh.api.solver.create_group("Plain", "SOLID").add(plain.name)
    dh.api.solver.create_group("Skinned", "SOLID").add(skinned.name)
    dh.api.solver.create_group("Sheets", "SHELL").add(sheet.name)
    for gname in ("Plain", "Skinned"):
        g = raw_group(dh, gname)
        g.solid_model = "STABLE_NEOHOOKEAN"
        g.solid_young_modulus = 20.0
        g.solid_poisson_ratio = 0.45
        g.deformation_damping = 0.01
    sg = raw_group(dh, "Skinned")
    sg.enable_skin = True
    sg.skin_young_modulus = 2000.0
    sg.skin_poisson_ratio = 0.3
    # A Shell group with Skin on ships no skin: the strip loop keeps the keys
    # for Solid groups only.
    shell = raw_group(dh, "Sheets")
    shell.enable_skin = True

    # --- A: what ships ---
    _data, param_bytes, _d, _h = encoder_pkg.prepare_upload(bpy.context)
    params = DriverHelpers.decode_addon_blob(param_bytes)
    by_name = {}
    for group_params, names, _uuids in params.get("group", []):
        for n in names:
            by_name[n] = group_params
    sp = by_name.get(skinned.name, {})
    pp = by_name.get(plain.name, {})
    hp = by_name.get(sheet.name, {})
    ok_a = (
        abs(float(sp.get("skin-young-mod", -1)) - 2000.0) < 1e-3
        and abs(float(sp.get("skin-poiss-rat", -1)) - 0.3) < 1e-6
        and float(pp.get("skin-young-mod", -1)) == 0.0
        and "skin-young-mod" not in hp
        and "skin-poiss-rat" not in hp
    )
    dh.record("A_encodes_skin_for_solid_only", ok_a, {
        "skinned": {k: float(v) for k, v in sp.items() if k.startswith("skin")},
        "plain": {k: float(v) for k, v in pp.items() if k.startswith("skin")},
        "shell_keys": sorted(k for k in hp if k.startswith("skin")),
    })
    # The sheet only checked the strip loop; it takes no part in the run.
    shell.active = False

    # --- B/C/D: run it, and read what the solver did ---
    data_bytes, param_bytes, _d2, _h2 = encoder_pkg.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "skin:build", timeout=300.0)
    saw_running = dh.run_and_wait(timeout=600.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT, timeout=60.0)
    frame = dh.facade.engine.state.frame
    dh.record("B_build_and_run",
              bool(saw_running) and frame >= FRAME_COUNT - 1,
              {"frame": int(frame), "solver": dh.facade.engine.state.solver.name})

    applied, total = dh.fetch_and_drain()
    tris = tri_faces(plain)
    out = {}
    for label, obj in (("plain", plain), ("skinned", skinned)):
        p = dh.read_pc2(dh.find_pc2_for(obj))
        a0, v0 = area_volume(p[0], tris)
        tail = p[-TAIL:]
        heights = [float(f[:, 2].max() - f[:, 2].min()) for f in tail]
        areas, vols = zip(*(area_volume(f, tris) for f in tail))
        out[label] = {
            "finite": bool(np.isfinite(p).all()),
            # The PC2 holds object-local positions; the floor is at world 0.
            "lowest": float(tail[-1][:, 2].min() + obj.location.z),
            "height": float(np.mean(heights)),
            "sag": float(2.0 * RADIUS - np.mean(heights)),
            "area_ratio": float(np.mean(areas) / a0),
            "volume_ratio": float(np.mean(vols) / v0),
            "frames": int(p.shape[0]),
        }
    pl, sk = out["plain"], out["skinned"]
    dh.record(
        "C_both_settle_on_the_floor",
        pl["finite"] and sk["finite"]
        and abs(pl["lowest"]) < 0.02 and abs(sk["lowest"]) < 0.02,
        {"plain_lowest": pl["lowest"], "skinned_lowest": sk["lowest"],
         "applied": applied, "total": total},
    )
    dh.record(
        "D_skin_holds_the_shape",
        pl["sag"] > 0.0
        and sk["sag"] <= 0.8 * pl["sag"]
        and sk["area_ratio"] < pl["area_ratio"],
        out,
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
