# File: scenarios/bl_rest_shape_shape_key_anim.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The animated elastic rest shape (issue #169): a shell whose Rest Shape is
# "Shape Key Mix (Animated)" takes its stretch rest shape from its own
# shape-key mix, and when the keys' Values are animated, the rest shape
# follows the mix through the simulation with no pin, so the cloth itself
# changes size.
#
# The scene holds three identical flat strips in one Shell group, each with a
# flat Basis and a "Shorten" key that scales the strip to 60% of its length.
# Strip A keys Shorten's Value from 0 at frame 1 to 1 at frame 21 (linear)
# and takes its rest shape from the mix; strip B takes its rest shape from
# the mix but leaves Shorten at 0; strip C keys Shorten like A but keeps the
# Starting Pose rest shape. A Solid group holds an icosphere whose "Grow" key
# scales it by GROW, keyed like strip A, with its rest shape from the mix and
# a Skin on, whose rest shape must grow with it: a skin left at the starting
# size would hold the ball back from GROW.
# Gravity and contact are off and nothing is pinned, so the only thing that
# can change a strip's length or the ball's size is its rest shape. The
# checks:
#
#   A. animated_mix_ships_schedule  - strip A ships a schedule: offsets from
#                                     0 through the end of the ramp and the
#                                     last frame, the held stretch dropped,
#                                     and the frame half way up the ramp at
#                                     the half-shortened mix.
#   B. static_mix_ships_one_frame   - strip B ships its mix as one keyframe.
#   C. starting_pose_ships_nothing  - strip C, whose keys animate but whose
#                                     rest shape is its Starting Pose, ships
#                                     no schedule.
#   D. refuses_strain_limit         - a Strain Limit in the group refuses the
#                                     upload, naming the object.
#   E. refuses_plasticity           - Plasticity in the group refuses it too.
#   F. solid_ships_schedule         - the ball ships its mix over its Blender
#                                     vertices, ending at the grown key.
#   G. build_and_run                - the solver builds and runs every frame
#                                     with the schedule in play.
#   H. rest_shape_follows_the_mix   - THE RESULT IS ADMITTED, not just
#                                     dispatched: strip A ends near 60% of its
#                                     length, is shorter late than early, and
#                                     strips B and C keep their length.
#   I. solid_follows_the_mix        - the ball, interior included, ends near
#                                     GROW times its radius, evenly (a radius
#                                     spread of under 5%), and is larger late
#                                     than early.
#   J. cube_rounds_into_a_sphere    - a Solid cube whose key rounds it into a
#                                     sphere builds and ends round, though
#                                     tetrahedra along its edges must flatten
#                                     on the way (issue #172).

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
NX = 24
NY = 4
LENGTH = 1.0
WIDTH = 0.2
SHORT = 0.6
RADIUS = 0.25
GROW = 1.3


def make_strip(name, y_offset, animate):
    verts = [((i / NX - 0.5) * LENGTH, (j / NY - 0.5) * WIDTH, 0.0)
             for i in range(NX + 1) for j in range(NY + 1)]
    faces = [(i * (NY + 1) + j, (i + 1) * (NY + 1) + j,
              (i + 1) * (NY + 1) + j + 1, i * (NY + 1) + j + 1)
             for i in range(NX) for j in range(NY)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (0.0, y_offset, 0.0)
    obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name="Shorten", from_mix=False)
    for p in key.data:
        x, y, z = p.co
        p.co = (x * SHORT, y, z)
    key.value = 0.0
    if animate:
        key.keyframe_insert("value", frame=1)
        key.value = 1.0
        key.keyframe_insert("value", frame=21)
        key.value = 0.0
    return obj


def strip_length(p):
    # Mean x extent over the strip's rows, so a slight in-plane shear does
    # not read as a change of length.
    g = p.reshape(NX + 1, NY + 1, 3)
    return float(np.linalg.norm(g[-1] - g[0], axis=1).mean())


def radii(p):
    c = p.mean(axis=0)
    return np.linalg.norm(p - c, axis=1)


def key_co(obj, name):
    kb = obj.data.shape_keys.key_blocks[name]
    co = np.empty(len(kb.data) * 3)
    kb.data.foreach_get("co", co)
    return co.reshape(-1, 3)


def find_entry(decoded, uuid):
    for grp in decoded:
        for o in grp.get("object", []):
            if o.get("uuid") == uuid:
                return o
    return None


def raw_group(dh, name):
    for g in dh.groups.iterate_active_object_groups(bpy.context.scene):
        if g.name == name:
            return g
    return None


def refusal(encoder_pkg):
    try:
        encoder_pkg.prepare_upload(bpy.context)
    except ValueError as exc:
        return str(exc)
    return ""


try:
    dh = DriverHelpers(pkg, result)
    uuidreg = __import__(pkg + ".core.uuid_registry",
                         fromlist=["get_or_create_object_uuid"])
    utils_any = __import__(pkg + ".core.utils", fromlist=["get_id_fcurves"])
    encoder_pkg = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = FRAME_COUNT
    scene.frame_set(1)

    strip_a = make_strip("ShortenAnimated", -0.5, True)
    strip_b = make_strip("ShortenStatic", 0.0, False)
    strip_c = make_strip("ShortenStartingPose", 0.5, True)
    # Linear, so the Value is exactly 0.5 at frame 11 (offset 10).
    for obj in (strip_a, strip_c):
        for fc in utils_any.get_id_fcurves(obj.data.shape_keys):
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    scene.frame_set(1)

    a_uuid = uuidreg.get_or_create_object_uuid(strip_a)
    b_uuid = uuidreg.get_or_create_object_uuid(strip_b)
    c_uuid = uuidreg.get_or_create_object_uuid(strip_c)
    dh.save_blend(PROBE_DIR, "rest_shape_shape_key_anim.blend")
    root = dh.configure_state(
        project_name="rest_shape_shape_key_anim",
        frame_count=FRAME_COUNT,
    )
    cloth = dh.api.solver.create_group("Strips", "SHELL")
    cloth.add(strip_a.name)
    cloth.add(strip_b.name)
    cloth.add(strip_c.name)
    grp = raw_group(dh, "Strips")
    for a in grp.assigned_objects:
        if a.uuid in (a_uuid, b_uuid):
            a.rest_shape_source = "SHAPE_KEY_MIX"

    data_bytes, _p, _d, _h = encoder_pkg.prepare_upload(bpy.context)
    decoded = DriverHelpers.decode_addon_blob(data_bytes)
    ea = find_entry(decoded, a_uuid)
    eb = find_entry(decoded, b_uuid)
    ec = find_entry(decoded, c_uuid)
    basis = key_co(strip_a, "Basis")
    short = key_co(strip_a, "Shorten")

    # --- A: an animated mix ships a schedule ---
    anim = ea.get("rest_vert_anim")
    ok_a = anim is not None
    detail = {}
    if ok_a:
        offs = [float(o) for o in anim["frame_offset"]]
        verts = [np.asarray(v, dtype=np.float64) for v in anim["vert"]]
        detail = {"n": len(offs), "first": offs[0], "last": offs[-1]}
        mid = verts[offs.index(10.0)] if 10.0 in offs else None
        ok_a = (
            offs[0] == 0.0 and offs[-1] == float(FRAME_COUNT - 1)
            and 20.0 in offs and 30.0 not in offs
            and np.allclose(verts[0], basis, atol=1e-5)
            and np.allclose(verts[-1], short, atol=1e-5)
            and mid is not None
            and np.allclose(mid, basis + 0.5 * (short - basis), atol=1e-4)
        )
    dh.record("A_animated_mix_ships_schedule", ok_a, detail)

    # --- B: an unanimated mix ships one keyframe, the mix itself ---
    anim_b = eb.get("rest_vert_anim")
    ok_b = (
        anim_b is not None
        and [float(o) for o in anim_b["frame_offset"]] == [0.0]
        and np.allclose(np.asarray(anim_b["vert"][0]), basis, atol=1e-5)
    )
    dh.record("B_static_mix_ships_one_frame", ok_b,
              {"has_anim": anim_b is not None})

    # --- C: a Starting Pose rest shape ships nothing ---
    dh.record("C_starting_pose_ships_nothing",
              ec.get("rest_vert_anim") is None, {})

    # --- D/E: a strain limit or plasticity in the group is refused ---
    grp.enable_strain_limit = True
    msg_d = refusal(encoder_pkg)
    grp.enable_strain_limit = False
    dh.record("D_refuses_strain_limit",
              "Strain Limit" in msg_d and strip_a.name in msg_d,
              {"msg": msg_d[:300]})
    grp.enable_plasticity = True
    msg_e = refusal(encoder_pkg)
    grp.enable_plasticity = False
    dh.record("E_refuses_plasticity",
              "Plasticity" in msg_e and strip_a.name in msg_e,
              {"msg": msg_e[:300]})

    # --- F: a Solid group ships its mix over its Blender vertices ---
    bpy.ops.mesh.primitive_ico_sphere_add(
        subdivisions=3, radius=RADIUS, location=(0.0, 1.5, 0.0)
    )
    ball = bpy.context.active_object
    ball.name = "GrowBall"
    ball.shape_key_add(name="Basis", from_mix=False)
    grow = ball.shape_key_add(name="Grow", from_mix=False)
    for p in grow.data:
        p.co = p.co * GROW
    grow.value = 0.0
    grow.keyframe_insert("value", frame=1)
    grow.value = 1.0
    grow.keyframe_insert("value", frame=21)
    grow.value = 0.0
    for fc in utils_any.get_id_fcurves(ball.data.shape_keys):
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    scene.frame_set(1)
    ball_uuid = uuidreg.get_or_create_object_uuid(ball)
    solids = dh.api.solver.create_group("Balls", "SOLID")
    solids.add(ball.name)
    sgrp = raw_group(dh, "Balls")
    for a in sgrp.assigned_objects:
        a.rest_shape_source = "SHAPE_KEY_MIX"
    sgrp.enable_skin = True
    sgrp.skin_young_modulus = 1e4
    data_bytes, _p, _d, _h = encoder_pkg.prepare_upload(bpy.context)
    ef = find_entry(DriverHelpers.decode_addon_blob(data_bytes), ball_uuid)
    anim_f = (ef or {}).get("rest_vert_anim")
    ok_f = anim_f is not None
    detail_f = {"has_anim": ok_f}
    if ok_f:
        offs_f = [float(o) for o in anim_f["frame_offset"]]
        detail_f["offsets"] = offs_f[:4] + ["..."] + offs_f[-2:]
        ok_f = (
            offs_f[0] == 0.0 and 20.0 in offs_f
            and np.allclose(np.asarray(anim_f["vert"][-1]),
                            key_co(ball, "Grow"), atol=1e-5)
        )
    dh.record("F_solid_ships_schedule", ok_f, detail_f)

    # A cube whose "Round" key puts every vertex on a sphere.
    bpy.ops.mesh.primitive_cube_add(size=2.0 * RADIUS, location=(0.0, 2.5, 0.0))
    box = bpy.context.active_object
    box.name = "RoundBox"
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.subdivide(number_cuts=5)
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.object.mode_set(mode="OBJECT")
    box.shape_key_add(name="Basis", from_mix=False)
    rounded = box.shape_key_add(name="Round", from_mix=False)
    for p in rounded.data:
        p.co = p.co.normalized() * (1.2 * RADIUS)
    rounded.value = 0.0
    rounded.keyframe_insert("value", frame=1)
    rounded.value = 1.0
    rounded.keyframe_insert("value", frame=21)
    rounded.value = 0.0
    scene.frame_set(1)
    solids.add(box.name)
    for a in sgrp.assigned_objects:
        a.rest_shape_source = "SHAPE_KEY_MIX"

    # --- G/H: run it, and read what the solver did ---
    data_bytes, param_bytes, _d2, _h2 = encoder_pkg.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "rest-anim:build", timeout=180.0)
    saw_running = dh.run_and_wait(timeout=300.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT, timeout=60.0)
    frame = dh.facade.engine.state.frame
    dh.record("G_build_and_run",
              bool(saw_running) and frame >= FRAME_COUNT - 1,
              {"frame": int(frame), "solver": dh.facade.engine.state.solver.name})

    applied, total = dh.fetch_and_drain()
    pa = dh.read_pc2(dh.find_pc2_for(strip_a))
    pb = dh.read_pc2(dh.find_pc2_for(strip_b))
    pc = dh.read_pc2(dh.find_pc2_for(strip_c))
    early = strip_length(pa[5])
    final_a = strip_length(pa[-1])
    final_b = strip_length(pb[-1])
    final_c = strip_length(pc[-1])
    dh.record(
        "H_rest_shape_follows_the_mix",
        abs(final_a - SHORT * LENGTH) < 0.05 * LENGTH
        and final_a < early - 0.1 * LENGTH
        and abs(final_b - LENGTH) < 0.02 * LENGTH
        and abs(final_c - LENGTH) < 0.02 * LENGTH,
        {"early_a": early, "final_a": final_a, "final_b": final_b,
         "final_c": final_c, "frames": int(pa.shape[0]),
         "applied": applied, "total": total},
    )

    pf = dh.read_pc2(dh.find_pc2_for(ball))
    r_early = float(radii(pf[5]).mean())
    r_final = radii(pf[-1])
    mean_final = float(r_final.mean())
    spread = float((r_final.max() - r_final.min()) / mean_final)
    dh.record(
        "I_solid_follows_the_mix",
        abs(mean_final - GROW * RADIUS) < 0.05 * GROW * RADIUS
        and spread < 0.05
        and mean_final > r_early + 0.1 * RADIUS,
        {"early": r_early, "final": mean_final, "spread": spread,
         "target": GROW * RADIUS},
    )

    pj = dh.read_pc2(dh.find_pc2_for(box))
    start_r = radii(pj[0])
    end_r = radii(pj[-1])
    start_spread = float((start_r.max() - start_r.min()) / start_r.mean())
    end_spread = float((end_r.max() - end_r.min()) / end_r.mean())
    dh.record(
        "J_cube_rounds_into_a_sphere",
        start_spread > 0.4 and end_spread < 0.1
        and abs(float(end_r.mean()) - 1.2 * RADIUS) < 0.05 * 1.2 * RADIUS,
        {"start_spread": start_spread, "end_spread": end_spread,
         "mean": float(end_r.mean()), "target": 1.2 * RADIUS},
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
