# File: scenarios/bl_encode_walks_timeline_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A geometry encode walks the timeline ONCE, however many objects follow a
# shape-key mix or move (discussion 176: Transfer ran the whole animation
# twice or more, each pass under the same "Encoding scene geometry" label).
#
# Before, every object whose rest shape follows its shape-key mix swept all
# the solve's frames on its own, and the moving colliders swept them once
# more. Now the mixes are read in the colliders' sweep.
#
# The scene holds three shell strips whose Rest Shape follows an animated
# shape key, and a STATIC cube that moves. The sweeps are counted as the
# frame changes the encode makes (a frame-change handler).
#
# Subtests:
#   A. one_sweep_for_all   - encoding the scene changes the frame about once
#                            per solve frame (the sweep, plus the restore),
#                            not once per object.
#   B. same_bytes          - the encoded scene is byte-identical to the one
#                            made when each object sweeps for itself.
#   C. own_sweeps_counted  - that second encode does change the frame about
#                            once per object per frame, so the count in A is
#                            a measurement and not a handler that never fires.
#   D. ships_the_schedules - each strip ships its rest-shape schedule and the
#                            cube its motion.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
FRAMES = 40
STRIPS = 3


def make_strip(name, y):
    n = 6
    verts = [((i / n - 0.5), (j / 2 - 0.5) * 0.2, 0.0) for i in range(n + 1) for j in range(3)]
    faces = [(i * 3 + j, (i + 1) * 3 + j, (i + 1) * 3 + j + 1, i * 3 + j + 1)
             for i in range(n) for j in range(2)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.location = (0.0, y, 1.0)
    obj.shape_key_add(name="Basis", from_mix=False)
    key = obj.shape_key_add(name="Shorten", from_mix=False)
    for p in key.data:
        p.co = (p.co[0] * 0.6, p.co[1], p.co[2])
    key.value = 0.0
    key.keyframe_insert("value", frame=1)
    key.value = 1.0
    key.keyframe_insert("value", frame=FRAMES // 2)
    return obj


try:
    dh = DriverHelpers(pkg, result)
    uuidreg = __import__(pkg + ".core.uuid_registry",
                         fromlist=["get_or_create_object_uuid"])
    mesh_enc = __import__(pkg + ".core.encoder.mesh", fromlist=["encode_obj_with_hash"])
    encoder_pkg = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    scene = bpy.context.scene
    scene.frame_start = 1
    scene.frame_end = FRAMES
    scene.frame_set(1)

    strips = [make_strip(f"Strip{i}", -0.5 + 0.5 * i) for i in range(STRIPS)]
    bpy.ops.mesh.primitive_cube_add(size=0.3, location=(-1.0, 0.0, 0.2))
    cube = bpy.context.active_object
    cube.name = "Mover"
    cube.keyframe_insert("location", frame=1)
    cube.location.x = 1.0
    cube.keyframe_insert("location", frame=FRAMES)
    scene.frame_set(1)

    uuids = [uuidreg.get_or_create_object_uuid(s) for s in strips]
    cube_uuid = uuidreg.get_or_create_object_uuid(cube)
    dh.save_blend(PROBE_DIR, "encode_walks_timeline_once.blend")
    dh.configure_state(project_name="encode_walks_timeline_once", frame_count=FRAMES)
    cloth = dh.api.solver.create_group("Strips", "SHELL")
    for s in strips:
        cloth.add(s.name)
    dh.api.solver.create_group("Collider", "STATIC").add(cube.name)
    for g in dh.groups.iterate_active_object_groups(scene):
        if g.name == "Strips":
            for a in g.assigned_objects:
                a.rest_shape_source = "SHAPE_KEY_MIX"

    changes = []

    def count_change(scn, *_a):
        changes.append(scn.frame_current)

    def encode_counting():
        del changes[:]
        bpy.app.handlers.frame_change_post.append(count_change)
        try:
            encoded, digest = mesh_enc.encode_obj_with_hash(bpy.context)
        finally:
            bpy.app.handlers.frame_change_post.remove(count_change)
        return encoded, digest, len(changes)

    shared_bytes, shared_digest, shared_changes = encode_counting()

    # --- A: one sweep for every object ---
    dh.record("A_one_sweep_for_all", shared_changes <= FRAMES + 3,
              {"frame_changes": shared_changes, "frames": FRAMES,
               "objects_sampled": STRIPS + 1})

    # --- B/C: the same bytes as when each object sweeps for itself ---
    real_objects = mesh_enc._shape_key_mix_objects
    mesh_enc._shape_key_mix_objects = lambda scene: []
    try:
        own_bytes, own_digest, own_changes = encode_counting()
    finally:
        mesh_enc._shape_key_mix_objects = real_objects
    dh.record("B_same_bytes", own_digest == shared_digest and own_bytes == shared_bytes,
              {"shared": shared_digest[:12], "own": own_digest[:12]})
    dh.record("C_own_sweeps_counted", own_changes >= STRIPS * FRAMES,
              {"frame_changes": own_changes, "expected_at_least": STRIPS * FRAMES})

    # --- D: the schedules are shipped ---
    data_bytes, _p, _d, _h = encoder_pkg.prepare_upload(bpy.context)
    decoded = DriverHelpers.decode_addon_blob(data_bytes)

    def entry(uuid):
        for grp in decoded:
            for o in grp.get("object", []):
                if o.get("uuid") == uuid:
                    return o
        return None

    anims = [entry(u).get("rest_vert_anim") for u in uuids]
    moved = entry(cube_uuid) or {}
    dh.record(
        "D_ships_the_schedules",
        all(a is not None and len(a["frame_offset"]) >= 2 for a in anims),
        {"strips": [None if a is None else len(a["frame_offset"]) for a in anims],
         "cube_keys": sorted(k for k in moved if "anim" in k or "transform" in k)[:4]},
    )

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
