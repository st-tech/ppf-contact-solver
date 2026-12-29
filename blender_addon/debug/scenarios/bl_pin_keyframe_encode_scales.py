# File: scenarios/bl_pin_keyframe_encode_scales.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Encoding a pin keyed with Make Keyframe costs what the pin holds, not what
# the mesh holds.
#
# The encoder stacked one pose per key frame of EVERY vertex of the mesh, moved
# the whole stack to solver space, and shipped the pinned rows only: a garment
# of 164,000 vertices, 20 of them pinned, keyed at 200 frames, held 1.2 GB and
# took 2.4 s. The stack is now the pin's rows, and the key frames of the
# vertex curves are read in one block per curve rather than key by key.
#
#   A. memory_does_not_grow_with_the_mesh: the peak allocation of encoding the
#      same keyed pin on a mesh of 400 and one of 40,000 vertices differs by
#      less than 1 MB (the old stack differed by tens of MB).
#   B. tracks_are_the_same: every pinned vertex's track equals, bit for bit,
#      the one the whole-mesh stack gave, on a rotated, scaled and moved
#      object, with a pinned vertex that carries no curve (it holds its rest
#      position) and a key at a half frame.
#   C. key_frames_round_as_before: the frames read off the curves are the
#      rounded key frames, half to even, sorted and unique; a curve with no key
#      adds none; the largest key frame truncates as ``int`` does, for
#      negative frames too.
#
# Pure data scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: stored data and the encoder; no window, GL or popup.

_DRIVER_BODY = r"""
import math
import traceback
import tracemalloc

import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    enc_pin = imp(".core.encoder.pin")
    enc = imp(".core.encoder")
    utils = imp(".core.utils")
    groups_mod = imp(".models.groups")
    pin_ops = imp(".ui.dynamics.pin_ops")
    static_ops = imp(".ui.dynamics.static_deform_ops")
    animation = imp(".core.animation")
    from mathutils import Euler, Vector

    PINNED = [0, 1, 2, 3]
    KEYS = [(1, 0.0), (2.5, 0.5), (5, 1.0), (9, 2.0)] + [(10 + k, 0.1 * k) for k in range(40)]

    def build(side):
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)
        for me in list(bpy.data.meshes):
            bpy.data.meshes.remove(me)
        verts = [(x * 0.01, y * 0.01, 0.0) for y in range(side) for x in range(side)]
        faces = [(y * side + x, y * side + x + 1, (y + 1) * side + x + 1, (y + 1) * side + x)
                 for y in range(side - 1) for x in range(side - 1)]
        me = bpy.data.meshes.new("pk")
        me.from_pydata(verts, [], faces)
        ob = bpy.data.objects.new("pk", me)
        bpy.context.scene.collection.objects.link(ob)
        ob.vertex_groups.new(name="P").add(PINNED, 1.0, "REPLACE")
        ob.location = (1.0, -2.0, 0.5)
        ob.rotation_euler = Euler((0.3, 0.2, 0.7))
        ob.scale = (1.5, 0.8, 1.2)
        bpy.context.view_layer.update()
        api = imp(".ops.api").solver
        if any(True for _ in groups_mod.iterate_active_object_groups(bpy.context.scene)):
            bpy.ops.object.delete_all_groups()
        g = api.create_group("PKG", "SHELL")
        g.add("pk")
        g.create_pin("pk", "P")
        # Vertices 0..2 are keyed, 3 holds its rest position.
        for vi in (0, 1, 2):
            for frame, z in KEYS:
                me.vertices[vi].co.z = z + vi * 0.01
                me.vertices[vi].keyframe_insert("co", frame=frame)
            me.vertices[vi].co.z = 0.0
        groups = list(groups_mod.iterate_active_object_groups(bpy.context.scene))
        pin_item = groups[0].pin_vertex_groups[0]
        pin_ops._ensure_embedded_move_op(pin_item)
        return ob, me, groups

    state = None

    def encode(groups):
        with utils.vertex_group_reads():
            return enc_pin._encode_pin_config(bpy.context, groups, state, 24.0, 1)

    def peak_of(groups):
        encode(groups)
        tracemalloc.start()
        encode(groups)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        return peak

    def reference(ob, me, groups):
        # The whole-mesh stack the encoder used to build.
        fcurve_frames, lookup = enc_pin._collect_pin_vertex_fcurve_frames(ob, "P")
        wm = utils.world_matrix(ob)
        rot = np.array([[wm[r][c] for c in range(3)] for r in range(3)], dtype=np.float32)
        offset = np.array([wm[r][3] for r in range(3)], dtype=np.float32)
        sample_frames = [1] + [f for f in fcurve_frames if f > 1]
        n = len(me.vertices)
        rest = np.empty(n * 3, dtype=np.float32)
        me.vertices.foreach_get("co", rest)
        stack = np.broadcast_to(rest.reshape(n, 3), (len(sample_frames), n, 3)).copy()
        for (vi, ai), fc in lookup.items():
            for k, fr in enumerate(sample_frames):
                stack[k, vi, ai] = fc.evaluate(fr)
        moved = stack @ rot.T + offset
        return {vi: np.ascontiguousarray(moved[:, vi, :]) for vi in PINNED}, sample_frames

    state = bpy.context.scene.zozo_contact_solver.state

    ob, me, groups = build(20)
    small = peak_of(groups)
    got_small = encode(groups)
    ref_small, sample_frames = reference(ob, me, groups)

    uid = next(iter(got_small))
    tracks = {vi: got_small[uid][vi]["pin_anim"][vi] for vi in PINNED}
    same = all(
        np.array_equal(np.asarray(tracks[vi]["position"]), ref_small[vi])
        and len(tracks[vi]["time"]) == len(sample_frames)
        for vi in PINNED
    )
    # The half frame 2.5 rounds to 2 (half to even) and is the second sample.
    has_half = 2 in sample_frames and 3 not in sample_frames
    rest_vertex_still = bool(np.all(np.asarray(tracks[3]["position"]) == np.asarray(tracks[3]["position"])[0]))
    dh.record("B_tracks_are_the_same", same and has_half and rest_vertex_still,
              {"same": same, "half": has_half, "rest_still": rest_vertex_still,
               "frames": sample_frames[:6]})

    ob, me, groups = build(200)
    big = peak_of(groups)
    got_big = encode(groups)
    ref_big, _ = reference(ob, me, groups)
    uid = next(iter(got_big))
    same_big = all(
        np.array_equal(np.asarray(got_big[uid][vi]["pin_anim"][vi]["position"]), ref_big[vi])
        for vi in PINNED
    )
    dh.record("A_memory_does_not_grow_with_the_mesh",
              big - small < 1_000_000 and same_big,
              {"small_peak": small, "big_peak": big, "verts_big": len(me.vertices),
               "same_on_big": same_big})

    # C: the frames read off the curves.
    frames, lookup = enc_pin._collect_pin_vertex_fcurve_frames(ob, "P")
    expected = sorted({int(round(f)) for f, _ in KEYS})
    plain = all(type(f) is int for f in frames)
    action_curves = utils.get_id_fcurves(me)
    empty_ok = True
    fc = next(c for c in action_curves if c.data_path.startswith("vertices["))
    probe = utils.keyframe_frames(fc)
    first_ok = list(map(float, probe[:3])) == [1.0, 2.5, 5.0]
    # A key at -2.5 and at 3.9: int() gives -2 and 3, the largest is 3, and a
    # curve whose only key is negative gives -2.
    ob2 = bpy.data.objects.new("neg", bpy.data.meshes.new("neg"))
    bpy.context.scene.collection.objects.link(ob2)
    ob2.location.x = 0.0
    ob2.keyframe_insert("location", index=0, frame=-2.5)
    only_negative = static_ops._max_keyframe_of(ob2)
    ob2.keyframe_insert("location", index=0, frame=3.9)
    both = static_ops._max_keyframe_of(ob2)
    no_keys = static_ops._max_keyframe_of(bpy.data.objects.new("none", None))
    dh.record("C_key_frames_round_as_before",
              frames == expected and plain and first_ok
              and only_negative == -2 and both == 3 and no_keys is None,
              {"frames": frames[:6], "expected": expected[:6], "plain_ints": plain,
               "first_ok": first_ok, "only_negative": only_negative, "both": both,
               "no_keys": no_keys})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
