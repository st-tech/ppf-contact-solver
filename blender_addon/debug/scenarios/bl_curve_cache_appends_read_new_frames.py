# File: scenarios/bl_curve_cache_appends_read_new_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A rod's in-memory cache takes a frame appended to its PC2 file by reading
# that frame, not the whole file again.
#
# The cache of a Curve was loaded again from its whole file after every frame
# a run appended: 20,000 points over 400 frames read 96 MB and copied it for
# each new frame (37 ms), so a fetch grew with the square of its frames. The
# cache now reads the frames the file gained and the ones this add-on
# overwrote, as long as nothing else has written to the file since the cache
# last matched it.
#
# Subtests:
#   A. bytes_read_grow_linearly: appending twice the frames reads under 2.6
#      times the bytes (the whole-file read gave about 3.8 times).
#   B. cache_is_the_file: after every append, overwrite and gap-filled
#      append, the cache is exactly the file read whole.
#   C. outside_edit_is_read: a frame another program wrote into the file is
#      in the cache after the next append.
#   D. other_vertex_count_starts_over: a rod whose point count changed has a
#      cache of the new file only.
#   E. unloaded_cache_reads_whole: with the cache gone the next append loads
#      the whole file.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


class CountingFile:
    def __init__(self, real, counter):
        self.real, self.counter = real, counter

    def read(self, n=-1):
        data = self.real.read(n)
        self.counter.append(len(data))
        return data

    def readinto(self, buffer):
        count = self.real.readinto(buffer)
        self.counter.append(count)
        return count

    def __getattr__(self, name):
        return getattr(self.real, name)


try:
    import contextlib
    dh = DriverHelpers(pkg, result)
    pc2 = __import__(pkg + ".core.pc2", fromlist=["load_curve_cache"])
    client = __import__(pkg + ".core.client", fromlist=["_write_mesh_frame_to_pc2"])
    dh.reset_scene_to_pinned_plane(name="Sheet")
    dh.save_blend(PROBE_DIR, "curve_cache_appends.blend")

    def make_rod(name, n):
        rod_data = bpy.data.curves.new(name, "CURVE")
        rod_data.dimensions = "3D"
        spline = rod_data.splines.new("POLY")
        spline.points.add(n - 1)
        obj = bpy.data.objects.new(name, rod_data)
        bpy.context.collection.objects.link(obj)
        return obj

    reads = []
    real_reading = pc2._reading

    @contextlib.contextmanager
    def counting_reading(filepath):
        with real_reading(filepath) as f:
            yield CountingFile(f, reads)

    pc2._reading = counting_reading
    rng = np.random.default_rng(3)
    N_PTS = 40

    def append(obj, frame, n=N_PTS):
        pos = rng.normal(0.0, 1.0, (n, 3)).astype(np.float32)
        client._write_mesh_frame_to_pc2(obj, pos, frame, 1, n_verts_override=n)
        return pos

    def is_the_file(key):
        whole = pc2._load_pc2_array(pc2.get_pc2_path(key))
        got = pc2._curve_cache.get(key)
        return (whole is not None and got is not None
                and got.shape == whole.shape and np.array_equal(got, whole))

    def run_frames(name, total):
        obj = make_rod(name, N_PTS)
        key = pc2.object_pc2_key(obj)
        del reads[:]
        for frame in range(1, total + 1):
            append(obj, frame)
        return obj, key, sum(reads)

    try:
        obj8, key8, bytes8 = run_frames("RodA8", 8)
        obj16, key16, bytes16 = run_frames("RodA16", 16)
        dh.record("A_bytes_read_grow_linearly",
                  bytes16 < 2.6 * bytes8 and is_the_file(key16),
                  {"bytes8": bytes8, "bytes16": bytes16,
                   "ratio": bytes16 / max(bytes8, 1)})

        # B. Appends, an overwrite and a gap-filled append.
        obj, key, _ = run_frames("RodB", 5)
        ok = [is_the_file(key)]
        append(obj, 3)
        ok.append(is_the_file(key))
        append(obj, 9)
        ok.append(is_the_file(key) and pc2._curve_cache[key].shape[0] == 9)
        append(obj, 10)
        ok.append(is_the_file(key) and pc2._curve_cache[key].shape[0] == 10)
        dh.record("B_cache_is_the_file", all(ok), {"steps": ok})

        # C. Another program rewrites frame 1 of the file.
        path = pc2.get_pc2_path(key)
        before = os.stat(path)
        edited = rng.normal(5.0, 1.0, (N_PTS, 3)).astype("<f")
        with open(path, "r+b") as f:
            f.seek(pc2.PC2_HEADER_SIZE + 1 * N_PTS * 12)
            f.write(edited.tobytes())
        os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns + 2_000_000_000))
        append(obj, 11)
        c_cache = pc2._curve_cache[key]
        dh.record("C_outside_edit_is_read",
                  is_the_file(key) and np.array_equal(c_cache[1], edited),
                  {"frames": int(c_cache.shape[0])})

        # D. The rod now has a different number of points.
        obj_d = make_rod("RodD", N_PTS)
        key_d = pc2.object_pc2_key(obj_d)
        for frame in (1, 2, 3):
            append(obj_d, frame)
        append(obj_d, 1, n=N_PTS + 7)
        dh.record("D_other_vertex_count_starts_over",
                  is_the_file(key_d)
                  and pc2._curve_cache[key_d].shape == (1, N_PTS + 7, 3),
                  {"shape": list(pc2._curve_cache[key_d].shape)})

        # E. The cache was dropped.
        obj_e, key_e, _ = run_frames("RodE", 4)
        pc2.unload_curve_cache(key_e)
        del reads[:]
        append(obj_e, 5)
        whole = os.path.getsize(pc2.get_pc2_path(key_e)) - pc2.PC2_HEADER_SIZE
        dh.record("E_unloaded_cache_reads_whole",
                  is_the_file(key_e) and sum(reads) >= whole - N_PTS * 12,
                  {"read": sum(reads), "file": whole})
    finally:
        pc2._reading = real_reading
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
