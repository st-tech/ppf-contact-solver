# File: scenarios/bl_pc2_append_truncates.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A frame appended to a solver cache truncates the file only when something
# is left past it.
#
# A fetch appends one frame per object per frame. Truncating a file to the
# length it already has is not free: about a millisecond on ext4 and XFS, many
# times the write itself, so a few hundred objects spent most of each fetched
# frame there. The truncation that matters is the one after a write that was
# cut short, which left bytes past the last counted frame.
#
# Subtests:
#   A. clean_appends_truncate_nothing: appending frames to a clean cache makes
#      no truncate call.
#   B. leftover_bytes_are_cut_once: with bytes left past the last counted
#      frame, longer and shorter than a frame, the next append cuts the file
#      to exactly its frames, which read back as written.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Writes cache files only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


class Counting:
    def __init__(self, real, calls):
        self.real, self.calls = real, calls

    def truncate(self, *args):
        self.calls.append(args)
        return self.real.truncate(*args)

    def __getattr__(self, name):
        return getattr(self.real, name)


try:
    dh = DriverHelpers(pkg, result)
    pc2 = __import__(pkg + ".core.pc2", fromlist=["append_pc2_frame"])
    cache_files = pc2.cache_files

    folder = tempfile.mkdtemp(prefix="pc2_append_", dir=PROBE_DIR)
    path = os.path.join(folder, "a.pc2")
    n = 17
    frames = [np.full((n, 3), k, dtype=np.float32) + np.arange(n)[:, None]
              for k in range(8)]
    calls = []
    real_writer = cache_files.writer
    cache_files.writer = lambda p: Counting(real_writer(p), calls)

    def size_of(count):
        return pc2.PC2_HEADER_SIZE + count * n * pc2.FRAME_VERTEX_SIZE

    pc2.create_pc2_file(path, n)
    for k in range(4):
        pc2.append_pc2_frame(path, frames[k], n)
    dh.record("A_clean_appends_truncate_nothing",
              not calls and os.path.getsize(path) == size_of(4),
              {"truncates": len(calls), "size": os.path.getsize(path)})

    outcomes = []
    count = 4
    for extra in (5, n * pc2.FRAME_VERTEX_SIZE * 3 + 7):
        cache_files.release(path)
        with open(path, "ab") as f:
            f.write(b"\xab" * extra)
        calls.clear()
        pc2.append_pc2_frame(path, frames[count], n)
        count += 1
        read_back = all(
            np.array_equal(pc2.read_pc2_frame(path, i, n), frames[i])
            for i in range(count))
        cache_files.release(path)
        outcomes.append((len(calls), os.path.getsize(path) == size_of(count),
                         read_back))
    cache_files.writer = real_writer
    # The shorter leftover lies inside the frame written over it, so only the
    # longer one needs a truncate.
    dh.record("B_leftover_bytes_are_cut_once",
              outcomes == [(0, True, True), (1, True, True)],
              {"outcomes": outcomes})
    cache_files.release_all()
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
