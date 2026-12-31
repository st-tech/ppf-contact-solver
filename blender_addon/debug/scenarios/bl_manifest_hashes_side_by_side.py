# File: scenarios/bl_manifest_hashes_side_by_side.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A save writes a manifest holding the sha256 of every solver cache file, and
# the save waits for it, so the files are hashed side by side.
#
# Subtests:
#   A. files_are_hashed_side_by_side: every file is read at every save, the
#      large ones more than one at a time.
#   B. manifest_is_the_serial_one: each entry holds what reading the files one
#      by one gives, also after a frame is overwritten in place.
#   C. first_failing_file_is_named: a file that cannot be hashed is reported
#      with the message it always had, also when a later file's header is bad,
#      and a bad header of an earlier file is reported over it.
#   D. small_files_stay_in_this_thread: handing a small file to another thread
#      costs more than reading it, so many small ones start no thread's work.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Writes cache files and saves a .blend only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import hashlib
import json
import os
import tempfile
import threading
import time
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    manifest = __import__(pkg + ".core.manifest", fromlist=["sha256_file"])

    read = []
    state = {"in_flight": 0, "peak": 0}
    threads = set()
    lock = threading.Lock()
    VERTS = 6000    # three frames are over the size read in place
    real_sha = manifest.sha256_file

    def counting(path, *args):
        with lock:
            read.append(os.path.basename(path))
            threads.add(threading.get_ident())
            state["in_flight"] += 1
            state["peak"] = max(state["peak"], state["in_flight"])
        try:
            time.sleep(0.05)
            return real_sha(path, *args)
        finally:
            with lock:
                state["in_flight"] -= 1

    manifest.sha256_file = counting

    folder = tempfile.mkdtemp(prefix="manifest_", dir=PROBE_DIR)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "a.blend"))
    cache_dir = pc2.get_pc2_dir()
    os.makedirs(cache_dir, exist_ok=True)
    names = ["a.pc2", "b.pc2", "c.pc2", "d.pc2"]
    frames = [np.full((VERTS, 3), k, dtype=np.float32) for k in range(3)]
    for name in names:
        pc2.write_pc2(os.path.join(cache_dir, name), frames)

    def save():
        read.clear()
        state["peak"] = 0
        bpy.ops.wm.save_mainfile()
        return sorted(read)

    def recorded():
        with open(os.path.join(folder, manifest.MANIFEST_FILENAME),
                  encoding="utf-8") as f:
            return [(e["filename"], e["sha256"], e["frame_count"],
                     e["size_bytes"]) for e in json.load(f)["pc2_entries"]]

    def serial():
        out = []
        for name in names:
            with open(os.path.join(cache_dir, name), "rb") as f:
                data = f.read()
            out.append((name, hashlib.sha256(data).hexdigest(), 3, len(data)))
        return out

    first = save()
    peak = state["peak"]
    dh.record("A_files_are_hashed_side_by_side",
              first == names and save() == names
              and (peak > 1 or os.cpu_count() == 1),
              {"read": first, "peak": peak})

    before = recorded()
    same = before == serial()
    pc2.overwrite_pc2_frame(os.path.join(cache_dir, "b.pc2"), 1,
                            frames[1] + 5.0, VERTS)
    pc2.cache_files.release_all()
    save()
    dh.record("B_manifest_is_the_serial_one",
              same and recorded() == serial() and recorded() != before,
              {"recorded": recorded()})

    def failing(path, *args):
        if os.path.basename(path) == "b.pc2":
            time.sleep(0.2)
            return real_sha(path + ".gone", *args)
        return real_sha(path, *args)

    def refusal():
        try:
            manifest.build_pc2_inventory(cache_dir, set())
        except manifest.ManifestError as exc:
            return str(exc)
        return ""

    manifest.sha256_file = failing
    gone = os.path.join(cache_dir, "b.pc2") + ".gone"
    hashed = f"cannot read {gone}: "
    alone = refusal()
    with open(os.path.join(cache_dir, "c.pc2"), "wb") as f:
        f.write(b"short")
    with_later = refusal()
    with open(os.path.join(cache_dir, "a.pc2"), "wb") as f:
        f.write(b"short")
    with_earlier = refusal()
    header = ("cannot read the PC2 header of "
              + os.path.join(cache_dir, "a.pc2") + ": ")
    dh.record("C_first_failing_file_is_named",
              alone.startswith(hashed) and with_later == alone
              and with_earlier.startswith(header),
              {"alone": alone, "with_later": with_later,
               "with_earlier": with_earlier})

    small = os.path.join(folder, "small")
    os.makedirs(small)
    for k in range(40):
        pc2.write_pc2(os.path.join(small, f"{k:02d}.pc2"),
                      [np.full((11, 3), k, dtype=np.float32)])
    manifest.sha256_file = counting
    read.clear()
    threads.clear()
    entries = manifest.build_pc2_inventory(small, set())
    dh.record("D_small_files_stay_in_this_thread",
              threads == {threading.get_ident()}
              and read == [e.filename for e in entries] and len(read) == 40,
              {"threads": len(threads), "read": len(read)})

    manifest.sha256_file = real_sha
    pc2.cache_files.release_all()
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
