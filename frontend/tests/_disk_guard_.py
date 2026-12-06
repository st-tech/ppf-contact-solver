# File: frontend/tests/_disk_guard_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# frontend/_disk_.py: in a packaged tree, nothing this interpreter does may
# write outside the tree, and every attempt is recorded even when the caller
# swallows the refusal; in a developer checkout nothing changes.
#
# An audit hook cannot be removed, so every case runs in a child interpreter
# that loads a copy of ``_disk_.py`` from a scratch tree, marked as packaged
# or not.

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

from pathlib import Path

import pytest

DISK = Path(__file__).resolve().parents[1] / "_disk_.py"

CHILD = r"""
import importlib.util, json, os, shutil, sys, tempfile
spec = importlib.util.spec_from_file_location("_disk_", sys.argv[1])
disk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(disk)
disk.install_guard()
inside, outside, readable = sys.argv[2], sys.argv[3], sys.argv[4]
out = {}

def attempt(name, fn):
    try:
        fn()
        out[name] = "ok"
    except PermissionError as e:
        out[name] = "refused: " + str(e)

attempt("open_inside", lambda: open(os.path.join(inside, "a.txt"), "w").close())
attempt("mkdir_inside", lambda: os.makedirs(os.path.join(inside, "d/e")))
attempt("tempfile_inside", lambda: tempfile.mkstemp(dir=inside))
attempt("open_outside", lambda: open(os.path.join(outside, "planted.txt"), "w").close())
attempt("os_open_outside", lambda: os.open(os.path.join(outside, "planted2"), os.O_WRONLY | os.O_CREAT))
attempt("makedirs_outside", lambda: os.makedirs(os.path.join(outside, "x/y")))
attempt("copy_outside", lambda: shutil.copyfile(readable, os.path.join(outside, "copy")))
attempt("tempfile_outside", lambda: tempfile.mkstemp(dir=outside))
attempt("rename_outside", lambda: os.rename(os.path.join(inside, "a.txt"), os.path.join(outside, "moved")))
attempt("dotdot_outside", lambda: open(os.path.join(inside, "..", "..", os.path.basename(outside), "dd"), "w").close())
attempt("disk_np_save_outside", lambda: disk.check_write(os.path.join(outside, "arr.npy")))
attempt("read_outside", lambda: open(readable).read())
attempt("devnull", lambda: open(os.devnull, "w").write("x"))
# The case an OS sandbox only sees as a denied call some code ignored.
try:
    open(os.path.join(outside, "swallowed.txt"), "w").close()
except OSError:
    pass
print(json.dumps(out))
"""


def _run(tmp_path: Path, packaged: bool):
    tree = tmp_path / "dist"
    (tree / "frontend").mkdir(parents=True)
    shutil.copy2(DISK, tree / "frontend" / "_disk_.py")
    if packaged:
        (tree / ".ppf-selfcontained").write_text("main")
    inside = tree / "local"
    inside.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    readable = tmp_path / "user-mesh.obj"
    readable.write_text("v 0 0 0\n")
    r = subprocess.run(
        [sys.executable, "-B", "-c", CHILD, str(tree / "frontend" / "_disk_.py"),
         str(inside), str(outside), str(readable)],
        capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout.strip().splitlines()[-1]), tree, outside


def test_a_packaged_tree_refuses_every_write_outside_and_records_it(tmp_path):
    got, tree, outside = _run(tmp_path, packaged=True)
    for ok in ("open_inside", "mkdir_inside", "tempfile_inside", "read_outside", "devnull"):
        assert got[ok] == "ok", (ok, got[ok])
    for refused in ("open_outside", "os_open_outside", "makedirs_outside", "copy_outside",
                    "tempfile_outside", "rename_outside", "dotdot_outside", "disk_np_save_outside"):
        assert got[refused].startswith("refused:"), (refused, got[refused])
        assert "outside the packaged folder" in got[refused]
    assert list(outside.iterdir()) == [], "a write outside the tree landed"
    log = (tree / "cache" / "ppf-cts" / "outside-access.log").read_text()
    # The swallowed write is on record even though its caller ignored it.
    assert "swallowed.txt" in log
    assert "planted.txt" in log


def test_a_checkout_is_unchanged(tmp_path):
    got, tree, outside = _run(tmp_path, packaged=False)
    assert all(v == "ok" for v in got.values()), got
    assert (outside / "swallowed.txt").exists()
    assert not (tree / "cache").exists()


@pytest.mark.skipif(sys.platform == "win32", reason="symlink creation needs a privilege on Windows")
def test_a_link_out_of_the_tree_is_the_documented_limit(tmp_path):
    tree = tmp_path / "dist"
    (tree / "frontend").mkdir(parents=True)
    shutil.copy2(DISK, tree / "frontend" / "_disk_.py")
    (tree / ".ppf-selfcontained").write_text("main")
    outside = tmp_path / "outside"
    outside.mkdir()
    os.symlink(outside, tree / "escape")
    code = (
        "import importlib.util, sys\n"
        "s = importlib.util.spec_from_file_location('_disk_', sys.argv[1])\n"
        "d = importlib.util.module_from_spec(s); s.loader.exec_module(d)\n"
        "print(d._policy.allowed(sys.argv[2]))\n"
    )
    r = subprocess.run([sys.executable, "-B", "-c", code, str(tree / "frontend" / "_disk_.py"),
                        str(tree / "escape" / "f")], capture_output=True, text=True, timeout=60)
    # Spelled under the tree, so accepted without touching the disk: the
    # documented limit, which the release workflow's sandboxed run covers.
    assert r.stdout.strip() == "True", r.stderr
