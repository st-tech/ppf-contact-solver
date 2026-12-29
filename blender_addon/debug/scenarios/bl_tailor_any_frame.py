# File: scenarios/bl_tailor_any_frame.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A tailor example builds the same scene wherever the timeline stands.
#
# A user presses Populate again after playback, with the timeline on a late
# frame and the figure in its last pose. Whatever a script cuts from the
# figure must come from the figure as built, not as posed on that frame.
#
# Assertion-only: no server, no solve.
#
# The two builds run at the same time: a second Blender builds on frame 1 while
# this one builds on frame 100. The dearest example takes over half a minute to
# build once, so one after the other does not fit in a scenario.
#
#   `<key>`: every `examples/blender/tailor-*.py` with a figure, or whose pieces
#      are arranged round something, is built with
#      the timeline on frame 1, then again on frame 100. Both scenes hold the
#      same objects, and every mesh has the same vertices, faces, UV maps and
#      shape keys, bit for bit.
#   `in_no_part`: every such example is built by one of the
#      registered parts, so a new one cannot be left out.
#
# Registered as 8 scenarios (this one and ``bl_tailor_any_frame_part2`` to
# ``_part8``) of under a minute each: ``_tailor_build_lib.share`` reads the folder
# and deals the scripts among them.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r
from . import _tailor_build_lib as tb

NEEDS_BLENDER = True
BACKENDS = ("real",)
ON_DEMAND = True

SHARD = (0, 8)

# The second Blender: what each example is made of when built on frame 1.
_CHILD_BODY = r"""
import json
import sys
import traceback

import addon_utils

addon_utils.enable("@PKG@", default_set=True)
<<BUILDING>>

out = {}
for path in scripts("<<LOCAL_PATH>>"):
    key = os.path.splitext(os.path.basename(path))[0]
    if key in <<STEMS>>:
        try:
            empty()
            build(path, 1)
            out[key] = {"scene": scene()}
        except Exception as exc:
            out[key] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-900:]}
with open(sys.argv[sys.argv.index("--") + 1], "w", encoding="utf-8") as f:
    json.dump(out, f)
"""

_DRIVER_BODY = r"""
import json
import os
import shutil
import subprocess
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LATE = 100
CHILD = <<CHILD>>
<<BUILDING>>

child = work = None
try:
    dh = DriverHelpers(pkg, result)
    paths = [p for p in scripts("<<LOCAL_PATH>>") if os.path.splitext(os.path.basename(p))[0] in <<STEMS>>]
    dh.record("in_no_part", not <<IN_NO_PART>>, {"examples": <<IN_NO_PART>>})
    work = tempfile.mkdtemp(prefix="any_frame_")
    script, found, log = (os.path.join(work, n) for n in ("child.py", "frame1.json", "child.log"))
    with open(script, "w", encoding="utf-8") as f:
        f.write(CHILD.replace("@PKG@", pkg))
    with open(log, "w", encoding="utf-8") as f:
        child = subprocess.Popen([bpy.app.binary_path, "--background", "--factory-startup", "--python", script,
                                  "--", found], stdout=f, stderr=subprocess.STDOUT)
    late = {}
    for path in paths:
        key = os.path.splitext(os.path.basename(path))[0]
        try:
            empty()
            build(path, LATE)
            # through JSON, as the other Blender's scene comes
            late[key] = json.loads(json.dumps(scene()))
        except Exception as exc:
            dh.record(key, False, {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-900:]})
    child.wait(timeout=500)
    if not os.path.isfile(found):
        raise RuntimeError("the second Blender wrote nothing: " + open(log, encoding="utf-8", errors="replace").read()[-900:])
    with open(found, encoding="utf-8") as f:
        early = json.load(f)
    for key, two in late.items():
        one = early.get(key, {"error": "not built on frame 1"})
        if "scene" not in one:
            dh.record(key, False, one)
            continue
        bad = compare(one["scene"], two)
        dh.record(key, not bad, {"objects": len(one["scene"]), "differ": dict(list(bad.items())[:4])})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
finally:
    if child is not None and child.poll() is None:
        child.kill()
        child.wait()
    if work is not None:
        shutil.rmtree(work, ignore_errors=True)
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    names = tb.stems(posed_only=True)

    def fill(source: str) -> str:
        return (source.replace("<<BUILDING>>", tb.BUILDING).replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
                .replace("<<STEMS>>", repr(tb.share(names, shard))))

    return (fill(_DRIVER_TEMPLATE.replace("<<CHILD>>", repr(fill(_CHILD_BODY))))
            .replace("<<IN_NO_PART>>", repr(tb.in_no_part("bl_tailor_any_frame", names))))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 600.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
