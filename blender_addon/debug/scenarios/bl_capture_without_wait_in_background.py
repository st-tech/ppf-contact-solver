# File: scenarios/bl_capture_without_wait_in_background.py
# License: Apache v2.0
#
# In --background there is no event loop, so solver.recapture_all_deformations()
# captures before it returns and leaves no capture marked running. A child
# Blender runs it, since the rig's Linux leg has a window.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True


_DRIVER_BODY = r"""
import json
import os
import subprocess
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

CHILD = r'''
import json, sys, bpy, importlib
pkg = "@PKG@"
out = {}
try:
    api = importlib.import_module(pkg + ".ops.api")
    solver = api.solver
    obj = bpy.data.objects["Cube"]
    obj.shape_key_add(name="Basis")
    lift = obj.shape_key_add(name="Lift")
    for point in lift.data:
        point.co.z += 1.0
    lift.value = 0.0
    lift.keyframe_insert("value", frame=1)
    lift.value = 1.0
    lift.keyframe_insert("value", frame=4)
    bpy.context.scene.frame_end = 4
    solver.create_group("Held", "STATIC").add("Cube")
    solver.recapture_all_deformations()
    out["running"] = solver.is_capture_running()
    out["captured"] = importlib.import_module(pkg + ".core.pc2").has_static_deform_animation(obj)
except Exception as exc:
    out["error"] = repr(exc)
print("CHILD " + json.dumps(out))
'''

try:
    child = subprocess.run(
        [bpy.app.binary_path, "--background", "--factory-startup", "--addons", pkg,
         "--python-expr", CHILD.replace("@PKG@", pkg)],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180.0)
    lines = [line[6:] for line in child.stdout.splitlines() if line.startswith("CHILD ")]
    out = json.loads(lines[-1]) if lines else {"error": child.stdout[-600:] + child.stderr[-600:]}
    result["checks"]["A_captured_before_returning"] = {
        "ok": out.get("running") is False and out.get("captured") is True,
        "details": out}
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
