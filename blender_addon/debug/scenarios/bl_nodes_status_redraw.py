# File: scenarios/bl_nodes_status_redraw.py
# Code: Claude Code
# License: GPL-3.0-or-later
#
# The node editor's header draws what a Check found. A Check that ends at once
# tags no region for it, so the header went on saying "Edited since Apply" for
# a graph the sidebar said was applied.
#
# A second Blender with a window, since a headless run draws nothing.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
NEEDS_EVENT_LOOP = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import json
import os
import subprocess
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

CHILD = r'''
import importlib, json, sys, traceback
import addon_utils, bpy

OUT, PKG = sys.argv[-2:]
seen = {}


def module(name):
    return importlib.import_module(PKG + "." + name)


def steps():
    addon_utils.enable(PKG)
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    area.type = "NODE_EDITOR"
    area.ui_type = module("nodes.tree").TREE_ID
    yield
    region = next(r for r in area.regions if r.type == "WINDOW")

    def press(name):
        with bpy.context.temp_override(window=window, area=area, region=region):
            return getattr(bpy.ops.ppf_nodes, name)("EXEC_DEFAULT")

    press("graph_from_scene")
    for _ in range(10):
        yield
    tree = area.spaces.active.node_tree
    drawn = []

    def record(self, context):
        if context.area == area:
            drawn.append(module("nodes.editor").status(context.scene, tree)[0][1])

    bpy.types.NODE_HT_header.append(record)
    # An edit and its undoing by hand: edited, with nothing for Apply to change.
    tree.nodes.remove(tree.nodes.new(tree.nodes[0].bl_idname))
    area.tag_redraw()
    for _ in range(10):
        yield
    seen["edited"] = drawn[-1:]
    press("check")
    for _ in range(30):
        yield
    seen["checked"] = drawn[-1:]


run = steps()


def tick():
    try:
        next(run)
        return 0.15
    except StopIteration:
        pass
    except Exception:
        seen["error"] = traceback.format_exc()
    with open(OUT, "w") as f:
        json.dump(seen, f)
    bpy.ops.wm.quit_blender()


bpy.context.preferences.view.show_splash = False
bpy.app.timers.register(tick, first_interval=1.0)
'''

try:
    dh = DriverHelpers(pkg, result)
    with tempfile.TemporaryDirectory() as folder:
        script, out = os.path.join(folder, "child.py"), os.path.join(folder, "seen.json")
        with open(script, "w") as f:
            f.write(CHILD)
        done = subprocess.run(
            [bpy.app.binary_path, "--factory-startup", *EVENT_WINDOW, "--window-geometry", "0", "0", "900", "700",
             "--python", script, "--", out, pkg], capture_output=True, text=True, timeout=120)
        seen = json.load(open(out)) if os.path.exists(out) else {"error": (done.stdout + done.stderr)[-1500:]}
    dh.record("A_the_edit_shows", seen.get("edited") == ["Edited since Apply"], seen)
    dh.record("B_the_check_shows", seen.get("checked") == ["Applied"], seen)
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
