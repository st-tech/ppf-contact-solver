# File: scenarios/bl_tailor_fold_weld_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Tailor mode's Fold turns a pair's Bends as One on, and off again only if it
# was Fold that turned it on. That memory follows undo and redo and ends when
# the setting is turned off elsewhere, so a setting the user turned on is never
# turned off by laying a fold flat. Runs headless: an undo is what Blender
# does to the scene, restored by hand, followed by the mode's undo_post.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])

try:
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o)
    mod = lambda n: __import__(pkg + "." + n, fromlist=["x"])
    groups = mod("models.groups")
    registry = mod("core.uuid_registry")
    ops = mod("mesh_ops.seam_ops")
    tm = mod("ui.dynamics.tailor_mode")
    scene = bpy.context.scene

    bpy.ops.object.create_group()
    group = next(groups.iterate_active_object_groups(scene))
    group.object_type = "SHELL"

    def ribbon(name, x0):
        mesh = bpy.data.meshes.new(name)
        verts = [(x0 + x, y, 0.0) for x in (0.0, 0.2) for y in (0.0, 0.5, 1.0)]
        mesh.from_pydata(verts, [], [(i, 3 + i, 4 + i, i + 1) for i in range(2)])
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        item = group.assigned_objects.add()
        item.name, item.uuid = name, registry.get_or_create_object_uuid(obj)
        return obj

    a, b = ribbon("A", 0.0), ribbon("B", 0.3)
    bpy.context.view_layer.update()
    state = groups.get_addon_data(scene).state
    ops.add_seam(scene, a, [3, 4, 5], b, [0, 1, 2])
    session = tm.TailorSession(scene)
    session.select_seam(0)
    session.store_picks()

    def pair():
        return state.merge_pairs[0]

    def held():
        return pair().weld, pair().seams_json, pair().cross_stitch_json, state.tailor_picks

    def step_to(snapshot):
        p = pair()
        p.weld, p.seams_json, p.cross_stitch_json, state.tailor_picks = snapshot
        session.stale = True
        session.sync()

    def fold(angle):
        session.set_fold(0, angle)
        session.store_picks()

    flat = held()
    fold(90.0)
    folded = held()

    # Redo keeps the memory: the flat fold gives Weld back as it was.
    step_to(flat)
    step_to(folded)
    fold(0.0)
    redone = pair().weld

    # Undone, then turned on by hand: the user's setting stays.
    step_to(flat)
    fold(90.0)
    step_to(flat)
    pair().weld = True
    session.sync()
    fold(90.0)
    fold(0.0)
    after_undo = pair().weld

    # Turned off and on again elsewhere: the user's setting stays.
    pair().weld = False
    session.sync()
    fold(90.0)
    pair().weld = False
    session.sync()
    pair().weld = True
    session.sync()
    fold(0.0)
    after_panel = pair().weld

    mcp_check(result, "fold_gives_back_only_its_own_weld",
              (redone, after_undo, after_panel) == (False, True, True),
              {"redone": redone, "after_undo": after_undo, "after_panel": after_panel})

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 90.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
