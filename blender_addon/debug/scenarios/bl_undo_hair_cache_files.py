# File: scenarios/bl_undo_hair_cache_files.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The step handler that makes a record say what is on disk after an undo or a
# redo copes with a Hair Curves object.
#
# Background: the handler read ``filepath`` from every ContactSolverCache
# modifier. A Hair Curves object's is a Geometry Nodes modifier, which has no
# file path, so the handler raised on the first such object and the objects
# and pins behind it were never reconciled.
#
#   A. handler_runs_with_a_hair_object: with a hair object holding a solve
#      cache in the file, the handler does not raise and a mesh whose cache
#      file the add-on deleted loses its dangling modifier.
#   B. undone_removal_of_hair_cache: the undo of a removal of the hair cache
#      does not bring back a playback of a file that is gone.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    import os
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    hair_mod = __import__(pkg + ".core.hair_curves", fromlist=["x"])
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    window = bpy.context.window_manager.windows[0]

    def undo():
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo()

    def push(message):
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo_push(message=message)

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()

    curves = bpy.data.hair_curves.new("Hair")
    curves.add_curves([3])
    curves.attributes["position"].data.foreach_set(
        "vector", np.array([(0, 0, 0), (0, 0, 0.1), (0, 0, 0.2)], dtype=np.float32).ravel())
    hair = bpy.data.objects.new("Hair", curves)
    bpy.context.scene.collection.objects.link(hair)
    mesh = bpy.data.meshes.new("Sheet")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    sheet = bpy.data.objects.new("Sheet", mesh)
    bpy.context.scene.collection.objects.link(sheet)

    def make_caches():
        hair = bpy.data.objects["Hair"]
        sheet = bpy.data.objects["Sheet"]
        key = pc2.object_pc2_key(hair)
        path = pc2.get_pc2_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [np.zeros((3, 3), dtype=np.float32)] * 2)
        hair_mod.setup_cache_modifier(hair)
        hair_mod.apply_frame(hair, np.zeros((3, 3), dtype=np.float32))
        spath = pc2.get_pc2_path(pc2.object_pc2_key(sheet))
        pc2.write_pc2(spath, [np.zeros((4, 3), dtype=np.float32)] * 2)
        pc2.setup_mesh_cache_modifier(sheet, spath, frame_start=1.0)
        return path, spath

    hair_path, sheet_path = make_caches()
    push("caches")
    # The add-on takes the sheet's cache away (a removal from its group).
    pc2.cleanup_mesh_cache(bpy.data.objects["Sheet"])
    push("sheet removed")
    undo()
    # The undo brought the sheet's modifier back with its file gone.
    raised = None
    try:
        pc2.reconcile_caches_after_step()
    except Exception as exc:
        raised = repr(exc)
    sheet_now = bpy.data.objects["Sheet"]
    hair_now = bpy.data.objects["Hair"]
    mcp_check(result, "A_handler_runs_with_a_hair_object",
              raised is None
              and sheet_now.modifiers.get(pc2.MODIFIER_NAME) is None
              and hair_now.modifiers.get(pc2.MODIFIER_NAME) is not None,
              {"raised": raised,
               "sheet": [m.name for m in sheet_now.modifiers],
               "hair": [m.name for m in hair_now.modifiers]})

    # B: the hair cache's own removal, then its undo.
    hair_path, sheet_path = make_caches()
    push("caches again")
    pc2.cleanup_mesh_cache(bpy.data.objects["Hair"])
    push("hair removed")
    undo()
    pc2.reconcile_caches_after_step()
    hair_now = bpy.data.objects["Hair"]
    playback = hair_mod.SIM_POSITION_ATTRIBUTE in hair_now.data.attributes
    mcp_check(result, "B_undone_removal_of_hair_cache",
              not os.path.exists(hair_path)
              and hair_now.modifiers.get(pc2.MODIFIER_NAME) is None
              and not playback,
              {"file": os.path.exists(hair_path), "playback": playback,
               "mods": [m.name for m in hair_now.modifiers]})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
