# File: scenarios/bl_mcp_export_reports_hidden.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# export_usd and export_alembic say what they wrote, as the Export buttons'
# status-bar lines do.
#
# Background: the operator lifts an object's own hide flags for the export but
# cannot lift its collection's "Disable in Viewports", so an object in such a
# collection is dropped by the exporter. The button warns "N object(s) hidden
# in the viewport were not exported: names"; the tools replied only that the
# mesh sequence was exported, so a client believed the hidden object was in
# the file.
#
# No server, no solver: the caches are written to disk and attached as the
# fetch does.
#
#   A. hidden_object_is_reported -- with one of two simulated meshes in a
#      collection disabled in the viewport, the reply names it under
#      hidden_not_exported, lists only the other under exported, gives the
#      frame range written, and says so in its message.
#   B. nothing_hidden_reports_nothing -- with the collection enabled again,
#      both are exported and hidden_not_exported is empty.
#   C. selection_locked_object_is_written -- an object with "Disable
#      Selection" is in the written file, and the lock is back afterwards.
#   D. collection_selection_lock_is_refused -- a collection that forbids
#      selection fails the export by name and writes no file.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, shutil, tempfile
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_export_hidden_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "export.blend"))

    made = []
    for index in range(2):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
        obj = bpy.context.object
        obj.name = "Sheet%d" % index
        base = np.array([v.co[:] for v in obj.data.vertices], dtype=np.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [base, base + 1.0])
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
        made.append(obj)
    hidden = bpy.data.collections.new("HiddenSheets")
    bpy.context.scene.collection.children.link(hidden)
    for coll in made[1].users_collection:
        coll.objects.unlink(made[1])
    hidden.objects.link(made[1])

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(tool_name, **arguments):
        payload, raw = mcp_tool(pkg, url, tool_name, arguments, timeout=60.0)
        return payload, bool(raw.get("isError"))

    hidden.hide_viewport = True
    bpy.context.view_layer.update()
    seen = {"visible": [o.visible_get() for o in made]}
    first, failed = call("export_usd", filepath=os.path.join(folder, "a.usdc"))
    mcp_check(result, "A_hidden_object_is_reported",
              not failed and first.get("hidden_not_exported") == ["Sheet1"]
              and first.get("exported") == ["Sheet0"]
              and isinstance(first.get("frame_start"), int)
              and first.get("frame_end", 0) >= first.get("frame_start", 1)
              and "Sheet1" in first.get("message", ""),
              {"reply": first, "failed": failed, **seen})

    hidden.hide_viewport = False
    bpy.context.view_layer.update()
    second, failed = call("export_usd", filepath=os.path.join(folder, "b.usdc"))
    mcp_check(result, "B_nothing_hidden_reports_nothing",
              not failed and second.get("hidden_not_exported") == []
              and sorted(second.get("exported", [])) == ["Sheet0", "Sheet1"],
              {"reply": second, "failed": failed})

    from pxr import Usd

    made[0].hide_select = True
    locked_path = os.path.join(folder, "c.usdc")
    third, failed = call("export_usd", filepath=locked_path)
    # Held while it is walked: a stage nothing refers to expires its prims.
    stage = Usd.Stage.Open(locked_path) if os.path.exists(locked_path) else None
    meshes = [p.GetName() for p in stage.Traverse()
              if p.GetTypeName() == "Mesh"] if stage else []
    del stage
    mcp_check(result, "C_selection_locked_object_is_written",
              not failed and len(meshes) == 2 and made[0].hide_select,
              {"reply": third, "meshes": meshes, "lock": made[0].hide_select})

    made[0].hide_select = False
    hidden.hide_select = True
    bpy.context.view_layer.update()
    refused_path = os.path.join(folder, "d.usdc")
    fourth, failed = call("export_usd", filepath=refused_path)
    text = str(fourth)
    mcp_check(result, "D_collection_selection_lock_is_refused",
              failed and "Selection is disabled" in text and "Sheet1" in text
              and not os.path.exists(refused_path),
              {"reply": fourth, "failed": failed})
    hidden.hide_select = False
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
finally:
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
    shutil.rmtree(folder, ignore_errors=True)
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
