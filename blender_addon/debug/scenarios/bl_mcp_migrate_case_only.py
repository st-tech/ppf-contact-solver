# File: scenarios/bl_mcp_migrate_case_only.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Migrate PC2 Cache after a .blend renamed only in case ("Case.blend" to
# "case.blend"), over MCP, read back from the folder and the modifier.
#
# On a case-insensitive file system (Windows', macOS's default) data/Case and
# data/case are one folder. The migration found its target "already there and
# non-empty" and refused, so the file could never be migrated; the folder is
# now renamed. Keeping a copy is refused there with a reason, since a folder
# cannot be kept beside itself. On a case-sensitive file system (Linux) the
# two are separate folders and the migration moves the cache as usual.
#
#   A. keep_copy on a folding file system: refused, nothing moved.
#   B. migrate (keep_copy off): the data folder is named "case", holds the
#      cache, the modifier names it, and nothing is reported missing.
#
# Pure UI scenario: no server, no solver, no transfer.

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

_rid = [1300]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import tempfile
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])

    work = tempfile.mkdtemp(prefix="migrate_case_")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    mesh = bpy.data.meshes.new("Solo")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("Solo", mesh)
    bpy.context.scene.collection.objects.link(obj)
    g = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g, "object_names": ["Solo"]})
    path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [np.zeros((4, 3), dtype=np.float32)] * 2)
    pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)

    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "Case.blend"))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(work, "case.blend"))
    folds = os.path.exists(os.path.join(work, "CASE.blend"))
    data = os.path.join(work, "data")

    def state():
        mod = obj.modifiers.get(pc2.MODIFIER_NAME)
        named = bpy.path.abspath(mod.filepath) if mod else ""
        reply = call("get_cache_status")
        return {
            "folders": sorted(os.listdir(data)),
            "modifier": os.path.relpath(named, work) if named else None,
            "named_exists": bool(named) and os.path.isfile(named),
            "missing": len(reply["missing_pc2_paths"]),
            "migration": (reply["migration"] or {}).get("to"),
        }

    before = state()
    if folds:
        copy = call("migrate_pc2_cache", {"keep_copy": True})
        after_copy = state()
        mcp_check(result, "A_keep_copy_refused_on_one_folder",
                  copy.get("status") == "error"
                  and "one folder" in copy.get("message", "")
                  and after_copy == before,
                  {"reply": copy, "before": before, "after": after_copy})
    else:
        mcp_check(result, "A_keep_copy_refused_on_one_folder", True,
                  {"skipped": "this file system tells case apart"})

    moved = call("migrate_pc2_cache", {"keep_copy": False})
    after = state()
    leaf = os.path.basename(path)
    mcp_check(result, "B_case_only_migration_renames_the_folder",
              before["migration"] == "data/case/"
              and moved.get("status") == "success"
              and after["folders"] == ["case"]
              and os.listdir(os.path.join(data, "case")) == [leaf]
              and after["modifier"] == os.path.join("data", "case", leaf)
              and after["named_exists"] and after["missing"] == 0
              and after["migration"] is None,
              {"folds": folds, "before": before, "reply": moved, "after": after})

    call("clear_solver")
    mcp_mod.stop_mcp_server()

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
