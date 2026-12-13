# File: scenarios/bl_mcp_export_reports_cacheless.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# export_usd and export_alembic name a simulated mesh they leave out because
# its cache is gone.
#
# Background: a mesh whose ContactSolverCache modifier points at a file that
# is not there (or holds no frame) has nothing to sample, so the export skips
# it. The reply listed the others under exported and nothing said the mesh was
# missing from the file, so a client believed every simulated mesh was in it.
#
# No server, no solver: the caches are written to disk and attached as the
# fetch does.
#
#   A. cacheless_mesh_is_reported -- with the cache file of one of two
#      simulated meshes deleted, both formats name it under
#      no_cache_not_exported, list only the other under exported, and say so
#      in the message.
#   B. nothing_missing_reports_nothing -- with both caches there, both are
#      exported and no_cache_not_exported is empty.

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

folder = tempfile.mkdtemp(prefix="ppf_export_cacheless_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "export.blend"))

    made, paths = [], []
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
        paths.append(path)

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(tool_name, **arguments):
        payload, raw = mcp_tool(pkg, url, tool_name, arguments, timeout=60.0)
        return payload, bool(raw.get("isError"))

    both, failed = call("export_usd", filepath=os.path.join(folder, "b.usdc"))
    mcp_check(result, "B_nothing_missing_reports_nothing",
              not failed and both.get("no_cache_not_exported") == []
              and sorted(both.get("exported", [])) == ["Sheet0", "Sheet1"],
              {"reply": both, "failed": failed})

    os.remove(paths[1])
    replies = {}
    for tool_name, name in (("export_usd", "a.usdc"), ("export_alembic", "a.abc")):
        replies[tool_name] = call(tool_name, filepath=os.path.join(folder, name))
    mcp_check(result, "A_cacheless_mesh_is_reported",
              all(not failed and reply.get("no_cache_not_exported") == ["Sheet1"]
                  and reply.get("exported") == ["Sheet0"]
                  and "Sheet1" in reply.get("message", "")
                  for reply, failed in replies.values()),
              {"replies": replies})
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
