# File: scenarios/bl_mcp_recover_rebinds_cache.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A solve cache whose file is beside the .blend is played, whichever way the
# file got its name.
#
# Background: Recover Auto Save opens a copy kept elsewhere, whose relative
# modifier path now leads to a folder that does not exist, and Save As back
# over the original carries that path along (//tmp/data/..). The cache files
# were next to the original all the time, but the self-repair that binds a
# cache only looked at modifiers with no path or the wrong format, so the
# modifier named a missing file for good.
#
#   A. recover_then_save_as: after Recover Auto Save and a Save As over the
#      original, the heal pass binds the modifier to the file in the data
#      folder next to the .blend, and that file exists.
#   B. bound_cache_is_left: a modifier that already names the file is not
#      touched (its path text stays as written).
#   C. unmigrated_cache_is_left: after a Save As to another folder the
#      modifier still reads the old folder's file, and the heal pass does not
#      rebind it to a file the new folder does not hold.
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
    import shutil
    import tempfile
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    client = __import__(pkg + ".core.client", fromlist=["x"])
    work = tempfile.mkdtemp()

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    mesh = bpy.data.meshes.new("Cloth")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new("Cloth", mesh)
    bpy.context.scene.collection.objects.link(obj)
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    group = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": group, "object_names": ["Cloth"]})
    original = os.path.join(work, "A.blend")
    bpy.ops.wm.save_as_mainfile(filepath=original)
    obj = bpy.data.objects["Cloth"]
    key = pc2.object_pc2_key(obj)
    path = pc2.get_pc2_path(key)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [np.zeros((4, 3), dtype=np.float32)] * 2)
    pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
    bpy.ops.wm.save_mainfile()
    bound = bpy.data.objects["Cloth"].modifiers[pc2.MODIFIER_NAME].filepath
    client.heal_mesh_caches_if_stale()
    mcp_check(result, "B_bound_cache_is_left",
              bpy.data.objects["Cloth"].modifiers[pc2.MODIFIER_NAME].filepath == bound,
              {"before": bound,
               "after": bpy.data.objects["Cloth"].modifiers[pc2.MODIFIER_NAME].filepath})

    def named():
        mod = bpy.data.objects["Cloth"].modifiers[pc2.MODIFIER_NAME]
        return (mod.filepath, os.path.exists(bpy.path.abspath(mod.filepath)))

    # C: Save As to another folder leaves the cache where it was.
    elsewhere = os.path.join(work, "moved", "M.blend")
    os.makedirs(os.path.dirname(elsewhere))
    bpy.ops.wm.save_as_mainfile(filepath=elsewhere)
    client.heal_mesh_caches_if_stale()
    kept = named()
    mcp_check(result, "C_unmigrated_cache_is_left",
              kept[1] and "data/A" in kept[0].replace("\\", "/"),
              {"modifier": kept})

    # A: an auto save kept elsewhere, recovered, and saved over the original.
    bpy.ops.wm.open_mainfile(filepath=original)
    autosave = os.path.join(work, "tmp", "1234_autosave.blend")
    os.makedirs(os.path.dirname(autosave))
    shutil.copyfile(original, autosave)
    bpy.ops.wm.recover_auto_save(filepath=autosave)
    recovered = named()
    bpy.ops.wm.save_as_mainfile(filepath=original)
    carried = named()
    client.heal_mesh_caches_if_stale()
    healed = named()
    expected = os.path.realpath(pc2.get_pc2_path(
        pc2.object_pc2_key_readonly(bpy.data.objects["Cloth"])))
    mcp_check(result, "A_recover_then_save_as",
              not recovered[1] and not carried[1] and healed[1]
              and os.path.realpath(bpy.path.abspath(
                  bpy.data.objects["Cloth"].modifiers[pc2.MODIFIER_NAME].filepath))
              == expected,
              {"recovered": recovered, "carried": carried, "healed": healed,
               "expected": expected})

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
