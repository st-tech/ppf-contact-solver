# File: scenarios/bl_mcp_migrate_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Migrate PC2 Cache and the first Save move a cache file out of the folder a
# restored modifier names. An undo brings back the old path while the file is
# in the new folder; the step after the undo makes the modifier name the file
# again, and a redo leaves it naming it.
#
#   A. migrate_move_undo_redo: Migrate with keep_copy off, then undo, redo,
#      undo: the modifier never names a missing file, and get_cache_status
#      reports no missing path after each step.
#   B. first_save_undo: the undo of a first Save (which moved the file from
#      the temporary folder) leaves the modifier naming the file.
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

_rid = [1100]


def call(name, args=None):
    _rid[0] += 1
    payload, _raw = mcp_tool(pkg, url, name, args or {}, request_id=_rid[0])
    return payload


try:
    import os
    import numpy as np
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    window = bpy.context.window_manager.windows[0]

    def undo():
        with bpy.context.temp_override(window=window):
            if bpy.ops.ed.undo.poll():
                bpy.ops.ed.undo()

    def redo():
        with bpy.context.temp_override(window=window):
            if bpy.ops.ed.redo.poll():
                bpy.ops.ed.redo()

    def push(message):
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo_push(message=message)

    def show(name):
        window.scene = bpy.data.scenes[name]
        bpy.context.view_layer.update()

    import tempfile
    work = tempfile.mkdtemp(prefix="migrate_undo_")

    def sheet(name):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    frames = np.zeros((2, 4, 3), dtype=np.float32)

    def where(obj=None):
        mod = bpy.data.objects["Solo"].modifiers.get(pc2.MODIFIER_NAME)
        if mod is None:
            return None
        path = bpy.path.abspath(mod.filepath)
        return (os.path.relpath(path, work), os.path.exists(path))

    def status():
        reply = call("get_cache_status")
        return (len(reply["missing_pc2_paths"]),
                (reply["migration"] or {}).get("to"))

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete()
    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    call("clear_solver")
    obj = sheet("Solo")
    g = call("create_group", {"type": "SHELL"})["group_uuid"]
    call("add_objects_to_group", {"group_uuid": g, "object_names": ["Solo"]})
    path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [frames[0]] * 2)
    pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
    push("cache")

    # ----- B ----------------------------------------------------------
    old_blend = os.path.join(work, "old.blend")
    bpy.ops.wm.save_as_mainfile(filepath=old_blend)
    saved = where()
    push("saved")
    undo()
    undone = where()
    redo()
    redone = where()
    mcp_check(result, "B_first_save_undo",
              saved == (os.path.join("data", "old", os.path.basename(saved[0])), True)
              and undone is not None and undone[1] and redone is not None and redone[1],
              {"saved": saved, "undone": undone, "redone": redone})

    # ----- A ----------------------------------------------------------
    new_blend = os.path.join(work, "new.blend")
    bpy.ops.wm.save_as_mainfile(filepath=new_blend)
    offered = status()
    push("renamed")
    moved = call("migrate_pc2_cache", {"keep_copy": False})
    after = (where(), status())
    undo()
    after_undo = (where(), status())
    redo()
    after_redo = (where(), status())
    undo()
    after_undo2 = (where(), status())
    ok_state = lambda s: s[0] is not None and s[0][1] and s[1][0] == 0
    mcp_check(result, "A_migrate_move_undo_redo",
              offered[1] == "data/new/" and moved["status"] == "success"
              # The status bar line, which counts the paths.
              and any("path" in n for n in moved.get("notes") or [])
              and ok_state(after) and ok_state(after_undo)
              and ok_state(after_redo) and ok_state(after_undo2),
              {"offered": offered, "moved": moved, "after": after,
               "undo": after_undo, "redo": after_redo, "undo2": after_undo2})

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
