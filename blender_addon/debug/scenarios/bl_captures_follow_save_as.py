# File: scenarios/bl_captures_follow_save_as.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A .blend saved under another path takes its captured deformations along.
#
# Background: captures (STATIC colliders and pins) are files in the open
# file's own data/<name>/ folder. Only the first save of an unsaved file
# moved them; Save As and Save Copy left the written file without them, so
# its collider and pin had to be captured again. A capture beside a solve
# cache must not hide the panel's missing-cache notice, nor make Migrate PC2
# Cache refuse the folder as already holding something.
#
#   A. save_as_carries_captures: after Save As and a reload, both capture
#      status tools report the captures, with their frames.
#   B. migration_still_offered: get_cache_status still lists the solve cache
#      the new file lacks and offers the migration.
#   C. migrate_beside_captures: migrate_pc2_cache succeeds, the solve cache
#      arrives, and a capture cleared since the Save As stays cleared.
#   D. save_copy_carries_captures: Save Copy writes the captures beside the
#      copy and leaves the open file where it was.
#   E. overwritten_file_loses_stale_capture: Save As over a file that had a
#      capture the source does not have removes it.
#   F. copied_on_disk_still_migrates_captures: a .blend copied outside
#      Blender gets the captures through Migrate PC2 Cache.
#   G. unsaved_save_copy: Save Copy of a file never saved writes its captures
#      beside the copy and keeps them for the open file.
#   H. nothing_made_without_captures: Save As of a file with a solve cache and
#      no capture makes no data folder for the new name.
#   I. failed_migration_leaves_the_folder: a Migrate PC2 Cache whose copy
#      fails part way leaves nothing of it behind, whether it copied the
#      folder or single files beside the captures, and the next try succeeds.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

# macOS GitHub-hosted runners block loopback HTTP to Blender's MCP server.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, shutil, tempfile, traceback
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["write_pc2"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"])
    solver = api.solver
    work = tempfile.mkdtemp()

    def blend(name):
        return os.path.join(work, name + ".blend")

    def data(name, entry=""):
        return os.path.join(work, "data", name, entry)

    def files(name):
        folder = data(name)
        return sorted(os.listdir(folder)) if os.path.isdir(folder) else []

    def sheet(name, z):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, z), (1, 0, z), (1, 1, z), (0, 1, z)], [],
                         [(0, 1, 2, 3)])
        obj = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(obj)
        return obj

    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.wm.save_as_mainfile(filepath=blend("first"))
    collider, cloth = sheet("Collider", 0.0), sheet("Cloth", 1.0)
    cloth.vertex_groups.new(name="Pin").add([0], 1.0, "REPLACE")
    static = solver.create_group("Colliders", "STATIC")
    static.add("Collider")
    shell = solver.create_group("Cloths", "SHELL")
    shell.add("Cloth")
    shell.create_pin("Cloth", "Pin")
    groups = __import__(pkg + ".models.groups",
                        fromlist=["get_addon_data"])
    pc2.write_static_deform_pc2(collider, np.zeros((3, 4, 3), dtype="<f"), pc2.written_capture_record(collider))
    pc2.write_pin_anim_pc2(cloth, "Pin", np.zeros((4, 1, 3), dtype="<f"), pc2.written_capture_record(cloth))
    for group in groups.iterate_active_object_groups(bpy.context.scene):
        for pin in group.pin_vertex_groups:
            pin.has_captured_anim = True
    # A solve cache for the cloth, played through its modifier.
    key = pc2.object_pc2_key(cloth)
    pc2.write_pc2(pc2.get_pc2_path(key),
                  [np.zeros((4, 3), dtype="<f")] * 2)
    pc2.setup_mesh_cache_modifier(cloth, pc2.get_pc2_path(key))
    bpy.ops.wm.save_mainfile()
    solve_name = key + ".pc2"
    captures = [n for n in files("first") if n != solve_name]
    static_uuid, shell_uuid = static.uuid, shell.uuid

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port
    counter = [100]

    def call(name, arguments=None):
        counter[0] += 1
        envelope, _resp = mcp_call(pkg, url, "tools/call",
                                   {"name": name, "arguments": arguments or {}},
                                   request_id=counter[0], timeout=60.0)
        res = envelope.get("result") or {}
        return mcp_tool_payload(envelope), res.get("isError"), envelope.get("error")

    def status():
        s = call("get_static_deformation_status",
                 {"group_uuid": static_uuid, "object_name": "Collider"})[0]
        p = call("get_pin_deformation_status",
                 {"group_uuid": shell_uuid,
                  "vertex_group_identifier": "Cloth::Pin"})[0]
        return {"static": [s.get("has_cache"), s.get("frame_count")],
                "pin": p.get("has_cache")}

    carried = {"static": [True, 3], "pin": True}

    # A. Save As, then reload so nothing is served from memory.
    bpy.ops.wm.save_as_mainfile(filepath=blend("second"))
    bpy.ops.wm.open_mainfile(filepath=blend("second"))
    got = status()
    mcp_check(result, "A_save_as_carries_captures",
              len(captures) == 2 and got == carried,
              {"status": got, "second": files("second")})

    # B. The solve cache stayed behind and the panel says so.
    cache, _e, _p = call("get_cache_status")
    mcp_check(result, "B_migration_still_offered",
              (cache.get("migration") or {}).get("from") == "data/first/"
              and any(p.endswith(solve_name) and "second" in p
                      for p in cache.get("missing_pc2_paths") or []),
              cache)

    # C. Clear the collider's capture here, then migrate.
    _p, clear_error, _q = call("clear_static_deformation",
                               {"group_uuid": static_uuid,
                                "object_name": "Collider"})
    moved, move_error, protocol = call("migrate_pc2_cache")
    after = status()
    mcp_check(result, "C_migrate_beside_captures",
              not clear_error and not move_error and protocol is None
              and os.path.isfile(data("second", solve_name))
              and after == {"static": [False, 0], "pin": True}
              and os.path.isfile(data("first", solve_name))
              and len(files("first")) == 3,
              {"reply": moved, "status": after, "second": files("second"),
               "first": files("first")})

    # D. Save Copy of the first file.
    bpy.ops.wm.open_mainfile(filepath=blend("first"))
    bpy.ops.wm.save_as_mainfile(filepath=blend("copy"), copy=True)
    mcp_check(result, "D_save_copy_carries_captures",
              [n for n in files("copy") if n.endswith(".pc2")] == captures
              and bpy.data.filepath == blend("first") and status() == carried,
              {"copy": files("copy"), "filepath": bpy.data.filepath})

    # E. "second" has no static capture; write it over "copy", which has one.
    bpy.ops.wm.open_mainfile(filepath=blend("second"))
    bpy.ops.wm.save_as_mainfile(filepath=blend("copy"))
    bpy.ops.wm.open_mainfile(filepath=blend("copy"))
    got = status()
    mcp_check(result, "E_overwritten_file_loses_stale_capture",
              got == {"static": [False, 0], "pin": True},
              {"status": got, "copy": files("copy")})

    # F. Copied outside Blender: no data folder until Migrate PC2 Cache.
    shutil.copy(blend("first"), blend("disk"))
    bpy.ops.wm.open_mainfile(filepath=blend("disk"))
    before = status()
    _p, move_error, protocol = call("migrate_pc2_cache")
    after = status()
    mcp_check(result, "F_copied_on_disk_still_migrates_captures",
              before == {"static": [False, 0], "pin": False}
              and not move_error and protocol is None and after == carried,
              {"before": before, "after": after, "disk": files("disk")})

    # H. A solve cache alone is not carried, and nothing is made for it.
    bpy.ops.wm.open_mainfile(filepath=blend("disk"))
    pc2.clear_all_static_deform_animation()
    pc2.clear_all_pin_anim_animation()
    bpy.ops.wm.save_as_mainfile(filepath=blend("bare"))
    mcp_check(result, "H_nothing_made_without_captures",
              solve_name in files("disk")
              and not os.path.exists(data("bare")),
              {"disk": files("disk"), "bare": files("bare")})

    # I. A copy that runs out of space part way.
    def full_disk(*paths, **_kw):
        target = paths[1]
        if not target.endswith(".pc2"):
            os.makedirs(target)
            target = os.path.join(target, "partial")
        with open(target, "wb") as f:
            f.write(b"part")
        raise OSError("no space left")

    seen, ok = {}, True
    shutil.copy(blend("first"), blend("fresh"))
    for stem, patched in (("fresh", "copytree"), ("beside", "copy2")):
        if stem == "beside":
            bpy.ops.wm.open_mainfile(filepath=blend("first"))
            bpy.ops.wm.save_as_mainfile(filepath=blend(stem))
        else:
            bpy.ops.wm.open_mainfile(filepath=blend(stem))
        before = files(stem)
        real = getattr(shutil, patched)
        setattr(shutil, patched, full_disk)
        try:
            reply, failed, _p = call("migrate_pc2_cache")
        finally:
            setattr(shutil, patched, real)
        left = files(stem)
        _p, retry_error, protocol = call("migrate_pc2_cache")
        seen[stem] = {"reply": reply, "before": before, "left": left,
                      "after": files(stem)}
        ok = (ok and bool(failed) and left == before and not retry_error
              and protocol is None and solve_name in files(stem))
    mcp_check(result, "I_failed_migration_leaves_the_folder", ok, seen)

    # G. Never saved: the captures sit in the temp folder.
    bpy.ops.wm.read_homefile(use_empty=True)
    loose = sheet("Loose", 0.0)
    pc2.write_static_deform_pc2(loose, np.zeros((2, 4, 3), dtype="<f"), pc2.written_capture_record(loose))
    temp_file = pc2.get_pc2_path(pc2.static_deform_pc2_key(loose))
    bpy.ops.wm.save_as_mainfile(filepath=blend("loose"), copy=True)
    name = os.path.basename(temp_file)
    mcp_check(result, "G_unsaved_save_copy",
              not bpy.data.filepath and os.path.isfile(temp_file)
              and [n for n in files("loose") if n.endswith(".pc2")] == [name],
              {"loose": files("loose"), "temp": os.path.isfile(temp_file)})
    pc2.remove_static_deform_pc2(loose)

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
