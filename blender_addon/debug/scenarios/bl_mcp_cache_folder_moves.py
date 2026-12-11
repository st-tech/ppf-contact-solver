# File: scenarios/bl_mcp_cache_folder_moves.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Moving and deleting the solver's cache files, over MCP, read back from the
# disk, the modifiers and the groups.
#
#   A. failed_legacy_rename_is_refused: a solve kept under the object's old
#      name (<name>.pc2) is renamed to its UUID name before a bake reads it.
#      A rename the system refused was swallowed, so the bake read nothing,
#      deleted the modifier playing the solve and reported success. Every
#      bake tool now refuses naming the rename, with the file, the modifier
#      and the group untouched; once the rename can happen the bake runs
#      (accept: the object is keyed and out of its group).
#   B. bake_waits_for_migration: after a Save As under a new name, a mesh
#      still plays its solve from data/<old name>/ (its modifier names the
#      file there) and a curve records that folder. A bake read the new,
#      empty folder and stripped the modifier: every bake tool now refuses,
#      naming Migrate PC2 Cache, with nothing changed; after
#      migrate_pc2_cache the bake runs (accept).
#   C. cache_moves_wait_for_jobs: while a capture runs, migrate_pc2_cache,
#      clear_static_deformation and clear_all_deformations are refused naming
#      it, and the folder and the capture are as they were. Migrate PC2 Cache
#      moved the folder under the running job.
#   D. failed_delete_is_reported: a capture file the system refuses to delete
#      is reported by clear_static_deformation and clear_all_deformations,
#      and the capture is still there (has_cache). The failure was swallowed
#      and the tools answered success.
#
# No server, no solver: the caches are written through the add-on's own PC2
# writer, and failures are injected at the add-on's rename and delete.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# macOS GitHub-hosted runners block loopback HTTP from urllib to Blender's
# in-process MCP server, so the rig does not select this scenario there.
PLATFORMS = ("linux", "win32")


_DRIVER_BODY = r"""
import os, tempfile, types
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

folder = tempfile.mkdtemp(prefix="ppf_cache_moves_")
mcp_mod = None
try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    pc2 = imp(".core.pc2")
    groups = imp(".models.groups")
    bake_ops = imp(".ui.dynamics.bake_ops")
    static_ops = imp(".ui.dynamics.static_deform_ops")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "one.blend"))
    scene = bpy.context.scene

    port = mcp_alloc_free_port()
    actual_port, mcp_mod = mcp_start_server(pkg, port)
    url = "http://127.0.0.1:%d/mcp" % actual_port

    def call(name, **arguments):
        envelope, _resp = mcp_call(
            pkg, url, "tools/call", {"name": name, "arguments": arguments})
        return (mcp_tool_payload(envelope),
                bool((envelope.get("result") or {}).get("isError")))

    def assign(name, kind):
        created, _ = call("create_group")
        uuid = created["group_uuid"]
        call("set_group_type", group_uuid=uuid, type=kind)
        call("add_objects_to_group", group_uuid=uuid, object_names=[name])
        return uuid, groups.get_active_group_by_uuid(scene, uuid)

    def frames(n):
        return [np.full((n, 3), f, dtype=np.float32) for f in range(3)]

    def make_mesh(name, path_of=None):
        scene.frame_set(1)
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3)
        obj = bpy.context.object
        obj.name = name
        uuid, group = assign(name, "SHELL")
        path = (path_of or (lambda o: pc2.get_pc2_path(pc2.object_pc2_key(o))))(obj)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, frames(len(obj.data.vertices)))
        pc2.setup_mesh_cache_modifier(obj, path, frame_start=1.0)
        return {"obj": obj, "uuid": uuid, "group": group, "path": path}

    def make_curve(name):
        scene.frame_set(1)
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("POLY")
        spline.points.add(3)
        for i, point in enumerate(spline.points):
            point.co = (i, 0, 0, 1)
        obj = bpy.data.objects.new(name, data)
        scene.collection.objects.link(obj)
        uuid, group = assign(name, "ROD")
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, frames(4))
        return {"obj": obj, "uuid": uuid, "group": group, "path": path}

    def snapshot(row):
        obj = row["obj"]
        data = b""
        if os.path.exists(row["path"]):
            with open(row["path"], "rb") as f:
                data = f.read()
        return {
            "file": os.path.exists(row["path"]), "bytes": hash(data),
            "modifiers": [m.name for m in obj.modifiers],
            "assigned": len(row["group"].assigned_objects),
            "keyed": (obj.type == "MESH" and obj.data.shape_keys is not None)
            or bool(obj.animation_data and obj.animation_data.action),
        }

    def stop_job():
        # A bake that was wrongly accepted leaves a job running.
        if bake_ops.is_bake_running():
            bake_ops._abort_job()
            bake_ops._reset_job()

    def finish():
        # The modal operator needs an event loop this driver is holding, so
        # its own modal method is stepped here to the end of the job.
        class Stepped(bake_ops._ModalBakeBase):
            def report(self, level, message):
                self.reports.append((sorted(level), message))
        op = Stepped()
        op.reports = []
        while "RUNNING_MODAL" in op.modal(
                bpy.context, types.SimpleNamespace(type="TIMER")):
            pass
        return op.reports

    def bake_everywhere(rows, fragment):
        out = {}
        for tool in ("bake_group_animation", "bake_all_animation",
                     "bake_group_single_frame", "bake_all_single_frame"):
            scene.frame_set(2)
            for row in rows:
                before = snapshot(row)
                if tool.startswith("bake_group"):
                    payload, failed = call(
                        tool, group_uuid=row["uuid"], object_name=row["obj"].name)
                else:
                    payload, failed = call(tool)
                stop_job()
                after = snapshot(row)
                out[f"{tool}:{row['obj'].name}"] = {
                    "failed": failed, "reply": str(payload)[:500],
                    "before": before, "after": after,
                    "ok": failed and before == after and fragment in str(payload)
                    and row["obj"].name in str(payload),
                }
        return all(v["ok"] for v in out.values()), out

    # ----- A ---------------------------------------------------------------
    legacy = make_mesh("Legacy", path_of=lambda o: pc2.get_pc2_path(o.name))
    real_rename = pc2.rename_without_replacing

    def refusing_rename(source, target):
        raise PermissionError(13, "the file is held by another program", source)

    pc2.rename_without_replacing = refusing_rename
    try:
        ok, rows = bake_everywhere([legacy], "could not be renamed")
    finally:
        pc2.rename_without_replacing = real_rename
    payload, failed = call("bake_group_animation", group_uuid=legacy["uuid"],
                           object_name="Legacy")
    reports = finish() if not failed else []
    accepted = snapshot(legacy)
    mcp_check(result, "A_failed_legacy_rename_is_refused",
              ok and not failed and reports and reports[0][0] == ["INFO"]
              and accepted["assigned"] == 0 and accepted["keyed"]
              and not accepted["file"],
              {"refused": rows, "accept": {"reply": str(payload),
                                            "reports": reports, "after": accepted}})
    bpy.data.objects.remove(legacy["obj"])
    call("delete_all_groups")

    # ----- B (refused), then C and D, then B (accepted) ----------------------
    moved = make_mesh("Moved")
    curve = make_curve("MovedCurve")
    wall_mesh = bpy.data.meshes.new("Wall")
    wall_mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [],
                          [(0, 1, 2, 3)])
    wall = bpy.data.objects.new("Wall", wall_mesh)
    scene.collection.objects.link(wall)
    wall_uuid, _ = assign("Wall", "STATIC")
    pc2.write_static_deform_pc2(
        wall, np.zeros((3, 4, 3), dtype="<f"), pc2.written_capture_record(wall))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "two.blend"))
    old_dir = os.path.join(folder, "data", "one")
    old_listing = sorted(os.listdir(old_dir))
    status, _ = call("get_cache_status")
    ok_mesh, rows_b = bake_everywhere([moved], "Migrate PC2 Cache")
    # A curve with no solve where it is read now is not bakeable on its own;
    # Bake All Animation queues it regardless, and evicted it.
    before = snapshot(curve)
    payload, failed = call("bake_all_animation")
    stop_job()
    rows_b["bake_all_animation:MovedCurve"] = {
        "failed": failed, "reply": str(payload)[:500], "before": before,
        "after": snapshot(curve),
    }
    ok_curve = (failed and before == snapshot(curve)
                and "'MovedCurve': its solve is kept at" in str(payload))

    # ----- C: a capture job running (its timer is never stepped here) --------
    started, why = static_ops.start_capture_for_objects(bpy.context, [wall])
    wall_status_before, _ = call("get_static_deformation_status",
                                 group_uuid=wall_uuid, object_name="Wall")
    tries = {}
    for tool, args in (("migrate_pc2_cache", {"keep_copy": False}),
                       ("clear_static_deformation",
                        {"group_uuid": wall_uuid, "object_name": "Wall"}),
                       ("clear_all_deformations", {})):
        payload, failed = call(tool, **args)
        tries[tool] = {"failed": failed, "reply": str(payload)[:300],
                       "ok": failed and "capture" in str(payload)}
    wall_status_after, _ = call("get_static_deformation_status",
                                group_uuid=wall_uuid, object_name="Wall")
    still = sorted(os.listdir(old_dir)) if os.path.isdir(old_dir) else None
    static_ops.cleanup_capture(bpy.context)
    mcp_check(result, "C_cache_moves_wait_for_jobs",
              started and all(t["ok"] for t in tries.values())
              and still == old_listing
              and wall_status_after.get("has_cache") is True
              and wall_status_after == wall_status_before,
              {"started": started, "why": why, "tries": tries,
               "before": old_listing, "after": still,
               "wall": [wall_status_before, wall_status_after]})

    # ----- D ---------------------------------------------------------------
    stuck_path = pc2.get_pc2_path(pc2.static_deform_pc2_key(wall))
    real_delete = pc2.delete_cache_file

    def refusing_delete(path):
        if os.path.normcase(os.path.abspath(path)) == os.path.normcase(
                os.path.abspath(stuck_path)):
            raise PermissionError(13, "the file is held by another program", path)
        real_delete(path)

    rows_d = {}
    pc2.delete_cache_file = refusing_delete
    try:
        for tool, args in (("clear_static_deformation",
                            {"group_uuid": wall_uuid, "object_name": "Wall"}),
                           ("clear_all_deformations", {})):
            payload, failed = call(tool, **args)
            status_d, _ = call("get_static_deformation_status",
                               group_uuid=wall_uuid, object_name="Wall")
            rows_d[tool] = {"failed": failed, "reply": str(payload)[:400],
                            "has_cache": status_d.get("has_cache"),
                            "ok": failed and "held by another program" in str(payload)
                            and status_d.get("has_cache") is True}
    finally:
        pc2.delete_cache_file = real_delete
    payload, failed = call("clear_static_deformation",
                           group_uuid=wall_uuid, object_name="Wall")
    status_d, _ = call("get_static_deformation_status",
                       group_uuid=wall_uuid, object_name="Wall")
    mcp_check(result, "D_failed_delete_is_reported",
              all(v["ok"] for v in rows_d.values()) and not failed
              and status_d.get("has_cache") is False
              and not os.path.exists(stuck_path),
              {"refused": rows_d, "accept": {"reply": str(payload),
                                             "status": status_d}})

    # ----- B accepted ------------------------------------------------------
    migrated, migrate_failed = call("migrate_pc2_cache", keep_copy=False)
    moved["path"] = pc2.get_pc2_path(pc2.object_pc2_key(moved["obj"]))
    curve["path"] = pc2.get_pc2_path(pc2.object_pc2_key(curve["obj"]))
    payload, failed = call("bake_all_animation")
    reports = finish() if not failed else []
    after = {"mesh": snapshot(moved), "curve": snapshot(curve)}
    mcp_check(result, "B_bake_waits_for_migration",
              (status.get("migration") or {}).get("to") == "data/two/"
              and ok_mesh and ok_curve and not migrate_failed and not failed
              and reports and reports[0][0] == ["INFO"]
              and all(row["assigned"] == 0 and not row["file"]
                      for row in after.values())
              and after["mesh"]["keyed"],
              {"status": status, "refused": rows_b, "migrate": migrated,
               "accept": {"reply": str(payload), "reports": reports,
                          "after": after}})

    call("delete_all_groups")
    mcp_mod.stop_mcp_server()
    mcp_mod = None

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
    if mcp_mod is not None:
        mcp_mod.stop_mcp_server()
"""


_DRIVER_TEMPLATE = ml.MCP_LIB + "\nimport traceback\n" + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
