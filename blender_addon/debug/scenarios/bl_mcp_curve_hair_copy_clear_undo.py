# File: scenarios/bl_mcp_curve_hair_copy_clear_undo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The cache a legacy Curve or a Hair Curves object holds, through Scene >
# Full Copy, Clear Solver and an undo.
#
# Background: a Curve has no cache modifier, so the bookkeeping that works
# from the modifier skipped it. The data folder recorded on it
# (``_solver_cache_folder``) stayed on the copy of a scene, which then reported
# a solve that was never there as a missing cache; Clear Solver left a Curve's
# playback and file standing although it clears every mesh and hair object;
# and an undo of the clearing brought the folder record back with the file
# gone, so the notice named a missing file again.
#
#   A. <kind>_full_copy_owns_no_cache: the copy of a scene whose object holds
#      a solve carries no folder record, the new scene reports nothing
#      missing, and the original keeps its file and record.
#   B. <kind>_clear_solver_clears: Clear Solver takes the object's playback,
#      file and folder record away.
#   C. <kind>_undo_of_clearing_reports_nothing: after the clearing is undone,
#      the cache status of the scene names no missing file.
#   D. clear_solver_leaves_uninvolved_meshes_unstamped: Clear Solver writes no
#      UUID on a mesh that took no part in the solver.
#   E. snap_refusal_writes_no_uuid: snap_to_vertices on an object the Snap
#      pulldowns cannot list (an empty, a light) refuses without stamping a
#      UUID on it; two meshes are not refused for their type.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r

BACKENDS = ("real",)

NEEDS_BLENDER = True

PLATFORMS = ("linux", "win32")

_CHECKS = tuple(
    f"{part}_{kind}_{what}"
    for kind in ("curve", "hair")
    for part, what in (
        ("A", "full_copy_owns_no_cache"),
        ("B", "clear_solver_clears"),
        ("C", "undo_of_clearing_reports_nothing"),
    )
) + (
    "D_clear_solver_leaves_uninvolved_meshes_unstamped",
    "E_snap_refusal_writes_no_uuid",
)

_DRIVER_BODY = r"""
import os
import tempfile
import traceback
import numpy as np

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    pc2 = __import__(pkg + ".core.pc2", fromlist=["x"])
    hair_mod = __import__(pkg + ".core.hair_curves", fromlist=["x"])
    solver = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    window = bpy.context.window_manager.windows[0]
    work = tempfile.mkdtemp(prefix="ppf_curve_copy_")

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    def tick():
        for obj in bpy.data.objects:
            obj.location.x += 0.01
        bpy.context.view_layer.update()
        bpy.context.evaluated_depsgraph_get().update()

    def rod():
        data = bpy.data.curves.new("Rod", "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("POLY")
        spline.points.add(2)
        for i, point in enumerate(spline.points):
            point.co = (i, 0, 0, 1)
        return bpy.data.objects.new("Obj", data)

    def fur():
        data = bpy.data.hair_curves.new("Fur")
        data.add_curves([3])
        return bpy.data.objects.new("Obj", data)

    def solved(obj):
        key = pc2.object_pc2_key(obj)
        os.makedirs(pc2.get_pc2_dir(), exist_ok=True)
        pc2.write_pc2(pc2.get_pc2_path(key),
                      [np.full((3, 3), 7.0, dtype="<f") for _ in range(3)])
        if obj.type == "CURVES":
            hair_mod.setup_cache_modifier(obj)
        pc2.load_curve_cache(key)
        return key

    def missing_in(scene):
        window.scene = scene
        return tool("get_cache_status").get("missing_pc2_paths")

    def playing(obj, key):
        return bool(obj.modifiers.get(pc2.MODIFIER_NAME)) or pc2.has_curve_cache(key)

    for kind, build in (("curve", rod), ("hair", fur)):
        first = bpy.data.scenes[0]
        window.scene = first
        for old in list(bpy.data.objects):
            bpy.data.objects.remove(old)
        folder = os.path.join(work, kind)
        os.makedirs(folder)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "a.blend"))
        obj = build()
        bpy.context.scene.collection.objects.link(obj)
        bpy.context.view_layer.update()
        solver.clear()
        group = solver.create_group(kind, "ROD")
        group.add(obj.name)
        key = solved(obj)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "a.blend"))
        path = pc2.get_pc2_path(key)

        # A
        with bpy.context.temp_override(window=window):
            bpy.ops.scene.new(type="FULL_COPY")
        copy = window.scene
        tick()
        twin = [o for o in copy.objects][0]
        miss = missing_in(copy)
        window.scene = first
        check("A_%s_full_copy_owns_no_cache" % kind,
              twin is not obj and twin.name != obj.name
              and pc2.CACHE_FOLDER_KEY not in twin and miss == []
              and obj.get(pc2.CACHE_FOLDER_KEY) and os.path.isfile(path),
              {"twin": twin.name, "twin_keys": list(twin.keys()), "missing": miss,
               "original_keys": list(obj.keys()), "file": os.path.isfile(path)})
        bpy.data.scenes.remove(copy)
        for extra in list(bpy.data.objects):
            if extra is not obj:
                bpy.data.objects.remove(extra)
        window.scene = first

        # C first (it needs the solve still standing), then B.
        bpy.ops.ed.undo_push(message="solved")
        pc2.cleanup_mesh_cache(obj)
        bpy.ops.ed.undo_push(message="cleared")
        with bpy.context.temp_override(window=window):
            bpy.ops.ed.undo()
        pc2.reconcile_caches_after_step()
        obj = bpy.data.objects["Obj"]
        miss = tool("get_cache_status").get("missing_pc2_paths")
        check("C_%s_undo_of_clearing_reports_nothing" % kind, miss == [],
              {"missing": miss, "keys": list(obj.keys())})

        # B
        key = solved(obj)
        reply = tool("clear_solver")
        check("B_%s_clear_solver_clears" % kind,
              reply.get("status") == "success"
              and not playing(obj, key)
              and not os.path.exists(pc2.get_pc2_path(key))
              and pc2.CACHE_FOLDER_KEY not in obj,
              {"reply": reply, "playing": playing(obj, key),
               "file": os.path.exists(pc2.get_pc2_path(key)),
               "keys": list(obj.keys())})

    # D
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    mesh = bpy.data.meshes.new("Idle")
    mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
    idle = bpy.data.objects.new("Idle", mesh)
    bpy.context.scene.collection.objects.link(idle)
    reply = tool("clear_solver")
    check("D_clear_solver_leaves_uninvolved_meshes_unstamped",
          reply.get("status") == "success" and "_solver_uuid" not in idle,
          {"reply": reply, "keys": list(idle.keys())})

    # E
    for old in list(bpy.data.objects):
        bpy.data.objects.remove(old)
    def sheet(name, x):
        m = bpy.data.meshes.new(name)
        m.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        o = bpy.data.objects.new(name, m)
        o.location.x = x
        bpy.context.scene.collection.objects.link(o)
        return o
    left = sheet("Left", 0.0)
    right = sheet("Right", 3.0)
    marker = bpy.data.objects.new("Marker", None)
    bpy.context.scene.collection.objects.link(marker)
    bpy.context.view_layer.update()
    refused = tool("snap_to_vertices", {"object_a": "Left", "object_b": "Marker"})
    refused2 = tool("snap_to_vertices", {"object_a": "Marker", "object_b": "Left"})
    stamped = [k for k in ("_solver_uuid",) if k in marker or k in left]
    snapped = tool("snap_to_vertices", {"object_a": "Left", "object_b": "Right"})
    check("E_snap_refusal_writes_no_uuid",
          refused.get("status") == "error" and refused2.get("status") == "error"
          and stamped == []
          and "pulldowns" not in snapped.get("message", ""),
          {"refused": refused, "refused2": refused2, "snapped": snapped,
           "cam_keys": list(marker.keys()), "left_keys": list(left.keys())})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
