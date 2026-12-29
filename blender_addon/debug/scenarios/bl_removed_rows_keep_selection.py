# File: scenarios/bl_removed_rows_keep_selection.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A ROW THE ADD-ON TAKES OUT OF A LIST ON ITS OWN LEAVES THE SELECTION ON ITS
# ROW.
#
# A list's selection is an index, so a row removed above the selected one has
# to move it up one place, or the panel's Remove, Bake and the rest act on the
# next object. The cascade after an object is deleted, a bake that takes the
# objects it baked out of their groups, and the cleanup of records with no
# UUID only clamped the index to the list's length.
#
#   A. deleted_object -- the object above the selected one is deleted and the
#      cleanup runs: the same object stays selected.
#   B. bake_all_single_frame -- Bake All Single Frame takes out the one cached
#      object above the selected one.
#   C. bake_animation_finalize -- the finalize of Bake Animation does.
#   D. unmigrated_references -- pins and merge pairs that name an object by
#      name only are dropped above the selected rows.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import traceback

import numpy

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
pc2 = mod("core.pc2")
groups = mod("models.groups")
group_ops = mod("ui.dynamics.group_ops")
dyn_utils = mod("ui.dynamics.utils")
bake = mod("ui.dynamics.bake_ops")

NAMES = ("A", "B", "C", "D")


def build(cached=()):
    bpy.ops.wm.read_homefile(use_factory_startup=True)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(
        os.path.dirname(PROBE_DIR), "removed_rows.blend"))
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    for i, name in enumerate(NAMES):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0)], [], [(0, 1, 2)])
        mesh.update()
        obj = bpy.data.objects.new(name, mesh)
        obj.location = (2 * i, 0, 0)
        bpy.context.scene.collection.objects.link(obj)
        cloth.add(name)
        if name in cached:
            rest = numpy.array([v.co for v in mesh.vertices], dtype=numpy.float32)
            path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
            os.makedirs(os.path.dirname(path), exist_ok=True)
            pc2.write_pc2(path, [rest, rest])
            pc2.setup_mesh_cache_modifier(obj, path, frame_start=1)
    group().assigned_objects_index = 2


def group():
    return groups.get_addon_data(bpy.context.scene).object_group_0


def selection():
    g = group()
    names = [a.name for a in g.assigned_objects]
    i = g.assigned_objects_index
    return {"rows": names, "selected": names[i] if 0 <= i < len(names) else i}


def check(name):
    got = selection()
    dh.record(name, got == {"rows": ["B", "C", "D"], "selected": "C"}, got)


try:
    build()
    bpy.data.objects.remove(bpy.data.objects["A"], do_unlink=True)
    group_ops._apply_cleanup()
    check("A_deleted_object")

    build(cached=("A",))
    bpy.ops.solver.bake_all_single_frame("EXEC_DEFAULT")
    check("B_bake_all_single_frame")

    build()
    uid = group().assigned_objects[0].uuid
    for _ in bake._leave_groups_steps(
            bpy.context.scene.session_uid, {0: {uid}}, {}):
        pass
    check("C_bake_animation_finalize")

    build()
    g = group()
    for name in ("Gone", "B", "C"):
        g.pin_vertex_groups.add().name = f"[{name}][v]"
    g.pin_vertex_groups_index = 1
    state = groups.get_addon_data(bpy.context.scene).state
    for a, b in (("Gone", "B"), ("B", "C"), ("C", "D")):
        pair = state.merge_pairs.add()
        pair.object_a, pair.object_b = a, b
    state.merge_pairs_index = 1
    dyn_utils.cleanup_unmigrated_references(g, "Gone")
    got = {"pin": g.pin_vertex_groups[g.pin_vertex_groups_index].name,
           "pair": [state.merge_pairs[state.merge_pairs_index].object_a,
                    state.merge_pairs[state.merge_pairs_index].object_b]}
    dh.record("D_unmigrated_references",
              got == {"pin": "[B][v]", "pair": ["B", "C"]}, got)

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
