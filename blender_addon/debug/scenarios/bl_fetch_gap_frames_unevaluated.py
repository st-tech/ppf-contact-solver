# File: scenarios/bl_fetch_gap_frames_unevaluated.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The gap frames of a mesh that evaluates to itself are written without
# evaluating the depsgraph.
#
# The first frame of a run fills the frames before it, per object, right after
# the object before it was given its cache modifier. Each evaluation then
# rebuilt the scene's dependency graph, so the first frame grew with the square
# of the object count. A mesh with no modifier shown, no shape key and no
# animated data needs no evaluation: it is its own pose.
#
# Subtests:
#   A. plain_mesh_is_not_evaluated: a plain mesh, one with only its cache
#      modifier, and one with a modifier switched off.
#   B. a_mesh_that_can_differ_is_evaluated: a shown modifier, a shape key,
#      animated mesh data, and Edit Mode.
#   C. frames_are_what_evaluating_gives: every mesh above writes the same file
#      as with the shortcut turned off.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Writes cache files only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def plane(name):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(
        [(0, 0, 0), (1, 0, 0), (1, 1, 0.25), (0, 1, 0)], [], [(0, 1, 2, 3)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    return obj


try:
    dh = DriverHelpers(pkg, result)
    client = __import__(pkg + ".core.client", fromlist=["_gap_fill_poses"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["create_pc2_file"])
    utils = __import__(pkg + ".core.utils", fromlist=["x"])
    dh.save_blend(PROBE_DIR, "gap_frames.blend")
    folder = tempfile.mkdtemp(prefix="gap_frames_", dir=PROBE_DIR)

    meshes = {name: plane(name) for name in (
        "plain", "cache_only", "off", "shown", "keyed", "animated", "editing")}
    meshes["cache_only"].modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
    off = meshes["off"].modifiers.new("Off", "DISPLACE")
    off.strength, off.show_viewport = 0.5, False
    meshes["shown"].modifiers.new("Shown", "DISPLACE").strength = 0.5
    meshes["keyed"].shape_key_add(name="Basis")
    key = meshes["keyed"].shape_key_add(name="Lift")
    key.data[0].co.z = 2.0
    key.value = 1.0
    meshes["animated"].data.vertices[0].keyframe_insert("co", frame=1)

    calls = []
    real_eval = utils.eval_deform_local_positions

    def counted(obj, *args, **kwargs):
        calls.append(obj.name)
        return real_eval(obj, *args, **kwargs)

    utils.eval_deform_local_positions = counted
    shortcut = client._evaluates_to_its_mesh

    def write(name, tag):
        obj = meshes[name]
        path = os.path.join(folder, f"{name}_{tag}.pc2")
        pc2.create_pc2_file(path, len(obj.data.vertices))
        del calls[:]
        client._append_leading_gap_frames(
            path, 2, len(obj.data.vertices), obj, 1)
        count = len(calls)
        pc2.cache_files.release(path)
        with open(path, "rb") as f:
            return count, f.read()

    evaluated, same = {}, {}
    for name, obj in meshes.items():
        if name == "editing":
            bpy.context.view_layer.objects.active = obj
            bpy.ops.object.mode_set(mode="EDIT")
        evaluated[name], fast = write(name, "fast")
        client._evaluates_to_its_mesh = lambda *_: False
        _count, full = write(name, "full")
        client._evaluates_to_its_mesh = shortcut
        same[name] = fast == full
        if name == "editing":
            bpy.ops.object.mode_set(mode="OBJECT")
    utils.eval_deform_local_positions = real_eval

    plain = ("plain", "cache_only", "off")
    dh.record("A_plain_mesh_is_not_evaluated",
              all(evaluated[n] == 0 for n in plain), evaluated)
    dh.record("B_a_mesh_that_can_differ_is_evaluated",
              all(evaluated[n] > 0 for n in meshes if n not in plain),
              evaluated)
    dh.record("C_frames_are_what_evaluating_gives", all(same.values()), same)
    pc2.cache_files.release_all()
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
