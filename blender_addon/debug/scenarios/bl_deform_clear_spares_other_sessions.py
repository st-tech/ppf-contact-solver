# File: scenarios/bl_deform_clear_spares_other_sessions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Clear All Deformations leaves another session's captures alone.
#
# Every unsaved .blend of every Blender session keeps its captures in one temp
# folder. The sweep of orphaned captures deleted every file there that no group
# of THIS file claimed, so clearing in one session deleted the captures of
# another. In that folder only a file this file can prove its own is swept: an
# object of this file carries its UUID, or this session wrote or loaded it. A
# saved file has a folder of its own and sweeps all of it.
#
#   A. foreign_files_stay: a static and a pin capture of an unknown UUID stay,
#      and the Clear All button does not count them.
#   B. own_object_file_goes: a capture of an object of this file in no group goes.
#   C. session_written_goes: a capture this session holds in memory goes.
#   D. none_to_clear: with no file the sweep removes nothing and says so.
#   E. saved_folder_is_swept: after a save the per-file folder is swept whole.
#   F. sessions_get_own_folders: while one holder has the temp "data" folder, a
#      second gets "data-2", and takes "data" again once the first lets go.
#
# Pure Blender scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
import numpy
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    pc2 = __import__(pkg + ".core.pc2", fromlist=["clear_orphan_deform_caches"])
    uuidreg = __import__(pkg + ".core.uuid_registry",
                         fromlist=["get_or_create_object_uuid"])
    scene = bpy.context.scene
    if bpy.data.filepath:
        raise RuntimeError("the scenario starts from an unsaved file")
    made = []

    def put(key):
        path = pc2.get_pc2_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [numpy.zeros((2, 3)), numpy.zeros((2, 3))])
        made.append(path)
        return os.path.basename(path)

    def present(*names):
        folder = pc2.get_pc2_dir()
        return [n for n in names if os.path.exists(os.path.join(folder, n))]

    d_removed = pc2.clear_orphan_deform_caches(scene)

    mesh = bpy.data.meshes.new("Mine")
    mine = bpy.data.objects.new("Mine", mesh)
    scene.collection.objects.link(mine)
    own_uid = uuidreg.get_or_create_object_uuid(mine)

    foreign_static = put("0f0f0f0f-aaaa-bbbb-cccc-111111111111" + pc2.STATIC_DEFORM_SUFFIX)
    foreign_pin = put("0f0f0f0f-aaaa-bbbb-cccc-222222222222__Top" + pc2.PIN_DEFORM_SUFFIX)
    own_file = put(own_uid + pc2.STATIC_DEFORM_SUFFIX)
    held_key = "0f0f0f0f-aaaa-bbbb-cccc-333333333333" + pc2.STATIC_DEFORM_SUFFIX
    held_file = put(held_key)
    pc2._static_deform_cache[held_key] = numpy.zeros((2, 2, 3))

    before_count = pc2.count_deform_cache_files(scene)
    removed, failed = pc2.clear_orphan_deform_caches(scene)
    result["checks"]["A_foreign_files_stay"] = {
        "ok": present(foreign_static, foreign_pin) == [foreign_static, foreign_pin]
        and not failed and pc2.count_deform_cache_files(scene) == 0,
        "details": {"left": present(foreign_static, foreign_pin),
                    "count": pc2.count_deform_cache_files(scene)}}
    result["checks"]["B_own_object_file_goes"] = {
        "ok": present(own_file) == [] and before_count == 2 and removed == 2,
        "details": {"before": before_count, "removed": removed}}
    result["checks"]["C_session_written_goes"] = {
        "ok": present(held_file) == [], "details": {}}
    again = pc2.clear_orphan_deform_caches(scene)
    result["checks"]["D_none_to_clear"] = {
        "ok": d_removed == (0, []) and again == (0, []),
        "details": {"empty": d_removed, "again": again}}

    # E: a saved file's folder is its own, every file in it is swept.
    for name in (foreign_static, foreign_pin):
        try:
            os.remove(os.path.join(pc2.get_pc2_dir(), name))
        except FileNotFoundError:
            pass
    pc2._static_deform_cache.clear()
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(tempfile.mkdtemp(), "deform_sweep.blend"))
    saved_static = put("0f0f0f0f-aaaa-bbbb-cccc-444444444444" + pc2.STATIC_DEFORM_SUFFIX)
    swept = pc2.clear_orphan_deform_caches(bpy.context.scene)
    result["checks"]["E_saved_folder_is_swept"] = {
        "ok": present(saved_static) == [] and swept[0] == 1,
        "details": {"swept": swept}}

    # F: the lock kept by ``held`` stands for another running Blender.
    import sys
    folders = __import__(pkg + ".core.unsaved_dir", fromlist=["unsaved_dir"])
    first = folders.unsaved_dir()
    held = getattr(sys, folders._HELD)
    delattr(sys, folders._HELD)
    second = folders.unsaved_dir()
    getattr(sys, folders._HELD)[2].close()
    held[2].close()
    delattr(sys, folders._HELD)
    third = folders.unsaved_dir()
    temp = tempfile.gettempdir()
    result["checks"]["F_sessions_get_own_folders"] = {
        "ok": first == third == os.path.join(temp, "data")
        and second == os.path.join(temp, "data-2"),
        "details": {"first": first, "second": second, "third": third}}
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
finally:
    for path in locals().get("made", []):
        try:
            os.remove(path)
        except OSError:
            pass
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
