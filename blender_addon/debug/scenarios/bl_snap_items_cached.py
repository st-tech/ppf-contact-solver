# File: scenarios/bl_snap_items_cached.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Snap and Merge dropdowns list every object of the file, and a redraw
# reads that list about ten times (both dropdowns, the Snap button's poll).
# Each read rebuilt the whole list with a tooltip per object, so a redraw
# cost grew with the object count times the reads. The list is now kept with
# the key it was built from.
#
#   A. snap_items_not_rebuilt: a read that finds the kept list reads each
#      object's UUID once (the key); the read that builds reads it twice.
#   B. snap_items_equal_fresh: the kept list equals a freshly built one.
#   C. snap_items_follow_edits: a rename, an added object, a removed object, a
#      changed UUID and a Curve assigned to a Rod group each show at once.
#   D. snap_items_follow_language: switching the language rebuilds the
#      tooltips in it.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True
BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, traceback
result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


try:
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    state_mod = __import__(pkg + ".ui.state", fromlist=["get_snap_objects"])
    uuid_mod = __import__(pkg + ".core.uuid_registry", fromlist=["get_object_uuid"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    group = api.create_group("SnapKept", "SHELL")

    def make(name, kind="MESH"):
        if kind == "MESH":
            bpy.ops.mesh.primitive_cube_add()
        else:
            bpy.ops.curve.primitive_bezier_curve_add()
        ob = bpy.context.active_object
        ob.name = name
        uuid_mod.get_or_create_object_uuid(ob)
        return ob

    def fresh():
        state_mod._snap_items_cache.clear()
        return list(state_mod.get_snap_objects(None, bpy.context))

    def shown():
        return [(i[0], i[1], str(i[2])) for i in
                state_mod.get_snap_objects(None, bpy.context)]

    calls = [0]
    real_uuid = uuid_mod.get_object_uuid

    def counting_uuid(*a, **k):
        calls[0] += 1
        return real_uuid(*a, **k)

    def uuid_reads_for(n):
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        for i in range(n):
            make("Kept%d" % i)
        state_mod._snap_items_cache.clear()
        uuid_mod.get_object_uuid = counting_uuid
        try:
            calls[0] = 0
            state_mod.get_snap_objects(None, bpy.context)
            built = calls[0]
            calls[0] = 0
            state_mod.get_snap_objects(None, bpy.context)
            kept = calls[0]
        finally:
            uuid_mod.get_object_uuid = real_uuid
        return built, kept

    (built_s, kept_s), (built_l, kept_l) = uuid_reads_for(3), uuid_reads_for(12)
    # A read that builds reads every object's UUID twice (the key, then the
    # list); a read that finds the kept list reads each once. A list rebuilt on
    # every read would save nothing, and the saving grows with the objects.
    record("A_snap_items_not_rebuilt",
           kept_s < built_s and kept_l < built_l
           and (built_l - kept_l) > (built_s - kept_s) > 0,
           {"built_3": built_s, "kept_3": kept_s,
            "built_12": built_l, "kept_12": kept_l})

    a = shown()
    again = state_mod.get_snap_objects(None, bpy.context)
    same = again is state_mod.get_snap_objects(None, bpy.context)
    record("B_snap_items_equal_fresh",
           same and a == [(i[0], i[1], str(i[2])) for i in fresh()]
           and len(a) == 13, {"kept_same_list": same, "n": len(a)})

    ok = {}
    ob = bpy.data.objects["Kept0"]
    ob.name = "Kept0x"
    # Same place in the name order, so only the name tells the lists apart.
    ok["rename"] = any(i[1] == "Kept0x" for i in shown()) and all(
        i[1] != "Kept0" for i in shown())
    extra = make("Extra")
    ok["add"] = any(i[1] == "Extra" for i in shown())
    uid_before = uuid_mod.get_object_uuid(extra)
    extra["_solver_uuid"] = "changed-uuid"
    ids = [i[0] for i in shown()]
    ok["uuid"] = (uuid_mod.get_object_uuid(extra) in ids) and (
        uid_before not in ids or uid_before == uuid_mod.get_object_uuid(extra))
    bpy.data.objects.remove(extra, do_unlink=True)
    ok["remove"] = all(i[1] != "Extra" for i in shown())
    curve = make("Wire", "CURVE")
    ok["curve_hidden"] = all(i[1] != "Wire" for i in shown())
    rod = api.create_group("SnapRod", "ROD")
    rod.add("Wire")
    ok["curve_shown"] = any(i[1] == "Wire" for i in shown())
    ok["equal_fresh"] = shown() == [(i[0], i[1], str(i[2])) for i in fresh()]
    record("C_snap_items_follow_edits", all(ok.values()), ok)

    view = bpy.context.preferences.view
    saved = (view.language, view.use_translate_tooltips)
    try:
        view.use_translate_tooltips = True
        view.language = "ja_JP"
        ja = shown()
        ja_fresh = [(i[0], i[1], str(i[2])) for i in fresh()]
        view.language = "en_US"
        en = shown()
        en_fresh = [(i[0], i[1], str(i[2])) for i in fresh()]
    finally:
        view.language, view.use_translate_tooltips = saved
    record("D_snap_items_follow_language",
           ja == ja_fresh and en == en_fresh and ja[1][2] != en[1][2], {"ja_tip": ja[1][2] if len(ja) > 1 else "",
                     "en_tip": en[1][2] if len(en) > 1 else ""})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
