# File: scenarios/bl_orphan_curve_playback.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Remove Stale Cache reaches a Curve that plays a solve after Delete Group.
#
# A legacy Curve has no ContactSolverCache modifier: it plays from a cache
# keyed by its UUID, and after a save and reopen from the file that key
# names. Delete Group leaves both, so the Curve kept playing, and
# find_orphan_solver_caches only looked for modifiers and listed nothing.
#
#   A. grouped_curve_is_not_stale: a Curve a Rod group holds is not listed.
#   B. deleted_group_lists_curve: after Delete Group the Curve is listed,
#      from memory and, once the memory is gone as after a reopen, from its
#      file.
#   C. remove_stops_playback: Remove Stale Cache takes the file, the cache and
#      the playback, and the points are at rest again.
#   D. nothing_stale_refuses: with nothing stale the tool removes nothing, and
#      a Curve with no UUID or no cache is never listed.
#   E. hair_curves_listed: a Hair Curves object whose group is deleted is listed
#      through its modifier, and removed.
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
    api = __import__(pkg + ".ops.api", fromlist=["solver"])
    pc2 = __import__(pkg + ".core.pc2", fromlist=["find_orphan_solver_caches"])
    hair = __import__(pkg + ".core.hair_curves", fromlist=["setup_cache_modifier"])
    handlers = __import__(pkg + ".mcp.handlers.simulation",
                          fromlist=["remove_stale_caches"])
    solver = api.solver
    run_handler = __import__(pkg + ".ops.api.solver",
                             fromlist=["_handler_result"])._handler_result
    bpy.ops.wm.save_as_mainfile(
        filepath=os.path.join(tempfile.mkdtemp(), "orphan_curve.blend"))
    solver.clear()

    def stale():
        return sorted(o.name for o in pc2.find_orphan_solver_caches())

    def make_curve(name, with_solve):
        data = bpy.data.curves.new(name, "CURVE")
        data.dimensions = "3D"
        spline = data.splines.new("NURBS")
        spline.points.add(3)
        for i, p in enumerate(spline.points):
            p.co = (float(i), 0.0, 0.0, 1.0)
        obj = bpy.data.objects.new(name, data)
        bpy.context.scene.collection.objects.link(obj)
        if not with_solve:
            return obj, ""
        key = pc2.object_pc2_key(obj)
        path = pc2.get_pc2_path(key)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        frames = [numpy.array([(float(i), 0.0, float(f)) for i in range(4)])
                  for f in range(3)]
        pc2.write_pc2(path, frames)
        pc2.load_curve_cache(key)
        return obj, key

    def height(obj, frame):
        bpy.context.scene.frame_set(frame - 1)
        bpy.context.scene.frame_set(frame)
        return round(obj.data.splines[0].points[0].co[2], 4)

    # D, the none cases, before anything is made.
    d_empty = stale()
    plain, _ = make_curve("Plain", False)
    bare, _ = make_curve("Bare", False)
    pc2.object_pc2_key(bare)  # a UUID and no solve
    d_plain = stale()

    obj, key = make_curve("Rod", True)
    group = solver.create_group("Rods", "ROD")
    group.add("Rod")
    path = pc2.get_pc2_path(key)
    a_before = stale()
    result["checks"]["A_grouped_curve_is_not_stale"] = {
        "ok": a_before == [], "details": {"stale": a_before}}

    played = height(obj, 3)
    solver.delete_all_groups()
    b_memory = stale()
    pc2._curve_cache.pop(key, None)
    b_file = stale()
    result["checks"]["B_deleted_group_lists_curve"] = {
        "ok": b_memory == ["Rod"] and b_file == ["Rod"] and played == 2.0,
        "details": {"memory": b_memory, "file": b_file, "played": played}}

    pc2.load_curve_cache(key)
    out = run_handler(handlers.remove_stale_caches)
    again = run_handler(handlers.remove_stale_caches)
    rest = height(obj, 3)
    result["checks"]["C_remove_stops_playback"] = {
        "ok": out["removed"] == ["Rod"] and not os.path.exists(path)
        and key not in pc2._curve_cache and rest == 0.0 and stale() == [],
        "details": {"out": out, "exists": os.path.exists(path), "rest": rest}}
    result["checks"]["D_nothing_stale_refuses"] = {
        "ok": d_empty == [] and d_plain == [] and again["removed"] == [],
        "details": {"empty": d_empty, "plain": d_plain, "again": again}}

    strands = bpy.data.hair_curves.new("Hair")
    strands.add_curves([4, 4])
    fur = bpy.data.objects.new("Hair", strands)
    bpy.context.scene.collection.objects.link(fur)
    pc2.object_pc2_key(fur)
    hair.setup_cache_modifier(fur)
    hair_group = solver.create_group("Strands", "ROD")
    hair_group.add("Hair")
    e_held = stale()
    solver.delete_all_groups()
    e_listed = stale()
    run_handler(handlers.remove_stale_caches)
    e_after = (stale(), fur.modifiers.get(pc2.MODIFIER_NAME) is None)
    result["checks"]["E_hair_curves_listed"] = {
        "ok": e_held == [] and e_listed == ["Hair"] and e_after == ([], True),
        "details": {"held": e_held, "listed": e_listed, "after": e_after}}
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
