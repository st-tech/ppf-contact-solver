# File: scenarios/bl_group_resets_scale.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Resetting a group, and drawing the Mesh Repair panel, do not search the file
# once per object.
#
# Delete Group, Delete All Groups and Duplicate Group blocked Blender for 0.3 s
# to 5 s with 3000 objects in a group, and the time grew with the square of the
# group (Delete All Groups: 0.9 s at 1500 objects, 14.8 s at 6000):
#   - each member was looked up by UUID, and a lookup outside an
#     ``object_index`` block scans the file, a full scan when the record names
#     an object since deleted;
#   - ``reset_to_defaults`` asked Blender for the group's ``path_from_id``,
#     which searches every collection of the add-on's state (200 ms with 3000
#     objects);
#   - each property the reset wrote applied the overlays again, a walk of
#     every object (nine of them, 14 ms each with 6000 objects).
# The Mesh Repair panel's draw ran outside an ``object_index`` block too, so its
# boxes resolved every grouped object with a scan (52 ms a redraw with 1500
# grouped objects), and walked the volumetric groups twice.
#
#   A. panel_draw_looks_objects_up_in_one_index: drawing the Mesh Repair panel
#      makes no lookup by UUID outside an index block, and resolves each
#      volumetric object once, whatever the group size.
#   B. group_removal_looks_objects_up_in_one_index: Delete Group and Delete All
#      Groups make no lookup outside an index block, records of deleted objects
#      included, and the members lose their tint as before.
#   C. a_reset_applies_the_overlays_once: Duplicate Group, Delete Group and Delete
#      All Groups apply the overlays once, at their end (9, 6 and 11 times
#      before), the same at 20 and at 40 objects, and a block that raises still
#      leaves the batch closed.
#   D. data_paths_are_blenders: the path built from the slot is what
#      path_from_id answers, for every active slot and for the state.
#
# Pure UI scenario: no server, no solver, no transfer. The operators run in one
# call, so there is no event loop to keep turning.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: operators on stored data, and a panel draw on a stand-in layout;
# no window, GL or popup.

_DRIVER_BODY = r"""
import sys
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    uuids = __import__(pkg + ".core.uuid_registry", fromlist=["x"])
    overlay = __import__(pkg + ".ui.dynamics.overlay", fromlist=["x"])
    panels = __import__(pkg + ".ui.dynamics.panels", fromlist=["x"])
    scene = bpy.context.scene

    def clean():
        if any(True for _ in groups_mod.iterate_active_object_groups(scene)):
            bpy.ops.object.delete_all_groups()
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)

    def make(count, tag):
        out = []
        for i in range(count):
            me = bpy.data.meshes.new("%s%03d" % (tag, i))
            me.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
            ob = bpy.data.objects.new("%s%03d" % (tag, i), me)
            scene.collection.objects.link(ob)
            out.append(ob)
        bpy.context.view_layer.update()
        return out

    def build(count, missing=5):
        clean()
        shell = dh.api.solver.create_group("S", "SHELL")
        solid = dh.api.solver.create_group("V", "SOLID")
        shells = make(count, "s")
        solids = make(count, "v")
        for ob in shells:
            shell.add(ob.name)
        for ob in solids:
            solid.add(ob.name)
        # Records of objects since deleted stay in the group, as "(Missing)".
        for ob in shells[:missing] + solids[:missing]:
            bpy.data.objects.remove(ob)
        bpy.context.view_layer.update()
        return shells[missing:], solids[missing:]

    def white(ob):
        return tuple(round(c, 3) for c in ob.color) == (1.0, 1.0, 1.0, 1.0)

    # Lookups by UUID made while no index block is open.
    outside = [0]
    inside = [0]
    real_get = uuids.get_object_by_uuid

    def counting_get(uid):
        if uuids._index.depth:
            inside[0] += 1
        else:
            outside[0] += 1
        return real_get(uid)

    def counted(fn):
        outside[0] = inside[0] = 0
        uuids.get_object_by_uuid = counting_get
        try:
            fn()
        finally:
            uuids.get_object_by_uuid = real_get
        return outside[0], inside[0]

    class Stand:
        # A layout that takes every call and attribute the panels use.
        def __getattr__(self, name):
            return self

        def __call__(self, *args, **kwargs):
            return self

    class Panel:
        layout = Stand()

    # ----- A -----
    rows = []
    for count in (20, 40):
        shells, solids = build(count)
        out, inn = counted(lambda: panels.UTILITY_PT_UtilityTools.draw(Panel(), bpy.context))
        rows.append({"objects": count, "outside": out, "inside": inn})
    # Each volumetric object is resolved once (the count walks the groups once),
    # and each shell object once; a record of a deleted object included.
    dh.record("A_panel_draw_looks_objects_up_in_one_index",
              all(row["outside"] == 0 for row in rows)
              and rows[1]["inside"] - rows[0]["inside"] == 2 * 20,
              {"rows": rows})

    # ----- B -----
    shells, solids = build(20)
    groups = list(groups_mod.iterate_active_object_groups(scene))
    root = groups_mod.get_addon_data(scene)
    slots = [i for i in range(32) if getattr(root, "object_group_%d" % i).active]
    out_one, _ = counted(lambda: bpy.ops.object.delete_group("EXEC_DEFAULT", group_index=slots[0]))
    one_white = all(white(ob) for ob in shells)
    one_kept = all(not white(ob) for ob in solids)
    out_all, _ = counted(lambda: bpy.ops.object.delete_all_groups("EXEC_DEFAULT"))
    all_white = all(white(ob) for ob in solids)
    none_active = not any(True for _ in groups_mod.iterate_active_object_groups(scene))
    dh.record("B_group_removal_looks_objects_up_in_one_index",
              out_one == 0 and out_all == 0 and one_white and one_kept and all_white and none_active,
              {"outside_delete_group": out_one, "outside_delete_all": out_all,
               "first_group_white": one_white, "second_group_tinted": one_kept,
               "all_white": all_white, "none_active": none_active})

    # ----- C -----
    applied = [0]
    real_invalidate = groups_mod.invalidate_overlays

    def counting_invalidate():
        # Only the applications of the overlays: apply_object_overlays ends
        # with the call.
        if sys._getframe(1).f_code.co_name == "apply_object_overlays":
            applied[0] += 1
        return real_invalidate()

    def overlays_applied(fn):
        applied[0] = 0
        groups_mod.invalidate_overlays = counting_invalidate
        try:
            fn()
        finally:
            groups_mod.invalidate_overlays = real_invalidate
        return applied[0]

    seen = {}
    for count in (20, 40):
        build(count)
        root = groups_mod.get_addon_data(scene)
        slot = [i for i in range(32) if getattr(root, "object_group_%d" % i).active][0]
        seen[count] = {
            "duplicate": overlays_applied(lambda: bpy.ops.object.duplicate_group("EXEC_DEFAULT", group_index=slot)),
            "delete": overlays_applied(lambda: bpy.ops.object.delete_group("EXEC_DEFAULT", group_index=slot)),
            "delete_all": overlays_applied(lambda: bpy.ops.object.delete_all_groups("EXEC_DEFAULT")),
        }
    try:
        with overlay.batched_overlays():
            overlay.apply_object_overlays()
            raise RuntimeError("inside a batch")
    except RuntimeError:
        pass
    closed = list(overlay._batch) == [0, False]
    dh.record("C_a_reset_applies_the_overlays_once",
              seen[20] == seen[40]
              and seen[20] == {"duplicate": 1, "delete": 1, "delete_all": 1} and closed,
              {"applied": seen, "closed_after_raise": closed})

    # ----- D -----
    build(3)
    root = groups_mod.get_addon_data(scene)
    paths = []
    for i in range(32):
        group = getattr(root, "object_group_%d" % i)
        if group.active:
            paths.append((groups_mod.group_data_path(group), group.path_from_id()))
    state_pair = (groups_mod.state_data_path(), root.state.path_from_id())
    dh.record("D_data_paths_are_blenders",
              len(paths) == 2 and all(a == b for a, b in paths) and state_pair[0] == state_pair[1]
              and paths[0][0] != paths[1][0],
              {"paths": paths, "state": state_pair})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
