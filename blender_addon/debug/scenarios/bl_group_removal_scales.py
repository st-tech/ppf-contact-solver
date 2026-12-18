# File: scenarios/bl_group_removal_scales.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Taking a group's objects out of a scene walks the other groups once, not once
# per object.
#
# Delete Group, Delete All Groups, the MCP tool remove_all_objects_from_group
# and Clear Local Animation each ask, for every member, whether a group of
# another scene still holds it (core.pc2.held_outside). Asked per object, each
# question walked the members of every other group, so deleting a group of
# 1500 objects beside another of 1500 blocked Blender for 0.8 s and the time
# grew with the square of the scene. Now the answer is read once
# (core.pc2.uuids_held_outside).
#
#   A. delete_group_walks_once: the groups iterated while a group of 20 and of
#      40 objects is deleted beside a group of the same size is the same
#      count, and the objects of the deleted group lose their tint while the
#      other group's keep it.
#   B. remove_all_walks_once: the same for remove_all_objects_from_group.
#   C. delete_all_walks_once: the same for Delete All Groups.
#   D. a_second_scenes_group_still_holds: an object a group of another scene
#      holds keeps its tint through Delete Group and remove_all.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: operators and handlers on stored data; no window, GL or popup.

_DRIVER_BODY = r"""
import sys
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    groups_mod = __import__(pkg + ".models.groups", fromlist=["x"])
    handlers = __import__(pkg + ".mcp.handlers.group", fromlist=["x"])
    registry = __import__(pkg + ".mcp.decorators", fromlist=["x"]).get_handler_registry()

    def clean():
        for scene in list(bpy.data.scenes):
            if scene != bpy.context.scene:
                bpy.data.scenes.remove(scene)
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob)

    def make(count, tag):
        mesh = bpy.data.meshes.new("m" + tag)
        mesh.from_pydata([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)], [], [(0, 1, 2, 3)])
        out = []
        for i in range(count):
            ob = bpy.data.objects.new("%s%03d" % (tag, i), mesh.copy())
            bpy.context.scene.collection.objects.link(ob)
            out.append(ob)
        bpy.context.view_layer.update()
        return out

    def build(count):
        if any(True for _ in groups_mod.iterate_active_object_groups(bpy.context.scene)):
            bpy.ops.object.delete_all_groups()
        clean()
        first = make(count, "a")
        second = make(count, "b")
        ga = dh.api.solver.create_group("A", "SHELL")
        gb = dh.api.solver.create_group("B", "SHELL")
        for ob in first:
            ga.add(ob.name)
        for ob in second:
            gb.add(ob.name)
        slots = [g for g in groups_mod.iterate_active_object_groups(bpy.context.scene)
                 if g.uuid == ga.uuid or g.uuid == gb.uuid]
        assert all(not white(ob) for ob in first + second), "members are tinted"
        return first, second, slots

    walked = [0]
    real_iterate = groups_mod.iterate_object_groups

    def counting(scene):
        # Only the walks the held-elsewhere question makes.
        if sys._getframe(1).f_code.co_name in ("held_outside", "uuids_held_outside"):
            walked[0] += 1
        return real_iterate(scene)

    def counted(fn):
        walked[0] = 0
        groups_mod.iterate_object_groups = counting
        try:
            fn()
        finally:
            groups_mod.iterate_object_groups = real_iterate
        return walked[0]

    def white(ob):
        return tuple(round(c, 3) for c in ob.color) == (1.0, 1.0, 1.0, 1.0)

    def kept(ob):
        # Still wearing the group's tint.
        return not white(ob)

    def slot_of(group):
        root = groups_mod.get_addon_data(bpy.context.scene)
        for i in range(32):
            g = getattr(root, "object_group_%d" % i)
            if g.active and g.uuid == group.uuid:
                return i
        raise AssertionError("no slot")

    reply_log = []

    def run(kind, count):
        first, second, slots = build(count)
        ga = slots[0]
        if kind == "delete_group":
            index = slot_of(ga)
            n = counted(lambda: bpy.ops.object.delete_group(group_index=index))
        elif kind == "remove_all":
            uid = ga.uuid
            replies = []
            n = counted(lambda: replies.append(registry["remove_all_objects_from_group"]["func"]({"group_uuid": uid})))
            reply_log.append(str(replies)[:200])
        else:
            n = counted(lambda: bpy.ops.object.delete_all_groups())
        return n, first, second

    for tag, kind in (("A", "delete_group"), ("B", "remove_all"), ("C", "delete_all")):
        small, first, second = run(kind, 20)
        large, first2, second2 = run(kind, 40)
        if kind == "delete_all":
            tint = all(white(o) for o in first2 + second2)
        else:
            tint = all(white(o) for o in first2) and all(kept(o) for o in second2)
        dh.record(tag + "_" + kind + "_walks_once", small == large and tint,
                  {"groups_walked_at_20": small, "groups_walked_at_40": large,
                   "tint_as_expected": tint, "replies": reply_log[-2:]})

    # D. A Linked Copy shares its objects: its group holds them too.
    for tag, kind in (("D1", "delete_group"), ("D2", "remove_all")):
        first, second, slots = build(6)
        other = bpy.data.scenes.new("copy")
        other_data = groups_mod.get_addon_data(other)
        # The second scene holds the first group's objects in a group of its own.
        holder = other_data.object_group_0
        holder.reset_to_defaults()
        holder.active = True
        holder.ensure_uuid()
        ga = slots[0]
        for member in ga.assigned_objects:
            item = holder.assigned_objects.add()
            item.name = member.name
            item.uuid = member.uuid
        if kind == "delete_group":
            bpy.ops.object.delete_group(group_index=slot_of(ga))
        else:
            registry["remove_all_objects_from_group"]["func"]({"group_uuid": ga.uuid})
        held = all(kept(o) for o in first)
        dh.record(tag + "_" + kind + "_second_scene_holds", held,
                  {"tints_kept": [tuple(round(c, 2) for c in o.color) for o in first[:2]]})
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
