# File: scenarios/bl_snap_poll_one_walk.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Snap button's poll reads the two object pulldowns three times, and each
# read lists every object of the file. Blender polls the button several times
# a press, so the reads of one poll share one walk of the objects.
#
#   A. one_walk_a_poll: one poll reads each object's UUID a small constant
#      number of times, however many objects there are.
#   B. the_poll_answers_as_before: enabled for two different objects, greyed
#      for none, the same one twice and a removed one, and a rename or a new
#      object between two polls is seen.
#   C. the_press_still_snaps: the operator snaps the chosen pair.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import importlib, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    api = importlib.import_module(pkg + ".ops.api").solver
    groups_mod = importlib.import_module(pkg + ".models.groups")
    uuids = importlib.import_module(pkg + ".core.uuid_registry")

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)

    def quad(name, x):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x, 0, 0), (x + 1, 0, 0), (x + 1, 1, 0), (x, 1, 0)],
                         [], [(0, 1, 2, 3)])
        ob = bpy.data.objects.new(name, mesh)
        bpy.context.scene.collection.objects.link(ob)
        uuids.get_or_create_object_uuid(ob)
        return ob

    sheets = [quad("Sheet%d" % i, i * 2.0) for i in range(12)]
    group = api.create_group("Cloth", "SHELL")
    group.add(sheets[0].name, sheets[1].name)
    bpy.context.view_layer.update()
    state = groups_mod.get_addon_data(bpy.context.scene).state
    a, b = (uuids.get_object_uuid(o) for o in sheets[:2])
    poll = bpy.ops.object.snap_to_vertices.poll

    reads = [0]
    real = uuids.get_object_uuid

    def counted(obj):
        reads[0] += 1
        return real(obj)

    state.snap_object_a, state.snap_object_b = a, b
    bpy.context.view_layer.update()
    uuids.get_object_uuid = counted
    try:
        walks = []
        for extra in (0, 30):
            for i in range(extra):
                quad("Extra%d" % i, 40.0 + i)
            reads[0] = 0
            enabled = poll()
            walks.append({"objects": len(bpy.data.objects),
                          "uuid_reads": reads[0], "enabled": enabled})
    finally:
        uuids.get_object_uuid = real
    # One walk builds the key, and a listing that changed walks once more.
    check("A_one_walk_a_poll",
          all(w["enabled"] and w["uuid_reads"] <= 2 * w["objects"]
              for w in walks),
          walks)

    answers = {"pair": poll()}
    state.snap_object_b = a
    answers["same"] = poll()
    state.snap_object_b = "NONE"
    answers["none"] = poll()
    state.snap_object_b = b
    sheets[1].name = "Renamed"
    answers["renamed"] = poll()
    late = quad("Late", 100.0)
    state.snap_object_b = uuids.get_object_uuid(late)
    answers["new_object"] = poll()
    bpy.data.objects.remove(late)
    answers["removed"] = poll()
    check("B_the_poll_answers_as_before",
          answers == {"pair": True, "same": False, "none": False,
                      "renamed": True, "new_object": True, "removed": False},
          answers)

    state.snap_object_b = b
    before = len(state.merge_pairs)
    bpy.ops.object.snap_to_vertices("EXEC_DEFAULT")
    pairs = [(p.object_a_uuid, p.object_b_uuid) for p in state.merge_pairs]
    check("C_the_press_still_snaps",
          before == 0 and pairs in ([(a, b)], [(b, a)]),
          {"before": before, "pairs": len(pairs)})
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
