# File: scenarios/bl_object_index_block_memo.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A panel draw and an MCP status read are one ``object_index`` block, inside
# which no object is edited, and they ask the same two questions many times:
# the Snap dropdown's listing (a dozen reads, each walking every object to build
# its key) and the Re-capture All poll (every operator's poll, twice in the
# status read). Each is now answered once per block.
#
#   A. snap_key_walk_once: ten reads of the listing inside a block read each
#      object's UUID as often as one read does; outside a block they grow
#      with the reads.
#   B. snap_items_equal_inside_and_outside: a block hands back the list a fresh
#      build gives, and a rename, a new object or a changed UUID between two
#      blocks shows in the second.
#   C. capture_poll_walk_once: the Re-capture All poll walks the objects once
#      per block however often it is asked, and every time outside one.
#   D. capture_poll_follows_edits: the answer is the same inside and outside a
#      block, and follows a deforming modifier added and removed between blocks.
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
    state_mod = __import__(pkg + ".ui.state", fromlist=["get_snap_objects"])
    uuid_mod = __import__(pkg + ".core.uuid_registry", fromlist=["get_object_uuid"])
    sdo = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)

    def make(name):
        bpy.ops.mesh.primitive_cube_add()
        ob = bpy.context.active_object
        ob.name = name
        uuid_mod.get_or_create_object_uuid(ob)
        return ob

    def shown():
        return [(i[0], i[1], str(i[2])) for i in
                state_mod.get_snap_objects(None, bpy.context)]

    def fresh():
        state_mod._snap_items_cache.clear()
        return shown()

    calls = [0]
    real_uuid = uuid_mod.get_object_uuid

    def counting_uuid(*a, **k):
        calls[0] += 1
        return real_uuid(*a, **k)

    def uuid_reads(n_objects, n_reads, block):
        for ob in list(bpy.data.objects):
            bpy.data.objects.remove(ob, do_unlink=True)
        for i in range(n_objects):
            make("Blk%d" % i)
        state_mod._snap_items_cache.clear()
        state_mod.get_snap_objects(None, bpy.context)
        uuid_mod.get_object_uuid = counting_uuid
        try:
            calls[0] = 0
            if block:
                with uuid_mod.object_index():
                    for _ in range(n_reads):
                        state_mod.get_snap_objects(None, bpy.context)
            else:
                for _ in range(n_reads):
                    state_mod.get_snap_objects(None, bpy.context)
            return calls[0]
        finally:
            uuid_mod.get_object_uuid = real_uuid

    in_1, in_10 = uuid_reads(6, 1, True), uuid_reads(6, 10, True)
    out_1, out_10 = uuid_reads(6, 1, False), uuid_reads(6, 10, False)
    in_big = uuid_reads(12, 10, True)
    record("A_snap_key_walk_once",
           in_10 == in_1 and out_10 == 10 * out_1 and in_big == 2 * in_1,
           {"in_1": in_1, "in_10": in_10, "out_1": out_1, "out_10": out_10,
            "in_12_objects": in_big})

    inside = fresh()
    with uuid_mod.object_index():
        a = shown()
        b = shown()
    record("B_snap_items_equal_inside_and_outside",
           a == b == inside and len(inside) == 13, {"n": len(inside)})
    ok = {}
    ob = bpy.data.objects["Blk0"]
    ob.name = "Blk0x"
    with uuid_mod.object_index():
        ok["rename"] = any(i[1] == "Blk0x" for i in shown())
    extra = make("Extra")
    with uuid_mod.object_index():
        ok["add"] = any(i[1] == "Extra" for i in shown())
    extra["_solver_uuid"] = "changed-uuid"
    with uuid_mod.object_index():
        ok["uuid"] = "changed-uuid" in [i[0] for i in shown()]
    bpy.data.objects.remove(extra, do_unlink=True)
    with uuid_mod.object_index():
        ok["remove"] = all(i[1] != "Extra" for i in shown())
        ok["equal_fresh"] = shown() == fresh()
    record("B2_snap_items_follow_edits_between_blocks", all(ok.values()), ok)

    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)
    group = api.create_group("CapStatic", "STATIC")
    statics = []
    for i in range(5):
        ob = make("Cap%d" % i)
        group.add(ob.name)
        statics.append(ob)
    walks = [0]
    real_needs = sdo.object_needs_deformation_capture

    def counting_needs(*a, **k):
        walks[0] += 1
        return real_needs(*a, **k)

    def asks(n, block):
        sdo.object_needs_deformation_capture = counting_needs
        try:
            walks[0] = 0
            answers = []
            if block:
                with uuid_mod.object_index():
                    for _ in range(n):
                        answers.append(sdo.scene_has_capturable_static(bpy.context))
            else:
                for _ in range(n):
                    answers.append(sdo.scene_has_capturable_static(bpy.context))
            return walks[0], answers
        finally:
            sdo.object_needs_deformation_capture = real_needs

    in_w1, _ = asks(1, True)
    in_w5, _ = asks(5, True)
    out_w1, _ = asks(1, False)
    out_w5, _ = asks(5, False)
    record("C_capture_poll_walk_once",
           in_w5 == in_w1 and out_w5 == 5 * out_w1 and out_w1 > 0,
           {"in_1": in_w1, "in_5": in_w5, "out_1": out_w1, "out_5": out_w5})

    def answer(block):
        return asks(1, block)[1][0]

    before = (answer(True), answer(False))
    mod = statics[2].modifiers.new("Bend", "SIMPLE_DEFORM")
    deforming = (answer(True), answer(False))
    statics[2].modifiers.remove(mod)
    after = (answer(True), answer(False))
    record("D_capture_poll_follows_edits",
           before == (False, False) and deforming == (True, True)
           and after == (False, False),
           {"before": before, "deforming": deforming, "after": after})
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
