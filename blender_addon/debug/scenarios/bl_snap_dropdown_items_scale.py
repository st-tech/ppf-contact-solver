# File: scenarios/bl_snap_dropdown_items_scale.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Snap and Merge dropdowns list the scene's objects without translating
# their tooltips once per object.
#
# Every read of snap_object_a or snap_object_b (a button's poll, the panel's
# draw, the snap itself) builds the whole item list, and each item's tooltip
# was two translations of its template: 11 ms for 1500 objects on every read.
# The templates are translated once per list now.
#
#   A. translations_do_not_grow_with_objects: the tooltip translations made for
#      20 and for 40 objects are the same count.
#   B. items_are_the_same: the list equals the one each object's own tooltip
#      makes (a name with braces and a rod's curve included), in order.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# headless-ok: reads stored data; no window, GL or popup.

_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    state_mod = __import__(pkg + ".ui.state", fromlist=["x"])
    text = __import__(pkg + ".i18n.text", fromlist=["x"])
    registry = __import__(pkg + ".core.uuid_registry", fromlist=["x"])

    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob)
    shell = dh.api.solver.create_group("S", "SHELL")
    rod = dh.api.solver.create_group("R", "ROD")

    def make(count):
        out = []
        for i in range(count):
            me = bpy.data.meshes.new("m%d" % i)
            me.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0)], [], [(0, 1, 2)])
            ob = bpy.data.objects.new("{brace}%d" % i if i == 0 else "o%03d" % i, me)
            bpy.context.scene.collection.objects.link(ob)
            out.append(ob)
        bpy.context.view_layer.update()
        return out

    first = make(40)
    for ob in first[:20]:
        shell.add(ob.name)
    crv = bpy.data.curves.new("c", "CURVE")
    spline = crv.splines.new("POLY")
    spline.points.add(2)
    curve_ob = bpy.data.objects.new("rodcurve", crv)
    bpy.context.scene.collection.objects.link(curve_ob)
    bpy.context.view_layer.update()
    rod.add(curve_ob.name)
    for ob in first[20:]:
        registry.get_or_create_object_uuid(ob)
    registry.get_or_create_object_uuid(curve_ob)

    made = [0]
    real_tip = text.tip_

    def counting_tip(msgid):
        made[0] += 1
        return real_tip(msgid)

    def count_tips():
        state_mod.tip_ = counting_tip
        made[0] = 0
        try:
            items = state_mod.get_snap_objects(None, bpy.context)
        finally:
            state_mod.tip_ = real_tip
        return made[0], items

    n40, items40 = count_tips()
    for ob in first[20:]:
        bpy.data.objects.remove(ob)
    n20, items20 = count_tips()
    dh.record("A_translations_do_not_grow_with_objects",
              n20 == n40 and len(items40) > len(items20),
              {"tips_at_20": n20, "tips_at_40": n40,
               "items_at_20": len(items20), "items_at_40": len(items40)})

    # B. Each object's own tooltip, as it was made before.
    expected = [("NONE", text.iface_("None"), text.tip_("No object selected"))]
    rod_uuids = {a.uuid for g in __import__(pkg + ".models.groups", fromlist=["x"]).iterate_active_object_groups(bpy.context.scene)
                 if g.object_type == "ROD" for a in g.assigned_objects if a.uuid}
    for obj in bpy.data.objects:
        uid = registry.get_object_uuid(obj)
        if not uid:
            continue
        if obj.type == "MESH":
            expected.append((uid, obj.name, text.tip_("Mesh object: {name}").format(name=obj.name)))
        elif obj.type == "CURVE" and uid in rod_uuids:
            expected.append((uid, obj.name, text.tip_("Curve object: {name}").format(name=obj.name)))
    got = state_mod.get_snap_objects(None, bpy.context)
    kinds = {t[1] for t in got}
    dh.record("B_items_are_the_same",
              [tuple(map(str, t)) for t in got] == [tuple(map(str, t)) for t in expected]
              and "rodcurve" in kinds and any("{brace}" in t[1] for t in got),
              {"got": [list(map(str, t)) for t in got[:3]], "n": len(got), "expected_n": len(expected)})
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
