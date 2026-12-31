# File: scenarios/bl_pin_torque_curve_hint.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The vertex that orients a TORQUE pin on a curve rod. A torque turns about a
# principal axis of the pinned points, and the point furthest along it picks
# the axis's sign. The solver reads that hint as a vertex of the sampled rod,
# but the encoder wrote the control point's index. The two differ wherever a
# rod is not one vertex per control point (a NURBS spline of order 3 has its
# control point 6 at rod vertex 9), so the sign came from another point of the
# curve and the torque could turn the rod the wrong way.
#
#   A. hints_are_rod_vertices -- both ends of the pinned line are named by
#      their rod vertex: one by the plain op, the other by its Flip.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import json
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    pin_mod = __import__(pkg + ".core.encoder.pin", fromlist=["_encode_pin_config"])
    mutation_mod = __import__(pkg + ".core.mutation", fromlist=["_raw_create_pin"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    data = bpy.data.curves.new(name="Rod", type="CURVE")
    data.dimensions = "3D"
    spline = data.splines.new(type="NURBS")
    spline.points.add(6)
    for i, p in enumerate(spline.points):
        p.co = (0.1 * i, 0.0, 0.0, 1.0)
    spline.order_u = 3
    obj = bpy.data.objects.new("RodObj", data)
    bpy.context.collection.objects.link(obj)
    obj.location = (0.0, 0.0, 1.0)
    # The arc ends, which are the control points that are rod vertices.
    obj["_pin_Hold"] = json.dumps([0, 2, 4, 6])
    dh.save_blend(PROBE_DIR, "pin_torque_curve_hint.blend")
    root = dh.configure_state(project_name="pin_torque_curve_hint", frame_count=6)
    rod = dh.api.solver.create_group("Rod", "ROD")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.add_objects_to_group(group_index=0)
    group = next(iter(dh.groups.iterate_active_object_groups(bpy.context.scene)))
    mutation_mod._raw_create_pin(rod._uuid, obj.name, "Hold")
    pin = group.pin_vertex_groups[0]
    for flip in (False, True):
        op = pin.operations.add()
        op.op_type = "TORQUE"
        op.torque_axis_component = "PC1"
        op.torque_magnitude = 1.0
        op.torque_flip = flip
        op.frame_start = 1
        op.frame_end = 5

    config = pin_mod._encode_pin_config(bpy.context, [group], root.state)
    entry = next(iter(config.values()))
    keys = sorted(entry)
    hints = [o["hint_vertex"] for o in entry[keys[0]]["operations"]]
    # Control points 0, 2, 4, 6 are rod vertices 0, 3, 6, 9.
    dh.record("A_hints_are_rod_vertices",
              keys == [0, 3, 6, 9] and sorted(hints) == [0, 9],
              {"pinned_rod_vertices": keys, "hints": hints})
except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
