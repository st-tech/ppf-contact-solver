# File: scenarios/bl_pin_curve_points_read_once.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A pin over the control points of a curve reads them in one walk of its
# splines, however many points it holds.
#
# Each point of a pin was looked up by its flat index, which walked the splines
# from the first point to the one asked for: a pin over a curve's points grew
# with the square of their count, in every pin operation that reads the pinned
# positions (Spin and Scale about the centroid, Spin about the point furthest
# along a direction, Torque).
#
# The scene holds a rod curve of three splines (a Bezier and two poly) and
# three pins over all its points, one for each of those reads.
#
# Subtests:
#   A. points_read_in_one_walk_per_read: the encode of the pins looks points up
#      a handful of times, not once per point and read.
#   B. same_centers: the centroid a Spin and a Scale carry, and the point the
#      furthest-along Spin turns about, are the ones worked out by hand from
#      the curve's points.
#   C. refuses_an_index_off_the_curve: a point index past the last point is an
#      error, as it was.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    dh = DriverHelpers(pkg, result)
    pin_mod = __import__(pkg + ".core.encoder.pin", fromlist=["_get_point_cos"])
    mutation_mod = __import__(pkg + ".core.mutation", fromlist=["_raw_create_pin"])

    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    data = bpy.data.curves.new(name="Rod", type="CURVE")
    data.dimensions = "3D"
    spline = data.splines.new(type="BEZIER")
    spline.bezier_points.add(11)
    for i, p in enumerate(spline.bezier_points):
        p.co = (0.1 * i, 0.02 * (i % 3), 0.0)
        p.handle_left = (0.1 * i - 0.03, 0.0, 0.0)
        p.handle_right = (0.1 * i + 0.03, 0.0, 0.0)
    poly = data.splines.new(type="POLY")
    poly.points.add(9)
    for i, p in enumerate(poly.points):
        p.co = (0.1 * i, 0.5, 0.01 * i * i, 1.0)
    nurbs = data.splines.new(type="POLY")
    nurbs.points.add(7)
    for i, p in enumerate(nurbs.points):
        p.co = (0.1 * i, -0.5, 0.03 * i, 1.0)
    obj = bpy.data.objects.new("RodObj", data)
    bpy.context.collection.objects.link(obj)
    obj.location = (0.3, 0.2, 1.0)
    count = 12 + 10 + 8
    obj["_pin_Hold"] = json.dumps(list(range(count)))
    dh.save_blend(PROBE_DIR, "pin_curve_points.blend")
    root = dh.configure_state(project_name="pin_curve_points", frame_count=6)
    rod = dh.api.solver.create_group("Rod", "ROD")
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.add_objects_to_group(group_index=0)
    group = next(iter(dh.groups.iterate_active_object_groups(bpy.context.scene)))
    mutation_mod._raw_create_pin(rod._uuid, obj.name, "Hold")
    pin = group.pin_vertex_groups[0]

    def add(op_type, **props):
        op = pin.operations.add()
        op.op_type = op_type
        for key, value in props.items():
            setattr(op, key, value)
        return op

    add("SPIN", spin_center_mode="CENTROID", frame_start=1, frame_end=5)
    add("SCALE", frame_start=1, frame_end=5)
    add("SPIN", spin_center_mode="MAX_TOWARDS", spin_center_direction=(1.0, 0.0, 0.0),
        frame_start=1, frame_end=5)

    lookups = []
    real_one = pin_mod._get_point_co
    real_walk = getattr(pin_mod, "_curve_point_cos", None)

    def counting_one(o, idx):
        lookups.append(1)
        return real_one(o, idx)

    pin_mod._get_point_co = counting_one
    if real_walk is not None:
        def counting_walk(o):
            lookups.append(1)
            return real_walk(o)
        pin_mod._curve_point_cos = counting_walk
    try:
        config = pin_mod._encode_pin_config(bpy.context, [group], root.state)
    finally:
        pin_mod._get_point_co = real_one
        if real_walk is not None:
            pin_mod._curve_point_cos = real_walk
    dh.record("A_points_read_in_one_walk_per_read", len(lookups) <= 6,
              {"lookups": len(lookups), "points": count})

    # B. The centers, from the curve's own points.
    uuid = next(iter(config))
    ops = config[uuid][0]["operations"]
    cos = [np.array(p.co[:3]) for p in spline.bezier_points]
    cos += [np.array(p.co[:3]) for p in poly.points]
    cos += [np.array(p.co[:3]) for p in nurbs.points]
    rot = np.array(pin_mod._solver_rot_matrix(obj))[:3, :3]
    mapped = [rot @ c for c in cos]
    centroid = np.mean(mapped, axis=0)
    spin_centroid = [o for o in ops if o["type"] == "spin" and o.get("center_mode") == "centroid"]
    spin_far = [o for o in ops if o["type"] == "spin" and o.get("center_mode") == "absolute"]
    got = np.array(spin_centroid[0]["center"]) if spin_centroid else None
    world = np.array(obj.matrix_world)[:3, :3]
    along = [(world @ c)[0] for c in cos]
    best = max(along)
    near = [i for i, a in enumerate(along) if a > best - 1e-6]
    far_center = np.mean([rot @ cos[i] for i in near], axis=0)
    got_far = np.array(spin_far[0]["center"]) if spin_far else None
    dh.record(
        "B_same_centers",
        got is not None and got_far is not None
        and np.allclose(got, centroid, atol=1e-9)
        and np.allclose(got_far, far_center, atol=1e-9)
        and len([o for o in ops if o["type"] == "scale"]) == 1,
        {"centroid": None if got is None else got.tolist(), "want": centroid.tolist(),
         "far": None if got_far is None else got_far.tolist(), "want_far": far_center.tolist()},
    )

    # C. An index off the curve.
    try:
        pin_mod._get_point_co(obj, count)
        refused = False
    except IndexError:
        refused = True
    dh.record("C_refuses_an_index_off_the_curve", refused, {})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
