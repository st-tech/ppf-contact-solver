# File: scenarios/bl_whole_file_work_is_bounded.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Work over every object of a scene walks the file a fixed number of times, and
# in a sliced run ends a slice after each object. Counted, not timed:
#
#   A. uuids_from_one_walk: a script in a background Blender asks for the UUID of
#      each object of a file just opened. Each question walked the file (1.7 s
#      with 2000 objects). Two objects with one UUID still part.
#   B. start_check_stops_after_each_object: Check Start Pose read the contact
#      lengths and the short edges of all objects in one call (340 ms), and
#      looked each object up by its own walk.
#   C. parameters_stop_after_each_object: so did the encode of the parameters.
#   D. clear_lists_the_objects_once: solver.clear() resets the two pickers of an
#      object, which listed every object at each read and write of one.
#   E. no_turned_edges_no_sort: the turned edges of a cloth that has none were
#      still grouped by numpy, 45 us an object.
#   F. keys_are_written_by_path: a key of a scene setting or of a material slider
#      is written through the scene. Asked of the setting's owner, Blender
#      searches every assigned object for its path, 25 ms a search with 2000
#      objects: 200 keys took 21 s to write and 5 s to remove. The keys left are
#      those the owner's own call makes.
#
# No event loop, server or solver, so it runs headless as well.

from __future__ import annotations

from . import _driver_lib as dl
from . import _fetch_stub_lib as stub_lib
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    uuids = imp(".core.uuid_registry")
    params = imp(".core.encoder.params")
    start_check = imp(".core.start_check")
    start_gap = imp(".core.start_gap")
    stepped = imp(".core.stepped")
    utils = imp(".core.utils")
    keys = imp(".mcp.handlers.material_keyframes")
    dyn = imp(".mcp.handlers.dyn_params")

    COUNT = 8
    cloth, objs = pinned_cloth_objects(dh, COUNT)
    cloth.param.friction = 0.2
    cloth.param.contact_offset_rat = 0.001
    dh.configure_state(project_name="bounded", frame_count=3).state.disable_contact = False
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    state = dh.groups.get_addon_data(scene).state
    group = next(dh.groups.iterate_active_object_groups(scene))

    class Counted:
        # A stand-in for bpy, its data or its objects that counts the walks.
        def __init__(self, real, walks, **replaced):
            self.__dict__.update(replaced)
            self.__dict__.update(_real=real, _walks=walks)

        def __getattr__(self, name):
            return getattr(self._real, name)

        def __iter__(self):
            self._walks[0] += 1
            return iter(self._real)

        def __len__(self):
            return len(self._real)

    def walks_of(fn):
        walks = [0]
        objects = Counted(bpy.data.objects, walks)
        uuids.bpy = Counted(bpy, walks, data=Counted(bpy.data, walks, objects=objects))
        try:
            return fn(), walks[0]
        finally:
            uuids.bpy = bpy

    def lookups_of(fn):
        # The lookups by UUID made outside the one walk.
        real, scans = uuids.get_object_by_uuid, [0]

        def counting(uid):
            scans[0] += not uuids._index.depth
            return real(uid)

        uuids.get_object_by_uuid = counting
        try:
            return fn(), scans[0]
        finally:
            uuids.get_object_by_uuid = real

    def most_per_step(steps, *watched):
        # The most calls of each watched (module, name) in one step of *steps*.
        calls = {name: 0 for _, name in watched}
        most, total = dict(calls), dict(calls)
        real = {name: getattr(module, name) for module, name in watched}

        def counting(name):
            def call(*args, **kwargs):
                calls[name] += 1
                return real[name](*args, **kwargs)
            return call

        for module, name in watched:
            setattr(module, name, counting(name))
        try:
            going = True
            while going:
                calls.update(dict.fromkeys(calls, 0))
                try:
                    next(steps)
                except StopIteration:
                    going = False
                for name, n in calls.items():
                    most[name], total[name] = max(most[name], n), total[name] + n
        finally:
            for module, name in watched:
                setattr(module, name, real[name])
        return most, total

    # ----- A -----
    want = [o[uuids._OBJ_UUID_KEY] for o in objs]
    uuids._cache.clear()
    got, walks = walks_of(lambda: [uuids.get_or_create_object_uuid(o) for o in objs])
    twin = objs[0].copy()
    scene.collection.objects.link(twin)
    uuids._cache.clear()
    apart = {uuids.get_or_create_object_uuid(o) for o in (objs[1], objs[0], twin)}
    kept = objs[0][uuids._OBJ_UUID_KEY] == want[0]
    bpy.data.objects.remove(twin)
    dh.record("A_uuids_from_one_walk",
              got == want and walks == 1 and len(apart) == 3 and kept,
              {"walks": walks, "apart": len(apart), "kept": kept})

    # ----- B -----
    bpy.context.view_layer.update()
    sliced = stepped.sliced
    stepped.sliced = lambda inner, context, seconds=0.0: sliced(inner, context, 0.0)
    (most, total), scans = lookups_of(lambda: most_per_step(
        start_check.check_start_pose_steps(bpy.context),
        (params, "object_contact_lengths"), (start_gap, "unique_pairs")))
    dh.record("B_start_check_stops_after_each_object",
              all(n == 1 for n in most.values())
              and all(n >= COUNT for n in total.values()) and scans < COUNT,
              {"most": most, "total": total, "lookups": scans})

    # ----- C -----
    with utils.vertex_group_reads():
        most, total = most_per_step(
            params._param_dict_steps(bpy.context), (params, "object_contact_lengths"))
    dh.record("C_parameters_stop_after_each_object",
              most["object_contact_lengths"] == 1
              and total["object_contact_lengths"] >= COUNT,
              {"most": most, "total": total})

    # ----- E -----
    turn = imp(".mesh_ops.turn_edge_ops")
    numpy = turn.np
    grouped = [0]

    class Numpy:
        def __getattr__(self, name):
            grouped[0] += name == "unique"
            return getattr(numpy, name)

    turn.np = Numpy()
    try:
        strips = [turn.solve_strips(o) for o in objs]
    finally:
        turn.np = numpy
    dh.record("E_no_turned_edges_no_sort", grouped[0] == 0 and strips == [[]] * COUNT,
              {"grouped": grouped[0], "strips": strips})

    # ----- F -----
    class Owner:
        # A group or the state, whose own path is not to be searched for.
        searches = []

        def __init__(self, real):
            self.__dict__["_real"] = real

        def __getattr__(self, name):
            if name in ("path_from_id", "keyframe_insert", "keyframe_delete"):
                Owner.searches.append(name)
            return getattr(self._real, name)

        def __setattr__(self, name, value):
            setattr(self._real, name, value)

    def curves():
        return sorted(
            [c.data_path, c.array_index, c.group.name if c.group else None,
             [[*p.co, *p.handle_left, *p.handle_right, p.interpolation]
              for p in c.keyframe_points]]
            for c in utils.get_id_fcurves(scene))

    differs, left = [], []
    for owner, name, values in ((state, "gravity_3d", ((0, 0, -9), (0, 1, -3), (1, 0, 2))),
                                (state, "air_density", (0.001, 0.002, 0.004)),
                                (group, "friction", (0.1, 0.5, 0.3))):
        for frame, value in zip((1, 5, 12), values):
            keys._insert_key(Owner(owner), name, value, frame)
        keys._set_key_interpolation(Owner(owner), name, 5, "CONSTANT")
        keys._delete_keys(Owner(owner), name, [12])
        ours = curves()
        for frame in (1, 5):
            owner.keyframe_delete(data_path=name, frame=frame)
        left += curves()
        for frame, value in zip((1, 5, 12), values):
            setattr(owner, name, value)
            owner.keyframe_insert(data_path=name, frame=frame)
        path = owner.path_from_id(name)
        for curve in utils.get_id_fcurves(scene):
            for point in curve.keyframe_points:
                if curve.data_path == path and point.co[0] == 5:
                    point.interpolation = "CONSTANT"
            curve.update()
        owner.keyframe_delete(data_path=name, frame=12)
        if ours != curves() or not ours:
            differs.append([name, ours, curves()])
        keys._delete_keys(owner, name, [1, 5])
    dh.record("F_keys_are_written_by_path",
              not Owner.searches and not differs and not left,
              {"searches": Owner.searches, "differs": differs[:1], "left": left})

    # ----- D: last, as it empties the scene's settings -----
    built = [0]
    real_listed = utils.drawn_only_refusal

    def listed(obj):
        built[0] += 1
        return real_listed(obj)

    utils.drawn_only_refusal = listed
    try:
        _, scans = lookups_of(dh.api.solver.clear)
    finally:
        utils.drawn_only_refusal = real_listed
    lists = built[0] / len(bpy.data.objects)
    dh.record("D_clear_lists_the_objects_once", scans < COUNT and 0 < lists <= 4,
              {"lookups": scans, "lists": lists})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + stub_lib.FETCH_STUB_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
