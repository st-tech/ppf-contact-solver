# File: scenarios/bl_encode_heavy_mesh_slices.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A heavy mesh does not stop the interface while its pins are read, and the
# panel's "changed since Transfer" question does not grow with the square of
# the objects.
#
# Blender hands vertex-group membership out one vertex at a time: on a mesh of
# 490,000 pinned vertices that walk was one slice of 180 ms in the geometry
# encode and in the topology check of Run and Resume. The Run button asks at
# every redraw which objects changed, and looked each one up by name: 25 ms a
# redraw with 1000 objects. After an edit it read each mesh corner by corner.
# The steps and the calls are counted here, at a small chunk, not timed.
#
# Subtests:
#   A. topology_check_ticks_in_the_walk: run as the staged buttons run it, a
#      tick at a time, the walk advances a chunk per tick.
#   B. data_and_param_ticks_in_the_walk: the same in the geometry and the
#      parameter encodes, and the bytes are those of an unsliced encode.
#   C. heavy_tessellation_gate_yields: a heavy mesh's bulk reads are steps.
#   D. changed_objects_reads_one_index: every lookup of the question is from
#      one index of the file, and the digests are those of the values
#      `loops.vertex_index` and `polygons.loop_total` give.
#   E. pin_config_ticks_per_chunk: the parameter encode lays the pinned
#      vertices out a chunk per step, reads the points of a mesh in bulk and
#      gives what `matrix @ vertex.co` gives. It was one step of 1.1 s for
#      640,000 pinned vertices.
#   F. envelope_ticks_with_many_objects: the bytes of 1000 small maps, and of
#      one configuration shared by every pinned vertex, are written in several
#      steps, each asking about a shared one once. It was one step of 1.7 s.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Encodes only.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import hashlib
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


try:
    dh = DriverHelpers(pkg, result)
    utils = imp(".core.utils")
    mesh_mod = imp(".core.encoder.mesh")
    params_mod = imp(".core.encoder.params")
    sliced = imp(".core.sliced_run")
    registry = imp(".core.uuid_registry")
    edits = imp(".core.edit_record")
    groups_m = imp(".models.groups")

    dh.reset_scene_to_pinned_plane(name="Sheet")
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "heavy_mesh_slices.blend")
    dh.configure_state(project_name="heavy_mesh_slices", frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=8, y_subdivisions=8)
    obj = bpy.context.active_object
    obj.name = "Heavy"
    count = len(obj.data.vertices)
    cloth.add(obj.name)
    obj.vertex_groups.new(name="Hold").add(list(range(0, count, 3)), 1.0, "REPLACE")
    cloth.create_pin(obj.name, "Hold")

    # A vertex of the walk is one read of its memberships.
    CHUNK = 8
    chunks = count // CHUNK
    utils._GROUP_VERTICES_PER_STEP = CHUNK
    walked = []
    real_walk = getattr(utils, "_read_vertex_groups_steps", None)

    def walk(o, wanted):
        steps = real_walk(o, wanted)
        walked.append(0)
        while True:
            try:
                next(steps)
            except StopIteration as done:
                walked[-1] = None
                return done.value
            walked[-1] += 1
            yield

    if real_walk:
        utils._read_vertex_groups_steps = walk

    class Watch:
        inside = False
        run = None

        def mark(self):
            pass

    def ticks_in_walk(steps):
        # One tick per step, as a slice that has run out of time gives one:
        # the ticks at which a walk was part done, and what was returned.
        walked.clear()
        run = sliced.SlicedRun(Watch(), steps)
        inside = 0
        while not run.advance(seconds=0):
            if walked and walked[-1] is not None:
                inside += 1
        return inside, run.result

    ticks, hashed = ticks_in_walk(mesh_mod.mesh_hash_steps(bpy.context))
    dh.record(
        "A_topology_check_ticks_in_the_walk",
        ticks >= chunks - 1 and hashed == mesh_mod.compute_mesh_hash(bpy.context),
        {"ticks": ticks, "chunks": chunks},
    )

    data_ticks, data = ticks_in_walk(mesh_mod.encode_obj_steps(
        bpy.context, persist_topology_hash=False))
    param_ticks, param = ticks_in_walk(params_mod.encode_param_steps(bpy.context))
    utils._GROUP_VERTICES_PER_STEP = 1 << 30
    with utils.vertex_group_reads():
        whole_data = mesh_mod.drain(mesh_mod.encode_obj_steps(
            bpy.context, persist_topology_hash=False))
        whole_param = mesh_mod.drain(params_mod.encode_param_steps(bpy.context))
    if real_walk:
        utils._read_vertex_groups_steps = real_walk
    dh.record(
        "B_data_and_param_ticks_in_the_walk",
        data_ticks >= chunks - 1 and param_ticks >= chunks - 1
        and data[0] == whole_data[0] and param[0] == whole_param[0],
        {"data_ticks": data_ticks, "param_ticks": param_ticks, "chunks": chunks},
    )

    def gate_steps():
        return sum(1 for _ in utils.degenerate_tessellation_steps(obj))

    light = gate_steps()
    utils.HEAVY_MESH_VERTICES = 0
    heavy = gate_steps()
    dh.record("C_heavy_tessellation_gate_yields", heavy >= light + 2,
              {"light": light, "heavy": heavy})

    for i in range(3):
        other = obj.copy()
        other.data = obj.data.copy()
        other.name = f"Other{i}"
        del other[registry._OBJ_UUID_KEY]
        bpy.context.collection.objects.link(other)
        cloth.add(other.name)
    scene = bpy.context.scene
    state = groups_m.get_addon_data(scene).state
    state.set_pending_transfer_edits(edits.digests(scene))
    state.transfer_edits_json = state.pending_transfer_edits_json
    outside = []
    real_get = registry.get_object_by_uuid

    def get(uid):
        if not registry._index.depth:
            outside.append(uid)
        return real_get(uid)

    registry.get_object_by_uuid = get
    edits.forget()
    unchanged = edits.changed_since_transfer(scene)
    registry.get_object_by_uuid = real_get

    def old_shape(mesh):
        found = hashlib.blake2b(digest_size=8)
        for items, field, n, kind in (
                (mesh.vertices, "co", 3 * len(mesh.vertices), np.float32),
                (mesh.loops, "vertex_index", len(mesh.loops), np.int32),
                (mesh.polygons, "loop_total", len(mesh.polygons), np.int32)):
            values = np.empty(n, dtype=kind)
            items.foreach_get(field, values)
            found.update(values.tobytes())
        return found.hexdigest()

    same = edits._shape(obj.data) == old_shape(obj.data)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    same_in_edit = edits._shape(obj.data) == old_shape(obj.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    empty = bpy.data.meshes.new("Empty")
    same_empty = edits._shape(empty) == old_shape(empty)
    obj.data.vertices[0].co.z += 1.0
    obj.data.update()
    bpy.context.view_layer.update()
    moved = edits.changed_since_transfer(scene)
    dh.record(
        "D_changed_objects_reads_one_index",
        not outside and unchanged == [] and moved == ["Heavy"]
        and same and same_in_edit and same_empty,
        {"outside": len(outside), "unchanged": unchanged, "moved": moved,
         "same": [same, same_in_edit, same_empty]},
    )

    # E.
    pin_mod = imp(".core.encoder.pin")
    pin = next(p for g in groups_m.iterate_object_groups(scene)
               for p in g.pin_vertex_groups if "Hold" in p.name)
    op = pin.operations.add()
    op.op_type = "SPIN"
    op.spin_center_mode = "MAX_TOWARDS"
    op.spin_center_direction = (0.3, 1.0, 0.2)
    obj.rotation_euler = (0.3, 0.2, 0.1)
    bpy.context.view_layer.update()
    held = [i for i in range(count) if i % 3 == 0]
    one_by_one = []
    real_cos = pin_mod._get_point_cos

    def point_cos(o, indices):
        one_by_one.append(len(indices))
        return real_cos(o, indices)

    pin_mod._get_point_cos = point_cos
    pin_mod._CONFIG_LOOK = CHUNK
    make = getattr(pin_mod, "_encode_pin_config_steps", None)
    groups = [g for g in groups_m.iterate_active_object_groups(scene)]
    pin_steps = 0
    with utils.vertex_group_reads():
        if make is None:
            config = pin_mod._encode_pin_config(bpy.context, groups, state)
        else:
            work = make(bpy.context, groups, state)
            while True:
                try:
                    next(work)
                except StopIteration as done:
                    config = done.value
                    break
                pin_steps += 1
    pin_mod._get_point_cos = real_cos
    entries = config[registry.get_object_uuid(obj)]
    towards = np.array(op.spin_center_direction)
    points = [obj.matrix_world @ obj.data.vertices[i].co for i in held]
    along = np.array([list(p) for p in points]) @ (towards / np.linalg.norm(towards))
    picked = [held[i] for i in range(len(held)) if along[i] > along.max() - 1e-3]
    turn = pin_mod._solver_rot_matrix(obj)
    center = np.array([list(turn @ obj.data.vertices[i].co) for i in picked]).mean(axis=0)
    given = entries[held[0]]["operations"][0]["center"]
    dh.record(
        "E_pin_config_ticks_per_chunk",
        pin_steps >= len(held) // CHUNK and not one_by_one
        and sorted(entries) == held and list(given) == center.tolist(),
        {"steps": pin_steps, "held": len(held), "one_by_one": one_by_one[:5],
         "center": [list(given), center.tolist()]},
    )

    # F.
    cbor_mod = imp(".core.encoder.cbor_encode")
    cbor2 = imp(".core.module").get_cbor2()

    def envelope(payload):
        work, n = cbor_mod.dumps_envelope_steps("Param", payload), 0
        while True:
            try:
                next(work)
            except StopIteration as done:
                whole = cbor2.dumps(
                    {"version": cbor_mod.SCHEMA_VERSION, "kind": "Param",
                     "payload": payload}, default=cbor_mod._numpy_default)
                return n, done.value == whole
            n += 1

    many = [{"name": f"o{i}", "vert": np.full((30, 3), i, np.float32),
             "tri": np.full((40, 3), i, np.int32), "transform": np.eye(4),
             "keys": {str(k): k * 0.5 for k in range(20)}} for i in range(1000)]
    shared = {"pull": 1.0, "operations": [{"center": [0.0, 1.0, 2.0]}] * 3}
    many_steps, many_same = envelope({"group": many})
    shared_steps, shared_same = envelope(
        {"pins": {"uid": dict.fromkeys(range(60000), shared)}})
    dh.record(
        "F_envelope_ticks_with_many_objects",
        many_same and shared_same and many_steps >= 5 and shared_steps >= 100,
        {"many": many_steps, "shared": shared_steps,
         "same": [many_same, shared_same]},
    )
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
