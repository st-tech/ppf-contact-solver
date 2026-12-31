# File: scenarios/bl_stepped_ops_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A button that scans, repairs, assigns, snaps or keys a large scene does its
# work in slices: the event loop turns during every stage of it, and what it
# leaves is what the same operator leaves when a script runs it in one call.
#
# Each stage is made to take longer than a slice, and the number of timer beats
# at its start is noted. A blocking operator shows the same number at every
# stage, which subtest A measures on the scripted call.
#
# Subtests:
#   A. a_scripted_call_blocks_the_loop: the control. The same stages, run by
#      EXEC, see no beat between them.
#   B. every_stage_yields: every operator, run as its button does, sees beats
#      between each stage and the next, and after the last one.
#   C. the_result_is_the_scripted_one: meshes, reports, assignments, merge
#      pairs and keys equal what EXEC leaves on the same input.
#   D. esc_cancels_and_leaves_nothing_half_done: Esc before the last stage
#      leaves a scan unreported, a snap unmoved, a keying run unkeyed and a
#      conversion to particles unmade, and a repair of two objects with each
#      mesh repaired or untouched.
#   E. a_failure_ends_the_run: a stage that raises ends the run with the same
#      cleanup, and the next run starts.
#   F. nothing_else_starts_beside_a_run: a second stepped operator, a mesh edit
#      and an MCP edit are refused while one runs.
#   G. an_undo_ends_the_run: an undo under a scan, or under a restore that has
#      copied the meshes to put back, cancels it.
#   H. a_file_load_ends_the_run: opening a file under a run ends it, and the
#      next run starts.
#   I. the_stitch_overlay_is_built_at_once: drawing a snapped pair's stitches
#      makes their geometry in one call, not one per stitch.
#   J. the_edit_mode_session_is_put_back: a repair run from Edit Mode leaves
#      the mesh and puts the object back in Edit Mode, finished or canceled.
#
# The same operators run by a script, headless too, are what bl_mesh_cleaning,
# bl_mcp_merge_and_snap and bl_pin_make_keyframe_writes_fcurves check.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

# Left out where Blender runs --background (the Windows CI leg): the runs are
# modal. bl_stepped_ops_same_result covers the same steps there.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import json
import os
import time
import traceback

import numpy

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

# Longer than the longest slice (core.stepped.MAX_BUDGET), so a stage ends the
# slice it is in.
STAGE_SECONDS = 0.1

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
ci = mod("mesh_ops.cleaning_ops")
so = mod("mesh_ops.snap_ops")
io = mod("mesh_ops.intersection_ops")
gco = mod("ui.geometry_cleanup_ops")
icorr = mod("core.intersection_correction")
utils = mod("core.utils")
enc = mod("core.encoder.mesh")
pins = mod("ui.dynamics.pin_ops")
stepped = mod("core.stepped")
stepped_op = mod("core.stepped_op")
groups = mod("models.groups")
registry = mod("core.uuid_registry")
undo_steps = mod("mcp.undo_steps")
pc2 = mod("core.pc2")
refine = mod("mesh_ops.refine_ops")
refined_mesh = refine.refined_mesh
sand = mod("ui.dynamics.sand_ops")

beats = [0]


def beat():
    beats[0] += 1
    return 0.004


def override():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(
        window=window, screen=window.screen, area=area, region=region)


def modals():
    window = bpy.context.window_manager.windows[0]
    return [op for op in window.modal_operators
            if op is not None
            and op.bl_idname.startswith(("OBJECT_OT_", "SSH_OT_"))
            and op.bl_idname != "OBJECT_OT_rig_click"]


# ---- a click ---------------------------------------------------------------
# A button runs its operator from the event handling, with the loop's timers
# and a redraw after it. One started from this driver's own timer would have
# neither before the run's first slice, so a modal operator does the starting.

clicked = []   # (case, the list its result is put in)


class OBJECT_OT_rig_click(bpy.types.Operator):
    bl_idname = "object.rig_click"
    bl_label = "Rig click"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        self._timer = context.window_manager.event_timer_add(
            0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or not clicked:
            return {"PASS_THROUGH"}
        case, returned = clicked.pop()
        try:
            with override():
                returned.append(case.call("INVOKE_DEFAULT"))
        except Exception as error:  # noqa: BLE001 - the subtests judge it
            returned.append(str(error))
        context.window_manager.event_timer_remove(self._timer)
        return {"FINISHED"}


def start(case):
    # Click the case's button; return what the operator returned.
    returned = []
    clicked.append((case, returned))
    with override():
        bpy.ops.object.rig_click("INVOKE_DEFAULT")
    while not returned:
        yield 0.001
    return returned[0]


# ---- stages ---------------------------------------------------------------

seen = []          # (stage name, beats at its start)
failing = [0]      # the number of the stage that raises, counted from 1
patched = []


def note(name):
    seen.append((name, beats[0]))
    time.sleep(STAGE_SECONDS)
    if failing[0] == len(seen):
        raise RuntimeError(f"injected failure in {name}")


def patch(owner, attribute, name=None, generator=False):
    name = name or attribute
    real = getattr(owner, attribute)
    if generator:
        def wrapper(*args, **kwargs):
            note(name)
            return (yield from real(*args, **kwargs))
    else:
        def wrapper(*args, **kwargs):
            note(name)
            return real(*args, **kwargs)
    setattr(owner, attribute, wrapper)
    patched.append((owner, attribute, real))


class Ops:
    # bmesh.ops as the repairs call it, each call a stage.
    def __init__(self, real):
        self.real = real

    def __getattr__(self, attribute):
        function = getattr(self.real, attribute)

        def call(*args, **kwargs):
            note(attribute)
            return function(*args, **kwargs)
        return call


class BMeshModule:
    def __init__(self, real):
        self.new = real.new
        self.ops = Ops(real.ops)


def inject():
    for attribute in ("near_duplicate_steps", "surface_defect_steps",
                      "resplittable_steps"):
        patch(ci, attribute, generator=True)
    for attribute in ("find_degenerate_faces", "vertex_count_dependents",
                      "pinned_vertices_for"):
        patch(ci, attribute)
    patch(enc, "detect_isolated_vertices")
    patch(gco, "degenerate_tessellation_steps", generator=True)
    patch(gco, "triangulate_degenerate_faces")
    patch(gco, "_delete_vertices")
    patch(enc, "hanging_stitch_steps", generator=True)
    for attribute in ("duplicate_face_steps", "degenerate_tessellation_steps"):
        patch(utils, attribute, generator=True)
    for attribute in ("_snap_point_steps", "_closest_pair_steps",
                      "_stitch_json_steps"):
        patch(so, attribute, generator=True)
    patch(mod("core.stitch_cache"), "facts_steps", generator=True)
    patch(icorr, "_prepare_steps", generator=True)
    for attribute in ("_pair_contacts", "_least_motion"):
        patch(icorr, attribute)
    patch(pins, "_linear_fcurve_steps", generator=True)
    patch(pins, "_remove_pin_vertex_co_fcurve_steps", generator=True)
    patch(pins, "_drop_unkeyed_markers")
    patch(pins, "AnimationBackup")
    real_edit = ci._edit_bmesh

    def edit(obj):
        note("read_mesh")
        return real_edit(obj)
    ci._edit_bmesh = edit
    patched.append((ci, "_edit_bmesh", real_edit))
    patched.append((ci, "bmesh", ci.bmesh))
    ci.bmesh = BMeshModule(ci.bmesh)
    util = mod("mesh_ops.utility_ops")
    patched.append((util, "bmesh", util.bmesh))
    util.bmesh = BMeshModule(util.bmesh)
    patch(mod("core.animation"), "cleanup_mesh_cache")
    patch(refine, "invalidate_overlays")
    patch(sand, "seed_steps", generator=True)
    patch(sand._Neighbors, "build_steps", generator=True)
    patch(sand, "_build_sand_material")
    patch(mod("core.flatten"), "flatten_steps", generator=True)
    patch(mod("mesh_ops.flatten_ops"), "loop_vertex_indices", "write_map")


def restore():
    for owner, attribute, real in reversed(patched):
        setattr(owner, attribute, real)
    del patched[:]


# ---- scenes ---------------------------------------------------------------

def clear():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    for action in list(bpy.data.actions):
        bpy.data.actions.remove(action)
    scene = bpy.context.scene
    groups.get_addon_data(scene).state.merge_pairs.clear()
    with override():
        if bpy.ops.object.delete_all_groups.poll():
            bpy.ops.object.delete_all_groups("EXEC_DEFAULT")


def add_object(name, verts, faces, edges=(), location=(0, 0, 0)):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, list(edges), faces)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    bpy.context.scene.collection.objects.link(obj)
    return obj


def sheet(name, n=4, location=(0, 0, 0)):
    verts = [(i / (n - 1), j / (n - 1), 0.0) for j in range(n) for i in range(n)]
    faces = [(j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i)
             for j in range(n - 1) for i in range(n - 1)]
    return add_object(name, verts, faces, location=location)


def dirty(name):
    # A near-duplicate pair, a loose vertex, a zero-area face, a face listed
    # twice, quads, and one triangle wound against its neighbour.
    verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
             (2, 0, 0), (2, 1, 0), (1.00001, 0, 0), (5, 5, 5),
             (3, 0, 0), (4, 0, 0), (5, 0, 0)]
    faces = [(0, 1, 2, 3), (1, 4, 5), (1, 2, 5), (6, 4, 2), (8, 9, 10),
             (5, 2, 1)]
    return add_object(name, verts, faces)


def inside_out(name):
    # A closed box with one face wound against the other five.
    verts = [(x, y, z) for z in (0, 1) for y in (0, 1) for x in (0, 1)]
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3),
             (0, 4, 6, 2), (1, 5, 7, 3)]
    return add_object(name, verts, faces)


def select(objects):
    bpy.context.view_layer.update()
    for obj in bpy.context.scene.collection.objects:
        obj.select_set(False)
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0] if objects else None


def make_group(kind="SHELL", objects=()):
    with override():
        bpy.ops.object.create_group()
    root = groups.get_addon_data(bpy.context.scene)
    current = root.state.current_group_uuid
    index = next(i for i in range(32)
                 if getattr(root, f"object_group_{i}").active
                 and getattr(root, f"object_group_{i}").uuid == current)
    getattr(root, f"object_group_{index}").object_type = kind
    if objects:
        select(list(objects))
        with override():
            bpy.ops.object.add_objects_to_group("EXEC_DEFAULT", group_index=index)
    return index


def group(index):
    return getattr(groups.get_addon_data(bpy.context.scene), f"object_group_{index}")


def mesh_state(obj):
    mesh = obj.data
    return [
        [[round(c, 6) for c in v.co] for v in mesh.vertices],
        sorted(sorted(e.vertices) for e in mesh.edges),
        [list(p.vertices) for p in mesh.polygons],
    ]


def keys_state(obj):
    ad = obj.data.animation_data
    if ad is None or ad.action is None:
        return []
    return sorted(
        (fc.data_path, fc.array_index,
         [(tuple(round(c, 6) for c in k.co), k.interpolation)
          for k in fc.keyframe_points])
        for fc in utils.get_id_fcurves(obj.data))


# ---- the operators under test ---------------------------------------------
# Each case: build() makes the input, call(how) runs the operator, state() reads
# what it left.

REPAIRS = ("merge_by_distance", "remove_loose_vertices", "dissolve_degenerate",
           "delete_duplicate_faces", "triangulate_for_solver",
           "recalc_normals_outside")
GEOMETRY = ("remove_isolated_vertices", "triangulate_degenerate_faces")
CONFIRMED = ("merge_by_distance", "remove_loose_vertices", "dissolve_degenerate")

rig_classes = []


def confirmed_classes():
    # The repairs that change the vertex count run from their dialog's OK,
    # which a script cannot press: these operators, made from the same base
    # and steps, start the same run.
    for class_name in ("MESH_OT_PPFMergeByDistance",
                       "MESH_OT_PPFRemoveLooseVertices",
                       "MESH_OT_PPFDissolveDegenerate"):
        model = getattr(ci, class_name)
        short = model.bl_idname.split(".")[1]

        def invoke(self, context, event):
            self._from_ui = True
            return self.execute(context)

        annotations = dict(ci._CountChangingRepair.__annotations__)
        annotations.update(model.__dict__.get("__annotations__", {}))
        cls = ci.refuse_when_unavailable(type(
            f"OBJECT_OT_rig_{short}", (ci._CountChangingRepair,), {
                "bl_idname": f"object.rig_{short}", "bl_label": model.bl_label,
                "bl_options": {"REGISTER", "UNDO"}, "invoke": invoke,
                "report_verb": model.report_verb,
                "repair_steps": model.repair_steps,
                "__annotations__": annotations}))
        bpy.utils.register_class(cls)
        rig_classes.append(cls)


def particle_class():
    # Its button opens a dialog as well.
    model = sand.OBJECT_OT_ConvertToParticleMesh

    def invoke(self, context, event):
        self._from_ui = True
        return self.execute(context)

    cls = sand.refuse_when_unavailable(type(
        "OBJECT_OT_rig_particle_mesh", (stepped_op.SteppedOperator, bpy.types.Operator), {
            "bl_idname": "object.rig_particle_mesh", "bl_label": model.bl_label,
            "bl_options": {"REGISTER", "UNDO"}, "invoke": invoke,
            "poll": classmethod(model.poll.__func__),
            "steps": model.steps, "__annotations__": dict(model.__annotations__)}))
    bpy.utils.register_class(cls)
    rig_classes.append(cls)


class Repair:
    def __init__(self, name):
        self.name = name

    def build(self):
        clear()
        make = inside_out if self.name == "recalc_normals_outside" else dirty
        self.objects = [make("A"), make("B")]
        select(self.objects)

    def call(self, how):
        if self.name in CONFIRMED:
            if how == "EXEC_DEFAULT":
                return getattr(bpy.ops.object, self.name)(how, acknowledge=True)
            return getattr(bpy.ops.object, "rig_" + self.name)(how, acknowledge=True)
        return getattr(bpy.ops.object, self.name)(how)

    def state(self):
        return [mesh_state(o) for o in self.objects]


def sliver(name):
    # A quad with one corner a hair off the line between its neighbours (the
    # shape of issue #144), a plain quad, and a vertex in no face.
    verts = [(0, 0, 0), (1, 1e-6, 0), (2, 0, 0), (1, -1, 0),
             (3, 0, 0), (4, 0, 0), (4, 1, 0), (3, 1, 0), (9, 9, 9)]
    return add_object(name, verts, [(0, 1, 2, 3), (4, 5, 6, 7)])


class Geometry:
    # The two buttons beside the Transfer error: both look at every assigned
    # mesh of the scene.
    def build(self):
        clear()
        self.objects = [sliver("A"), sliver("B")]
        make_group("STATIC", self.objects)
        select(self.objects)

    def state(self):
        return [mesh_state(o) for o in self.objects]


class Isolated(Geometry):
    name = "remove_isolated_vertices"

    def call(self, how):
        return bpy.ops.ssh.remove_isolated_vertices(how)


class Degenerate(Geometry):
    name = "triangulate_degenerate_faces"

    def call(self, how):
        return bpy.ops.ssh.triangulate_degenerate_faces(how)


class Scan:
    name = "scan_mesh_defects"

    def build(self):
        clear()
        ci.clear_scan_report()
        self.objects = [dirty("A"), sheet("B")]
        select(self.objects)

    def call(self, how):
        return bpy.ops.object.scan_mesh_defects(how)

    def state(self):
        return [ci.get_scan_report(o.name) for o in self.objects]


class Assign:
    name = "add_objects_to_group"

    def build(self):
        clear()
        self.objects = [sheet("A"), sheet("B"), sheet("C")]
        self.index = make_group()
        select(self.objects)

    def call(self, how):
        return bpy.ops.object.add_objects_to_group(how, group_index=self.index)

    def state(self):
        return [a.name for a in group(self.index).assigned_objects]


class Poke(Repair):
    # Beside the repairs, with their all-or-nothing per mesh.
    def __init__(self):
        super().__init__("symmetric_triangulate")


class Snap:
    name = "snap_to_vertices"

    def build(self):
        clear()
        self.objects = [sheet("A"), sheet("B", location=(0.1, 0.1, 0.5))]
        for obj in self.objects:
            make_group("SHELL", [obj])
        state = groups.get_addon_data(bpy.context.scene).state
        state.snap_object_a = registry.get_or_create_object_uuid(self.objects[1])
        state.snap_object_b = registry.get_or_create_object_uuid(self.objects[0])
        bpy.context.view_layer.update()

    def call(self, how):
        return bpy.ops.object.snap_to_vertices(how)

    def state(self):
        pairs = groups.get_addon_data(bpy.context.scene).state.merge_pairs
        stitched = []
        for pair in pairs:
            data = json.loads(pair.cross_stitch_json or "{}")
            data.pop("source_uuid", None)
            data.pop("target_uuid", None)
            stitched.append([pair.object_a, pair.object_b, data])
        return [[round(c, 6) for c in self.objects[1].location], stitched]


class Resnap(Snap):
    name = "resnap_merge_pair"

    def build(self):
        super().build()
        with override():
            bpy.ops.object.snap_to_vertices("EXEC_DEFAULT")
        self.objects[1].location = (0.1, 0.1, 0.5)
        bpy.context.view_layer.update()

    def call(self, how):
        return bpy.ops.object.resnap_merge_pair(how)


class Resolve:
    name = "resolve_intersections"

    def build(self):
        clear()
        io.clear_last_report()
        import bmesh as _bmesh
        self.objects = []
        for i, name in enumerate("ABC"):
            mesh = bpy.data.meshes.new(name)
            bm = _bmesh.new()
            _bmesh.ops.create_cube(bm, size=1.0)
            bm.to_mesh(mesh)
            bm.free()
            obj = bpy.data.objects.new(name, mesh)
            obj.location = (0.8 * i, 0.0, 0.0)
            bpy.context.scene.collection.objects.link(obj)
            self.objects.append(obj)
        make_group("SOLID", self.objects)
        select(self.objects)

    def call(self, how):
        return bpy.ops.object.resolve_intersections(how)

    def state(self):
        report = io.get_last_report()
        return [[[round(c, 6) for c in o.matrix_world.translation] for o in self.objects],
                None if report is None else
                [report["iterations"], sorted(report["moved"]),
                 report["initial_pairs"], report["remaining_pairs"]]]


class Keyframe:
    name = "make_pin_keyframe"

    def build(self):
        clear()
        pins._KEYS = 4
        obj = sheet("A")
        self.objects = [obj]
        obj.vertex_groups.new(name="P").add(list(range(12)), 1.0, "REPLACE")
        self.index = make_group("SHELL", [obj])
        group(self.index).pin_vertex_group_items = "[A][P]"
        select([obj])
        with override():
            bpy.ops.object.add_pin_vertex_group(group_index=self.index)
        group(self.index).pin_vertex_groups_index = 0

    def call(self, how):
        return bpy.ops.object.make_pin_keyframe(how, group_index=self.index)

    def state(self):
        pin = group(self.index).pin_vertex_groups[0]
        return [keys_state(self.objects[0]),
                [o.op_type for o in pin.operations],
                len(bpy.data.actions)]


class Unkey(Keyframe):
    name = "delete_pin_keyframes"

    def build(self):
        super().build()
        with override():
            bpy.ops.object.make_pin_keyframe("EXEC_DEFAULT", group_index=self.index)

    def call(self, how):
        return bpy.ops.object.delete_pin_keyframes(how, group_index=self.index)


class Flatten:
    # The maths runs on a worker thread, its start the first stage and the
    # write the next. bl_tailor_flatten_yields holds up what is within it.
    name = "tailor_flatten"

    def build(self):
        clear()
        self.objects = [sheet("A", 16)]
        select(self.objects)

    def call(self, how):
        return bpy.ops.object.tailor_flatten(how, uv_map="Flat")

    def state(self):
        return [[round(c, 6) for corner in layer.uv for c in corner.vector]
                for layer in self.objects[0].data.uv_layers]


def give_cache(obj, frames=3):
    rest = numpy.array([v.co for v in obj.data.vertices], dtype=numpy.float32)
    path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc2.write_pc2(path, [rest + numpy.float32(0.1 * f) for f in range(frames)])
    pc2.setup_mesh_cache_modifier(obj, path, frame_start=1)


class Restore:
    # Two objects refined, the mesh from before shared with a third, so that
    # it is copied. The meshes change in the last step or not at all.
    name = "restore_original_meshes"

    def build(self):
        clear()
        for mesh in list(bpy.data.meshes):
            bpy.data.meshes.remove(mesh)
        self.objects = [sheet("A", 6), sheet("B", 6)]
        other = sheet("C", 4)
        make_group("SHELL", self.objects)
        for obj in self.objects:
            obj.data[refined_mesh.SHAPE] = refine.shape_of(obj.data)
            obj.ppf_refined.coarse = other.data
            give_cache(obj)
        bpy.context.view_layer.update()

    def call(self, how):
        return bpy.ops.object.restore_original_meshes(how)

    def state(self):
        return [[mesh_state(o), o.ppf_refined.coarse is not None] for o in self.objects] + [
            len(bpy.data.meshes)]


class Particle:
    name = "convert_to_particle_mesh"

    def build(self):
        import bmesh as _bmesh
        clear()
        for group_ in list(bpy.data.node_groups):
            bpy.data.node_groups.remove(group_)
        obj = add_object("A", [(0, 0, 0)], [])
        bm = _bmesh.new()
        _bmesh.ops.create_cube(bm, size=1.0)
        bm.to_mesh(obj.data)
        bm.free()
        self.objects = [obj]
        select([obj])

    def call(self, how):
        if how == "EXEC_DEFAULT":
            return bpy.ops.ppf.convert_to_particle_mesh(how, grain_radius=0.06)
        return bpy.ops.object.rig_particle_mesh(how, grain_radius=0.06)

    def state(self):
        obj = self.objects[0]
        return [mesh_state(obj), [m.name for m in obj.modifiers],
                obj.get("particle_mesh"), obj.get("seed_count"), len(bpy.data.node_groups)]


CASES = ([Scan(), Assign(), Snap(), Resnap(), Keyframe(), Unkey()]
         + [Repair(name) for name in REPAIRS] + [Resolve()]
         + [Isolated(), Degenerate()] + [Poke(), Flatten()]
         + [Restore(), Particle()])
# This scenario's share of the operators: every <<SHARD_N>>-th one from
# <<SHARD_I>> (subtests A to E run per operator).
CASES = [case for j, case in enumerate(CASES) if j % <<SHARD_N>> == <<SHARD_I>>]


def running():
    return bool(modals())


def esc_event():
    return type("Event", (), {"type": "ESC", "value": "PRESS"})()


def press_esc():
    with override():
        for op in modals():
            op.modal(bpy.context, esc_event())


# ---- the script, one step of which runs per DEFERRED call ------------------

def until_done(limit=60.0):
    deadline = time.monotonic() + limit
    while running():
        if time.monotonic() > deadline:
            raise RuntimeError("a run did not end")
        yield 0.01


def script():
    blocked, yielded, same, stages, stalled = {}, {}, {}, {}, {}
    scripted = {}
    for case in CASES:
        name = case.name
        yield 0.02
        case.build()
        del seen[:]
        inject()
        with override():
            case.call("EXEC_DEFAULT")
        restore()
        counts = [b for _n, b in seen]
        blocked[name] = bool(counts) and len(set(counts)) == 1
        scripted[name] = case.state()

        yield 0.02
        case.build()
        del seen[:]
        inject()
        returned = yield from start(case)
        yield from until_done()
        restore()
        counts = [b for _n, b in seen]
        stages[name] = [n for n, _b in seen]
        stalled[name] = [seen[i][0] for i, (a, b) in enumerate(
            zip(counts, counts[1:])) if a >= b]
        yielded[name] = (
            returned == {"RUNNING_MODAL"} and len(seen) >= 2
            and all(a < b for a, b in zip(counts, counts[1:])))
        yield 0.02
        same[name] = case.state() == scripted[name]
    dh.record("A_a_scripted_call_blocks_the_loop", all(blocked.values()), blocked)
    dh.record("B_every_stage_yields", all(yielded.values()),
              {"yielded": yielded, "stalled": stalled, "stages": stages})
    dh.record("C_the_result_is_the_scripted_one", all(same.values()), same)

    # Esc part way through, and a stage that raises part way through.
    canceled, failed = {}, {}
    for case in CASES:
        name = case.name
        order = stages[name]
        for kind, outcome in (("esc", canceled), ("fail", failed)):
            yield 0.02
            case.build()
            untouched = case.state()
            del seen[:]
            # A stage with work of the run still ahead of it: the second
            # object of a repair or a scan, the write of a snap or a keying.
            at = len(order) // 2 + 1
            if name in ("snap_to_vertices", "resnap_merge_pair"):
                at = order.index("_stitch_json_steps") + 1
            elif name in ("add_objects_to_group", "make_pin_keyframe",
                          "delete_pin_keyframes", *GEOMETRY):
                at = 2
            elif name == "tailor_flatten":
                at = 1
            inject()
            failing[0] = at if kind == "fail" else 0
            returned = yield from start(case)
            deadline = time.monotonic() + 60
            while running() and time.monotonic() < deadline:
                if kind == "esc" and len(seen) >= at:
                    press_esc()
                yield 0.001
            yield from until_done()
            if returned != {"RUNNING_MODAL"}:
                outcome[name + "_returned"] = str(returned)[-300:]
            failing[0] = 0
            restore()
            yield 0.02
            after = case.state()
            released = not stepped.running_label() and not running()
            if isinstance(case, (Repair, Geometry)):
                # Object by object: repaired as the script repairs it, or as it was.
                good = all(a in (u, s) for a, u, s in
                           zip(after, untouched, scripted[name]))
                good = good and after != scripted[name]
            elif name == "add_objects_to_group":
                good = after == scripted[name][:len(after)] and after != scripted[name]
            else:
                good = after == untouched
            outcome[name] = bool(released and good)
            if isinstance(case, (Repair, Geometry)):
                # A repair that changes nothing would prove nothing above.
                outcome[name] = outcome[name] and untouched != scripted[name]
    dh.record("D_esc_cancels_and_leaves_nothing_half_done",
              all(v is True for v in canceled.values()), canceled)
    dh.record("E_a_failure_ends_the_run",
              all(v is True for v in failed.values()), failed)

    # What is refused beside a run, and an undo under it.
    case = Scan()
    case.build()
    with override():
        bpy.ops.ed.undo_push(message="rig: before")
    refused = {}
    del seen[:]
    inject()
    yield from start(case)
    refused["running"] = running()
    refused["label"] = bool(stepped.running_label())
    for label, call in (
            ("second_scan", lambda: bpy.ops.object.scan_mesh_defects("EXEC_DEFAULT")),
            ("mesh_edit", lambda: bpy.ops.object.symmetric_triangulate("EXEC_DEFAULT")),
            ("add_objects", lambda: bpy.ops.object.add_objects_to_group(
                "EXEC_DEFAULT", group_index=0))):
        try:
            with override():
                refused[label] = call() == {"CANCELLED"}
        except RuntimeError as error:
            refused[label] = "scan" in str(error).lower() or "poll" in str(error)
    static = mod("ui.dynamics.static_deform_ops")
    refused["transfer"] = static.scene_job_refusal() == stepped.refusal() != ""
    refused["mcp"] = undo_steps.user_operator_running() == "object.scan_mesh_defects"
    yield from until_done()
    refused["free_after"] = (not stepped.running_label()
                             and undo_steps.user_operator_running() is None)
    dh.record("F_nothing_else_starts_beside_a_run", all(refused.values()), refused)

    ci.clear_scan_report()
    undone = {}
    yield from start(case)
    undone["running"] = running()
    yield 0.01
    with override():
        bpy.ops.ed.undo_push(message="rig: during")
        bpy.ops.ed.undo()
    yield from until_done(30.0)
    restore()
    undone["released"] = not stepped.running_label()
    undone["unreported"] = all(
        ci.get_scan_report(o.name) is None for o in bpy.data.objects)

    # The coarse meshes a restore copied belong to the file before the undo.
    case = Restore()
    case.build()
    held = case.state()
    with override():
        bpy.ops.ed.undo_push(message="rig: before")
    inject()
    yield from start(case)
    undone["restore_running"] = running()
    yield 0.01
    with override():
        bpy.ops.ed.undo_push(message="rig: during")
        bpy.ops.ed.undo()
    yield from until_done(30.0)
    restore()
    case.objects = [bpy.data.objects[n] for n in "AB"]
    undone["restore_released"] = not stepped.running_label()
    now = case.state()
    undone["restore_kept_the_meshes"] = now[:2] == held[:2]
    undone["detail"] = str([(len(a[0][0]), a[1]) for a in (*now[:2], *held[:2])] + [now[2], held[2]])
    dh.record("G_an_undo_ends_the_run", all(undone.values()), undone)

    case = Snap()
    case.build()
    with override():
        bpy.ops.object.snap_to_vertices("EXEC_DEFAULT")
    geometry = mod("ui.dynamics.overlay_geometry.pins")
    primitives = mod("ui.dynamics.overlay_geometry.primitives")
    calls = {"per_line": 0, "at_once": 0}

    def counted(key, real):
        def wrapper(*args, **kwargs):
            calls[key] += 1
            return real(*args, **kwargs)
        return wrapper

    saved = []
    for owner in (primitives, geometry):
        for attribute, key in (("_line_to_tris", "per_line"),
                               ("_lines_to_tris", "at_once")):
            real = getattr(owner, attribute, None)
            if real is not None:
                saved.append((owner, attribute, real))
                setattr(owner, attribute, counted(key, real))
    with override():
        batches, points = geometry._build_snap_batches(
            bpy.context.scene, bpy.context.evaluated_depsgraph_get())
    for owner, attribute, real in saved:
        setattr(owner, attribute, real)
    stitches = len(json.loads(groups.get_addon_data(
        bpy.context.scene).state.merge_pairs[0].cross_stitch_json)["ind"])
    dh.record("I_the_stitch_overlay_is_built_at_once",
              stitches > 1 and len(batches) == 1
              and calls == {"per_line": 0, "at_once": 1},
              {"stitches": stitches, "calls": calls, "batches": len(batches)})

    # The artist's Edit Mode session is put back when the run ends or is
    # canceled, as the scripted call puts it back.
    edit = {}
    for kind in ("done", "esc"):
        case = Isolated()
        case.build()
        select([case.objects[0]])
        with override():
            bpy.ops.object.mode_set(mode="EDIT")
        del seen[:]
        inject()
        returned = yield from start(case)
        deadline = time.monotonic() + 60
        while running() and time.monotonic() < deadline:
            if kind == "esc" and len(seen) >= 2:
                press_esc()
            yield 0.001
        yield from until_done()
        restore()
        yield 0.02
        edit[kind] = {
            "started": returned == {"RUNNING_MODAL"},
            "a_is_back_in_edit_mode": case.objects[0].mode == "EDIT",
            "b_untouched_mode": case.objects[1].mode == "OBJECT",
            "released": not stepped.running_label(),
        }
        with override():
            bpy.ops.object.mode_set(mode="OBJECT")
        verts = [len(o.data.vertices) for o in case.objects]
        edit[kind]["vertices"] = verts
        edit[kind]["repair_kept_or_not"] = (
            verts == [8, 8] if kind == "done" else verts != [8, 8])
    dh.record("J_the_edit_mode_session_is_put_back",
              all(all(v for k, v in e.items() if k != "vertices")
                  for e in edit.values()), edit)

    # Last: it replaces the file.
    loaded = {}
    for case in (Snap(), Keyframe(), Assign(), Repair("triangulate_for_solver"),
                 Restore(), Particle(), Scan()):
        name = case.name
        case.build()
        del seen[:]
        inject()
        returned = yield from start(case)
        deadline = time.monotonic() + 60
        while running() and len(seen) < 2 and time.monotonic() < deadline:
            yield 0.001
        under_way = running()
        window = bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=window):
            bpy.ops.wm.read_homefile(use_factory_startup=True)
        restore()
        yield 0.2
        loaded[name] = (returned == {"RUNNING_MODAL"} and under_way
                        and not stepped.running_label() and not running())
    case = Scan()
    case.build()
    with override():
        loaded["next_run"] = bpy.ops.object.scan_mesh_defects(
            "EXEC_DEFAULT") == {"FINISHED"}
    dh.record("H_a_file_load_ends_the_run", all(loaded.values()), loaded)


# A loaded machine's slow loop turns would lengthen the slices past a stage.
stepped.SLOW_BUDGET = stepped.MAX_BUDGET
bpy.app.timers.register(beat, persistent=True)
bpy.utils.register_class(OBJECT_OT_rig_click)
rig_classes.append(OBJECT_OT_rig_click)
confirmed_classes()
particle_class()
steps = script()


def DEFERRED():
    try:
        return next(steps)
    except StopIteration:
        pass
    except Exception as exc:
        result["errors"].append(f"{type(exc).__name__}: {exc}")
        result["errors"].append(traceback.format_exc())
    restore()
    for cls in rig_classes:
        bpy.utils.unregister_class(cls)
    bpy.app.timers.unregister(beat)
    return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


# Registered as 4 scenarios (this one and ``bl_stepped_ops_yield_part2`` to
# ``_part4``). Each runs subtests A to E on every 4th operator from its own
# position, so together they run every operator once; F to I (what is refused
# beside a run, an undo, the stitch overlay, a file load) do not loop over
# operators and run in this one, the first.
SHARD = (0, 4)


def build_driver(ctx: r.ScenarioContext, shard: tuple[int, int] = SHARD) -> str:
    body = _DRIVER_TEMPLATE
    if shard[0] != 0:
        start = body.index("    # What is refused beside a run, and an undo under it.")
        end = body.index("# A loaded machine's slow loop")
        body = body[:start] + "\n\n" + body[end:]
    return body.replace("<<SHARD_I>>", str(shard[0])).replace("<<SHARD_N>>", str(shard[1]))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
