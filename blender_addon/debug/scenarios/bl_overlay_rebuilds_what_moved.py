# File: scenarios/bl_overlay_rebuilds_what_moved.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What one move, edit or pointer step costs in a scene of many objects, by
# counts at two small sizes.
#
#   A. a_move_reads_one_object: after a move, a mesh edit or a new color of the
#      group, the pin dots of the objects that did not change are not made
#      again, however many there are.
#   B. dots_are_those_of_a_fresh_build: after each kind of change (transforms,
#      parents, constraints, shapes, weights, modifiers, shape keys, frames,
#      pin and group settings, hiding, a cache file, removal, Edit Mode, a file
#      opened again), the dots are exactly those of a build that keeps nothing.
#   C. poll_looks_at_colliders_only: the Re-capture All poll asks an object that
#      nothing can move for nothing more, asks no object outside the Static
#      groups, and still finds each source of motion.
#   D. snap_lists_the_objects_few_times: solver.snap walks the objects of the
#      file for its two pulldowns a few times, and leaves the pulldowns on the
#      pair; a refused one leaves them as they were.
#   E. tack_pointer_walks_the_groups_once: one step of the pointer of Tack reads
#      the groups once however many objects are in view, and finds the same two
#      layers. ``shells_among`` answers as asking object by object.
#
# Pure UI scenario: no server, no solver, no transfer. It needs no window.

from __future__ import annotations

from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bmesh, bpy, importlib, os, tempfile, traceback
import numpy as np
from types import SimpleNamespace
from mathutils import Matrix
result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def mod(name):
    return importlib.import_module(pkg + "." + name)


def empty_file():
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    for ob in list(bpy.data.objects):
        bpy.data.objects.remove(ob, do_unlink=True)


def grid(name, at, z=0.0):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(i * 0.5, k * 0.5, 0.0) for k in range(3) for i in range(3)], [],
                     [(k * 3 + i, k * 3 + i + 1, k * 3 + i + 4, k * 3 + i + 3) for k in range(2) for i in range(2)])
    uv = mesh.uv_layers.new(name="UVMap")
    uv.uv.foreach_set("vector", [x for loop in mesh.loops for x in mesh.vertices[loop.vertex_index].co[:2]])
    ob = bpy.data.objects.new(name, mesh)
    ob.location = (at * 3.0, 0.0, z)
    bpy.context.scene.collection.objects.link(ob)
    return ob


try:
    api = mod("ops.api").solver
    pins = mod("ui.dynamics.overlay_geometry.pins")
    overlay = mod("ui.dynamics.overlay")
    groups = mod("models.groups")
    pc2 = mod("core.pc2")

    def data():
        return groups.get_addon_data(bpy.context.scene)

    def dots():
        bpy.context.view_layer.update()
        built = pins._build_pin_data(bpy.context.scene, bpy.context.evaluated_depsgraph_get())
        return [(tuple(p), size, tuple(color)) for p, size, color in built]

    def fresh():
        # The one kept thing is dropped first; code without it builds afresh.
        getattr(pins, "_object_dots", {}).clear()
        pins._members.clear()
        return dots()

    # Read once for each object whose dots are made.
    reads = []
    real_read = pins._pc2_frame_positions

    def reading(obj, *args):
        reads.append(obj.name)
        return real_read(obj, *args)

    pins._pc2_frame_positions = reading

    # ----- A -----
    empty_file()
    cloth = api.create_group("Cloth", "SHELL")
    sheets, costs = [], {}
    for count in (4, 8):
        while len(sheets) < count:
            ob = grid("Sheet%d" % len(sheets), len(sheets))
            ob.vertex_groups.new(name="other").add([8], 1.0, "REPLACE")
            ob.vertex_groups.new(name="pin").add([0, 1, 2], 1.0, "REPLACE")
            cloth.add(ob.name)
            cloth.create_pin(ob.name, "pin")
            sheets.append(ob)
        fresh()

        def cost(change):
            change()
            del reads[:]
            dots()
            return sorted(reads)

        costs[count] = {
            "nothing": cost(lambda: None),
            "move": cost(lambda: setattr(sheets[1].location, "z", sheets[1].location.z + 1.0)),
            "vertex": cost(lambda: setattr(sheets[2].data.vertices[0].co, "z", sheets[2].location.z + count)),
            "color": cost(lambda: setattr(data().object_group_0, "color", (0.1 * count, 0.2, 0.3, 1.0))),
            "frame": cost(lambda: bpy.context.scene.frame_set(count)),
        }
    want = {"nothing": [], "move": ["Sheet1"], "vertex": ["Sheet2"], "color": [], "frame": []}
    record("A_a_move_reads_one_object", costs == {4: want, 8: want}, {"read": costs})

    # ----- B -----
    s = sheets
    group = data().object_group_0
    rows = {}
    holder = bpy.data.objects.new("Holder", None)
    bpy.context.scene.collection.objects.link(holder)
    folder = tempfile.mkdtemp(prefix="what_moved_", dir=PROBE_DIR)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "scene.blend"))
    pin = group.pin_vertex_groups[0]

    def bend():
        modifier = s[4].modifiers.new("Bend", "SIMPLE_DEFORM")
        modifier.deform_method, modifier.deform_axis, modifier.angle = "BEND", "Z", 1.0

    def keyed():
        s[5].shape_key_add(name="Basis")
        s[5].shape_key_add(name="Up").data[1].co.z = 1.0
        s[5].data.shape_keys.key_blocks["Up"].value = 0.5

    def animated():
        for frame, x in ((20, 0.0), (30, 5.0)):
            s[6].location.x = x
            s[6].keyframe_insert("location", frame=frame)

    def driven():
        for frame, angle in ((20, 0.0), (30, 2.0)):
            s[4].modifiers["Bend"].angle = angle
            s[4].modifiers["Bend"].keyframe_insert("angle", frame=frame)

    def cache():
        path = pc2.get_pc2_path(pc2.object_pc2_key(s[7]))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        rest = np.array([v.co for v in s[7].data.vertices], dtype=np.float32)
        pc2.write_pc2(path, [rest + k for k in range(40)])

    def regroup_mesh():
        bm = bmesh.new()
        bm.from_mesh(s[3].data)
        layer = bm.verts.layers.deform.verify()
        bm.verts.ensure_lookup_table()
        bm.verts[7][layer][s[3].vertex_groups["held"].index] = 1.0
        bm.to_mesh(s[3].data)
        bm.free()

    def swap_mesh():
        mesh = s[3].data.copy()
        mesh.vertices[1].co.z = 3.0
        s[3].data = mesh

    def edit_mode():
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = s[0]
        s[0].select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")

    def drag():
        bm = bmesh.from_edit_mesh(s[0].data)
        bm.verts.ensure_lookup_table()
        bm.verts[0].co.z += 0.5
        bmesh.update_edit_mesh(s[0].data)

    def spin():
        pin.operations.add().op_type = "MOVE_BY"

    def set_(owner, name, value):
        return lambda: setattr(owner, name, value)

    # (name, the change, whether the dots differ after it)
    steps = [
        ("move", set_(s[0].location, "z", 2.0), True),
        ("rotate", set_(s[1].rotation_euler, "z", 0.4), True),
        ("scale", set_(s[1].scale, "x", 2.0), True),
        ("parent", lambda: (setattr(holder.location, "y", 1.0), setattr(s[1], "parent", holder)), True),
        ("parent_moves", set_(holder.location, "z", 4.0), True),
        ("constraint", lambda: setattr(s[2].constraints.new("COPY_LOCATION"), "target", holder), True),
        ("target_moves", set_(holder.location, "x", 6.0), True),
        ("group_renamed", set_(s[3].vertex_groups["pin"], "name", "held"), False),
        ("vertices", lambda: (s[3].data.vertices.foreach_set("co", np.arange(27, dtype=np.float32)),
                              s[3].data.update()), True),
        ("weights", lambda: s[3].vertex_groups["held"].add([5], 1.0, "REPLACE"), True),
        ("weights_off", lambda: s[3].vertex_groups["held"].remove([0]), True),
        ("bmesh", regroup_mesh, True),
        ("group_gone", lambda: s[3].vertex_groups.remove(s[3].vertex_groups["other"]), False),
        ("mesh_swapped", swap_mesh, True),
        ("modifier", bend, True),
        ("modifier_setting", lambda: setattr(s[4].modifiers["Bend"], "angle", 2.0), True),
        ("modifier_off", lambda: setattr(s[4].modifiers["Bend"], "show_viewport", False), True),
        ("modifier_on", lambda: setattr(s[4].modifiers["Bend"], "show_viewport", True), True),
        ("shape_key", keyed, False),
        ("animated", animated, True),
        ("frame", lambda: bpy.context.scene.frame_set(24), True),
        ("driven", driven, None),
        ("frame_again", lambda: bpy.context.scene.frame_set(27), True),
        ("pin_moves", spin, True),
        ("dot_size", set_(group, "pin_overlay_size", 9.0), True),
        ("pin_hidden", set_(pin, "show_overlay", False), True),
        ("pin_shown", set_(pin, "show_overlay", True), True),
        ("pin_released", lambda: (setattr(pin, "pin_duration", 5), setattr(pin, "use_pin_duration", True)), True),
        ("pin_held", set_(pin, "use_pin_duration", False), True),
        ("excluded", set_(group.assigned_objects[1], "included", False), True),
        ("included", set_(group.assigned_objects[1], "included", True), True),
        ("hidden", lambda: s[0].hide_set(True), False),
        ("moved_hidden", set_(s[0].location, "x", 7.0), None),
        ("shown", lambda: s[0].hide_set(False), None),
        ("screen_off", set_(s[0], "hide_viewport", True), None),
        ("moved_off", set_(s[0].location, "x", 8.0), None),
        ("screen_on", set_(s[0], "hide_viewport", False), None),
        ("renamed", set_(s[0], "name", "Renamed"), False),
        ("cache", cache, True),
        ("cache_frame", lambda: bpy.context.scene.frame_set(28), True),
        ("cache_gone", lambda: os.remove(pc2.get_pc2_path(pc2.object_pc2_key(s[7]))), True),
        ("editing", edit_mode, None),
        ("dragged", drag, True),
        ("edited", lambda: bpy.ops.object.mode_set(mode="OBJECT"), None),
        ("solid", set_(group, "object_type", "SOLID"), None),
        ("object_removed", lambda: bpy.data.objects.remove(s[2], do_unlink=True), True),
        ("pin_removed", lambda: group.pin_vertex_groups.remove(0), True),
    ]
    before = fresh()
    for name, change, differs in steps:
        change()
        kept = dots()
        now = fresh()
        # Built once more, so the next step starts from kept dots.
        rows[name] = kept == now == dots()
        if differs is not None and (now != before) != differs:
            rows[name + ": no such change"] = False
        before = now
    bpy.ops.wm.open_mainfile(filepath=bpy.data.filepath)
    opened = dots()
    rows["opened"] = opened == fresh() == dots() and len(opened) > 0
    bpy.data.objects["Sheet1"].location.z = 9.0
    kept = dots()
    rows["moved_after_open"] = kept == fresh() and kept != opened
    record("B_dots_are_those_of_a_fresh_build", all(rows.values()),
           {"wrong": [name for name, ok in rows.items() if not ok], "steps": len(rows)})
    pins._pc2_frame_positions = real_read

    # ----- C -----
    empty_file()
    static_ops, utils = mod("ui.dynamics.static_deform_ops"), mod("core.utils")
    body = api.create_group("Body", "STATIC")
    colliders = [grid("Collider%d" % i, i) for i in range(4)]
    for ob in colliders:
        body.add(ob.name)
    loose = grid("Loose", 9)
    loose.modifiers.new("Bend", "SIMPLE_DEFORM")
    bpy.context.view_layer.update()
    poll = bpy.types.SOLVER_OT_recapture_all_deformations.poll
    asked = []
    real_deforms, real_animated = utils.is_deforming_static_object, utils.has_animated_mesh_data
    static_deforms = static_ops.is_deforming_static_object

    def deforms(obj, *args, **kw):
        asked.append(obj.name)
        return real_deforms(obj, *args, **kw)

    static_ops.is_deforming_static_object = deforms
    idle = poll(bpy.context)
    idle_asked = list(asked)
    static_ops.is_deforming_static_object = static_deforms

    def nla(ob):
        ob.keyframe_insert("location", frame=1)
        track = ob.animation_data.nla_tracks.new()
        track.strips.new("S", 1, ob.animation_data.action)
        ob.animation_data.action = None

    def shape_keyed(ob):
        ob.shape_key_add(name="Basis")
        ob.shape_key_add(name="Up").keyframe_insert("value", frame=1)

    sources = {
        "modifier": lambda ob: ob.modifiers.new("Bend", "SIMPLE_DEFORM"),
        "parent": lambda ob: setattr(ob, "parent", colliders[0]),
        "constraint": lambda ob: ob.constraints.new("COPY_LOCATION"),
        "driver": lambda ob: ob.driver_add("location", 0),
        "nla": nla,
        "shape_key": shape_keyed,
        "mesh_driver": lambda ob: ob.data.vertices[0].driver_add("co", 0),
        "mesh_keys": lambda ob: ob.data.vertices[0].keyframe_insert("co", frame=1),
    }
    offered = {}
    for name, make in sources.items():
        ob = grid("Moving", 5)
        body.add(ob.name)
        make(ob)
        bpy.context.view_layer.update()
        offered[name] = bool(poll(bpy.context))
        bpy.data.objects.remove(ob, do_unlink=True)
        mod("ui.dynamics.group_ops")._apply_cleanup()
    keyed_only = grid("Moving", 5)
    body.add("Moving")
    keyed_only.keyframe_insert("location", frame=1)
    offered_keyed = bool(poll(bpy.context))
    record("C_poll_looks_at_colliders_only",
           not idle and idle_asked == [] and all(offered.values()) and not offered_keyed,
           {"asked": idle_asked, "offered": offered, "own_keys": offered_keyed})

    # ----- D -----
    ui_state = mod("ui.state")
    walks, snapped = [], {}
    real_refusal = utils.drawn_only_refusal

    def refusal(obj):
        walks.append(obj.name)
        return real_refusal(obj)

    for count in (6, 12):
        empty_file()
        cloth = api.create_group("Snapped%d" % count, "SHELL")
        for i in range(count):
            cloth.add(grid("Snap%d" % i, i).name)
        bpy.context.view_layer.update()
        utils.drawn_only_refusal = refusal
        try:
            del walks[:]
            api.snap("Snap1", "Snap2")
            snapped[count] = walks.count("Snap5")
        finally:
            utils.drawn_only_refusal = real_refusal
    state = data().state
    uid = mod("core.uuid_registry").get_object_uuid
    chosen = (state.snap_object_a, state.snap_object_b)
    right = chosen == (uid(bpy.data.objects["Snap1"]), uid(bpy.data.objects["Snap2"])) and chosen in [
        (pair.object_a_uuid, pair.object_b_uuid) for pair in state.merge_pairs]
    # A pair in no group is refused by the operator, after the choice is made.
    grid("NoGroup0", 20)
    grid("NoGroup1", 21)
    try:
        api.snap("NoGroup0", "NoGroup1")
        refused = ""
    except (ValueError, RuntimeError) as exc:
        refused = str(exc)
    kept_choice = (state.snap_object_a, state.snap_object_b) == chosen
    record("D_snap_lists_the_objects_few_times",
           snapped[6] == snapped[12] <= 6 and right and refused and kept_choice,
           {"walks": snapped, "chosen": right, "refused": refused, "kept_choice": kept_choice})

    # ----- E -----
    seam_ops, snap_ops, tack = mod("mesh_ops.seam_ops"), mod("mesh_ops.snap_ops"), mod("mesh_ops.tack_ops")
    walked, tack_walks = [], {}
    real_iterate = snap_ops.iterate_active_object_groups

    def iterate(scene):
        walked.append(1)
        return real_iterate(scene)

    side = 200
    view = SimpleNamespace(
        view_perspective="ORTHO", view_matrix=Matrix.Translation((-0.6, -0.6, -5.0)), is_perspective=False,
        perspective_matrix=Matrix.Diagonal((1.0, 1.0, -0.01, 1.0)) @ Matrix.Translation((-0.6, -0.6, -5.0)))
    region = SimpleNamespace(type="WINDOW", x=0, y=0, width=side, height=side)
    tool = SimpleNamespace(_area=SimpleNamespace(
        regions=[region], spaces=SimpleNamespace(active=SimpleNamespace(region_3d=view))))
    seen = SimpleNamespace(scene=bpy.context.scene,
                           evaluated_depsgraph_get=bpy.context.evaluated_depsgraph_get)
    pointer = SimpleNamespace(mouse_x=side // 2, mouse_y=side // 2)
    for count in (4, 8):
        empty_file()
        cloth = api.create_group("Tacked%d" % count, "SHELL")
        body = api.create_group("Under%d" % count, "STATIC")
        top, under = grid("Top", 0, 0.0), grid("Under", 0, -0.01)
        between = grid("Between", 0, -0.005)
        for ob in [top, under] + [grid("Far%d" % i, i + 2) for i in range(count)]:
            cloth.add(ob.name)
        body.add(between.name)
        bpy.context.view_layer.update()
        snap_ops.iterate_active_object_groups = iterate
        try:
            del walked[:]
            seen.visible_objects = list(bpy.context.view_layer.objects)
            met = tack.OBJECT_OT_TailorTack._through(tool, seen, pointer)
        finally:
            snap_ops.iterate_active_object_groups = real_iterate
        tack_walks[count] = (len(walked), [layer[0].name for layer in met or ()])
    scene = bpy.context.scene
    plain = grid("Plain", 30)
    everything = list(bpy.data.objects)
    among = getattr(seam_ops, "shells_among", lambda *_: None)
    same = among(scene, everything) == [
        ob for ob in everything if ob.type == "MESH" and seam_ops._is_shell(scene, ob)]
    record("E_tack_pointer_walks_the_groups_once",
           tack_walks[4] == tack_walks[8] == (1, ["Top", "Under"]) and same,
           {"walks_and_layers": tack_walks, "same": same})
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
