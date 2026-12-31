# File: scenarios/bl_many_pinned_objects_work.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a scene of many pinned objects costs a redraw, a frame and a save,
# counted, not timed.
#
#   A. idle_edit_mode_builds_nothing: with a pinned mesh in Edit Mode, a redraw
#      that follows no edit builds no overlay. It built all of them each time.
#   B. edit_mode_dots_follow: after each kind of edit in Edit Mode (a BMesh
#      written back, a transform, an assign, a remove, a delete of vertices,
#      an undo) and on the way in and out, the drawn dots are the mesh's.
#   C. a_frame_opens_each_cache_once: a drawn frame opens the cache file of an
#      object once and asks the disk about none of them, at 6 and at 12
#      objects, and the dots are the cache's frame.
#   D. polls_look_up_in_one_walk: the polls of Re-capture All and of the two
#      Remove buttons that read a pulldown per group make no lookup outside
#      the one walk of the file.
#   E. later_saves_place_no_cache: a save after the first asks of no cache
#      whether it lies in the temporary folder.
#   F. create_pin_reads_no_member_back: Create Pin, for a new group and over a
#      longer one, reads no vertex group back, and its hash is what a read
#      gives, also a pin of another scene that names the group.
#   G. pin_select_reads_the_edit_mesh: Select and Deselect take the members of
#      the edit mesh, one just assigned in it included, and walk no mesh.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# NOT ON WINDOWS, WHICH RUNS THE RIG HEADLESS: there is no window to draw the
# overlay in, and a background Blender keeps no undo history.
PLATFORMS = ("linux", "darwin")


_DRIVER_BODY = r"""
import builtins, os, tempfile, traceback
import bmesh
import numpy as np
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)

    def imp(name):
        return __import__(pkg + name, fromlist=["x"])

    api = imp(".ops.api").solver
    uuids = imp(".core.uuid_registry")
    pc2 = imp(".core.pc2")
    overlay = imp(".ui.dynamics.overlay")

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")

    def redraw():
        area.tag_redraw()
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)

    cloth = api.create_group("Cloth", "SHELL")

    def pinned_grid(i):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=3, y_subdivisions=3,
                                        location=(i * 3.0, 0.0, 0.0))
        ob = bpy.context.active_object
        ob.name = "Sheet%02d" % i
        ob.vertex_groups.new(name="pin").add([0, 1, 5], 1.0, "REPLACE")
        cloth.add(ob.name)
        cloth.create_pin(ob.name, "pin")

    for i in range(6):
        pinned_grid(i)

    def rounded(points):
        return sorted(tuple(round(float(c), 4) for c in p) for p in points)

    def drawn():
        return rounded(dot[0] for dot in overlay._overlay_cache["pin_data"])

    def held():
        out = []
        for ob in bpy.data.objects:
            index = ob.vertex_groups["pin"].index
            if ob.mode == "EDIT":
                bm = bmesh.from_edit_mesh(ob.data)
                layer = bm.verts.layers.deform.active
                out += [ob.matrix_world @ v.co for v in bm.verts if index in v[layer]]
            else:
                out += [ob.matrix_world @ v.co for v in ob.data.vertices
                        if any(g.group == index for g in v.groups)]
        return rounded(out)

    # ----- A -----
    builds = []
    names = ("_build_rod_batches", "_build_pin_data", "_build_snap_batches")
    for name in names:
        def counting(*args, _real=getattr(overlay, name), _name=name, **kw):
            builds.append(_name)
            return _real(*args, **kw)
        setattr(overlay, name, counting)

    def edit(name):
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = bpy.data.objects[name]
        bpy.data.objects[name].select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")

    rows = {}
    with bpy.context.temp_override(window=window, area=area, region=region):
        edit("Sheet00")
        for _ in range(3):
            redraw()
        rows["entered"] = drawn() == held()
        builds.clear()
        for _ in range(5):
            redraw()
        dh.record("A_idle_edit_mode_builds_nothing", builds == [],
                  {"builds": list(builds)})

        # ----- B -----
        def mesh():
            return bpy.data.objects["Sheet00"].data

        def verts():
            bm = bmesh.from_edit_mesh(mesh())
            bm.verts.ensure_lookup_table()
            return bm.verts

        def written():
            verts()[0].co.z += 1.5
            bmesh.update_edit_mesh(mesh())

        def only(*indices):
            for v in verts():
                v.select_set(v.index in indices)
            bmesh.from_edit_mesh(mesh()).select_flush_mode()

        def moved():
            only(1)
            bpy.ops.transform.translate(value=(0.0, 0.0, 0.75))

        def assigned():
            only(10)
            bpy.ops.object.vertex_group_assign()

        def removed():
            only(5)
            bpy.ops.object.vertex_group_remove_from()

        def deleted():
            only(0)
            bpy.ops.mesh.delete(type="VERT")

        before = held()
        for step in (written, moved, assigned, removed, deleted):
            bpy.ops.ed.undo_push(message=step.__name__)
            step()
            redraw()
            now = held()
            rows[step.__name__] = drawn() == now and now != before
            before = now
        bpy.ops.ed.undo_push(message="end")
        bpy.ops.ed.undo()
        redraw()
        rows["undone"] = drawn() == held()
        bpy.ops.object.mode_set(mode="OBJECT")
        for _ in range(3):
            redraw()
        rows["left"] = drawn() == held()
    dh.record("B_edit_mode_dots_follow", all(rows.values()), rows)

    # ----- C -----
    folder = tempfile.mkdtemp(prefix="many_", dir=PROBE_DIR)
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(folder, "many.blend"))
    scene = bpy.context.scene
    start = imp(".core.encoder").resolve_start_frame_or_default(scene)

    def add_cache(ob):
        rest = np.array([v.co for v in ob.data.vertices], dtype=np.float32)
        path = pc2.get_pc2_path(pc2.object_pc2_key(ob))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [rest + k for k in range(4)])
        modifier = ob.modifiers.new(pc2.MODIFIER_NAME, "MESH_CACHE")
        modifier.cache_format = "PC2"
        modifier.filepath = path

    opened, asked = [], []
    real_open, real_exists = builtins.open, os.path.exists

    def opening(path, *args, **kw):
        if str(path).endswith(".pc2"):
            opened.append(os.path.basename(path))
        return real_open(path, *args, **kw)

    def exists(path):
        if str(path).endswith(".pc2"):
            asked.append(path)
        return real_exists(path)

    counts = []
    right = []
    for size in (6, 12):
        for i in range(len(bpy.data.objects), size):
            pinned_grid(i)
        for ob in list(bpy.data.objects):
            if ob.modifiers.get(pc2.MODIFIER_NAME) is None:
                add_cache(ob)
        redraw()
        scene.frame_set(start + 1)
        for _ in range(3):
            redraw()
        scene.frame_set(start + 2)
        bpy.context.view_layer.update()
        depsgraph = bpy.context.evaluated_depsgraph_get()
        opened.clear()
        asked.clear()
        builtins.open, os.path.exists = opening, exists
        try:
            dots = overlay._build_pin_data(scene, depsgraph)
        finally:
            builtins.open, os.path.exists = real_open, real_exists
        counts.append((len(opened), len(set(opened)), len(asked)))
        at_rest = []
        for ob in bpy.data.objects:
            index = ob.vertex_groups["pin"].index
            at_rest += [ob.matrix_world @ v.co for v in ob.data.vertices
                        if any(g.group == index for g in v.groups)]
        right.append(rounded(d[0] for d in dots)
                     == rounded(np.array(at_rest) + 2.0))
    dh.record("C_a_frame_opens_each_cache_once",
              counts == [(6, 6, 0), (12, 12, 0)] and all(right),
              {"opened_files_asked": counts, "right": right})

    # ----- D -----
    outside = []
    real_lookup = uuids.get_object_by_uuid

    def lookup(uid):
        if not uuids._index.depth:
            outside.append(uid)
        return real_lookup(uid)

    uuids.get_object_by_uuid = lookup
    try:
        poll = bpy.types.SOLVER_OT_recapture_all_deformations.poll
        offered = poll(bpy.context)
        bpy.data.objects[0].modifiers.new("Bend", "SIMPLE_DEFORM")
        offered_now = poll(bpy.context)
        for name in ("remove_velocity_keyframe", "remove_collision_window"):
            getattr(bpy.types, "OBJECT_OT_" + name).poll(bpy.context)
    finally:
        uuids.get_object_by_uuid = real_lookup
    dh.record("D_polls_look_up_in_one_walk",
              outside == [] and not offered and offered_now,
              {"outside": len(outside), "offered": [bool(offered), bool(offered_now)]})

    # ----- E -----
    placed = []
    real_within = pc2.is_within

    def within(path, root):
        placed.append(path)
        return real_within(path, root)

    pc2.is_within = within
    try:
        bpy.ops.wm.save_mainfile()
    finally:
        pc2.is_within = real_within
    dh.record("E_later_saves_place_no_cache", placed == [], {"placed": len(placed)})

    # ----- F -----
    pin_ops = imp(".ui.dynamics.pin_ops")
    groups_mod = imp(".models.groups")
    walks = []

    def walking(module, name):
        real = getattr(module, name)

        def wrapper(*args, **kw):
            walks.append(name)
            return real(*args, **kw)
        setattr(module, name, wrapper)
        return lambda: setattr(module, name, real)

    undo_count = [walking(uuids, "_get_vg_indices"),
                  walking(pin_ops, "get_vertices_in_group")]
    first_scene = bpy.context.scene
    other = bpy.data.scenes.new("Other")
    other.collection.objects.link(bpy.data.objects["Sheet01"])
    window.scene = other
    api.create_group("Second", "SHELL").add("Sheet01")
    group2 = next(iter(groups_mod.iterate_active_object_groups(other)))
    ob = bpy.data.objects["Sheet01"]
    item = group2.pin_vertex_groups.add()
    item.name = groups_mod.encode_vertex_group_identifier("Sheet01", "made")
    item.object_uuid = uuids.get_object_uuid(ob)
    window.scene = first_scene
    group = next(iter(groups_mod.iterate_active_object_groups(first_scene)))
    made = []
    walks.clear()
    with bpy.context.temp_override(window=window, area=area, region=region):
        for chosen in ((7, 2, 9, 4), (3, 11)):
            edit("Sheet01")
            bm = bmesh.from_edit_mesh(ob.data)
            for v in bm.verts:
                v.select_set(v.index in chosen)
            bm.select_flush_mode()
            bmesh.update_edit_mesh(ob.data)
            bpy.ops.object.create_pin_vertex_group(group_index=0, vg_name="made")
            bpy.ops.object.mode_set(mode="OBJECT")
            read = list(walks)
            pin = next(p for p in group.pin_vertex_groups if groups_mod.decode_vertex_group_identifier(p.name)[1] == "made"
                       and p.object_uuid == uuids.get_object_uuid(ob))
            index = ob.vertex_groups["made"].index
            members = [v.index for v in ob.data.vertices
                       if any(g.group == index for g in v.groups)]
            true_hash = str(uuids.compute_vg_hash(ob, "made"))
            made.append((read, members == sorted(chosen),
                         pin.vg_hash == true_hash == item.vg_hash))
            walks.clear()
        dh.record("F_create_pin_reads_no_member_back",
                  made == [([], True, True)] * 2, {"made": made})

        # ----- G -----
        group.pin_vertex_groups_index = next(
            i for i, p in enumerate(group.pin_vertex_groups) if p == pin)
        edit("Sheet01")

        def chosen_now():
            bm = bmesh.from_edit_mesh(ob.data)
            return [v.index for v in bm.verts if v.select]

        bm = bmesh.from_edit_mesh(ob.data)
        for v in bm.verts:
            v.select_set(v.index == 6)
        bm.select_flush_mode()
        ob.vertex_groups.active_index = ob.vertex_groups["made"].index
        bpy.ops.object.vertex_group_assign()
        bpy.ops.mesh.select_all(action="DESELECT")
        walks.clear()
        bpy.ops.object.select_pin_vertices(group_index=0)
        selected = chosen_now()
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.object.deselect_pin_vertices(group_index=0)
        kept = chosen_now()
        bpy.ops.object.mode_set(mode="OBJECT")
        dh.record("G_pin_select_reads_the_edit_mesh",
                  walks == [] and selected == [3, 6, 11]
                  and not set(kept) & {3, 6, 11},
                  {"walks": walks, "selected": selected, "kept": kept})
    for back in undo_count:
        back()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
