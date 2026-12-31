# File: scenarios/bl_overlay_redraw_work.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The work a viewport redraw, a played-back frame and a depsgraph update do,
# counted, and the drawn result checked after every way of changing what it
# is drawn from.
#
#   A. members_read_once_across_frames: the pin dots are rebuilt on every
#      frame, and each mesh's vertex groups are read once, not once a frame.
#   B. membership_edits_are_drawn: after each kind of edit of a pinned group
#      (add, remove, reorder, a BMesh written back, edit-mode assign, a new
#      mesh, undo, redo, an object hidden from the view layer), with and
#      without an explicit update before the frame changes, the dots are
#      exactly the group's members.
#   C. orbit_uploads_no_points: a view change that keeps every dot in front of
#      the camera uploads no point batch; one that puts some behind it uploads
#      the ones in front.
#   D. lookups_do_not_grow_with_objects: the deferred cleanup, the stitch test
#      and a panel redraw look no assigned object up by UUID, however many
#      objects a group holds.
#   E. a_pin_is_looked_up_for_its_own_object: the pin overlay looks a pin up
#      once, not once for every object of its group.
#   F. previews_are_built_from_arrays: velocity and arrow overlays hand the
#      GPU arrays, with one triangle per fanned face corner.
#   G. a_sewn_piece_is_read_once: the stitch lines read a piece once however many
#      pairs it is in, make their triangles in one go, and the line of held edges
#      looks at no piece that nothing holds.
#
# Pure UI scenario: no server, no solver, no transfer.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)

# NOT ON WINDOWS, WHICH RUNS THE RIG HEADLESS: there is no window to draw the
# overlay in, and a background Blender keeps no undo history.
PLATFORMS = ("linux", "darwin")


_DRIVER_TEMPLATE = r"""
import bmesh, bpy, traceback
import numpy as np
from mathutils import Euler
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    api = __import__(pkg + ".ops.api", fromlist=["solver"]).solver
    groups_mod = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    uuids = __import__(pkg + ".core.uuid_registry", fromlist=["get_object_by_uuid"])
    overlay = __import__(pkg + ".ui.dynamics.overlay", fromlist=["_overlay_cache"])
    pins = __import__(pkg + ".ui.dynamics.overlay_geometry.pins", fromlist=["_build_pin_data"])
    operations = __import__(pkg + ".ui.dynamics.overlay_geometry.operations", fromlist=["x"])
    previews = __import__(pkg + ".ui.dynamics.overlay_geometry.previews", fromlist=["x"])
    group_ops = __import__(pkg + ".ui.dynamics.group_ops", fromlist=["_apply_cleanup"])
    panels = __import__(pkg + ".ui.dynamics.panels", fromlist=["group_has_stitch"])
    utils = __import__(pkg + ".core.utils", fromlist=["get_category_name"])

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    counts = {}

    def counted(module, name):
        real = getattr(module, name)

        def wrapper(*args, **kwargs):
            counts[name] = counts.get(name, 0) + 1
            return real(*args, **kwargs)
        setattr(module, name, wrapper)
        return real

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region_3d = area.spaces.active.region_3d
    area.spaces.active.show_region_ui = True

    def redraw():
        for a in window.screen.areas:
            a.tag_redraw()
        bpy.ops.wm.redraw_timer(type="DRAW_WIN_SWAP", iterations=1)

    def grid(name, location):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4,
                                        location=location)
        ob = bpy.context.active_object
        ob.name = name
        return ob

    cloth = api.create_group("Cloth", "SHELL")
    sheets = []
    for i in range(2):
        ob = grid("Sheet%d" % i, (i * 3.0, 0.0, 0.0))
        ob.vertex_groups.new(name="other").add([20], 1.0, "REPLACE")
        ob.vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
        cloth.add(ob.name)
        cloth.create_pin(ob.name, "pin")
        sheets.append(ob)
    sheet = sheets[0]
    scene = bpy.context.scene
    state = groups_mod.get_addon_data(scene).state

    def expected(ob):
        index = ob.vertex_groups["pin"].index
        return sorted(
            tuple(round(c, 4) for c in ob.matrix_world @ v.co)
            for v in ob.data.vertices
            if any(g.group == index for g in v.groups))

    def drawn(ob):
        lo, hi = ob.location.x - 1.5, ob.location.x + 1.5
        return sorted(
            tuple(round(c, 4) for c in dot[0])
            for dot in overlay._overlay_cache["pin_data"]
            if lo < dot[0][0] < hi)

    # ----- A -----
    bpy.context.view_layer.update()
    redraw()
    counted(pins, "_vertex_group_members")
    pins._object_dots.clear()
    state.overlay_version += 1
    redraw()
    first = counts.pop("_vertex_group_members", 0)
    for frame in (2, 3, 4):
        scene.frame_set(frame)
        redraw()
    later = counts.pop("_vertex_group_members", 0)
    check("A_members_read_once_across_frames",
          first == len(sheets) and later == 0
          and all(drawn(ob) == expected(ob) for ob in sheets),
          {"first_build": first, "three_more_frames": later})

    # ----- B -----
    rows = {}
    frame = [10]

    def bmesh_write():
        bm = bmesh.new()
        bm.from_mesh(sheet.data)
        layer = bm.verts.layers.deform.verify()
        bm.verts.ensure_lookup_table()
        bm.verts[12][layer][sheet.vertex_groups["pin"].index] = 1.0
        bm.to_mesh(sheet.data)
        bm.free()

    def edit_assign():
        bpy.ops.object.select_all(action="DESELECT")
        bpy.context.view_layer.objects.active = sheet
        sheet.select_set(True)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        sheet.vertex_groups.active_index = sheet.vertex_groups["pin"].index
        bpy.ops.object.vertex_group_assign()
        bpy.ops.object.mode_set(mode="OBJECT")

    def reorder():
        bpy.context.view_layer.objects.active = sheet
        sheet.vertex_groups.active_index = sheet.vertex_groups["pin"].index
        bpy.ops.object.vertex_group_move(direction="UP")

    def new_mesh():
        data = sheet.data.copy()
        for v in data.vertices:
            v.co.z += 0.25
        sheet.data = data

    edits = [
        ("add", lambda: sheet.vertex_groups["pin"].add([5, 6], 1.0, "REPLACE")),
        ("remove", lambda: sheet.vertex_groups["pin"].remove([0])),
        ("reorder", reorder),
        ("bmesh", bmesh_write),
        ("new_mesh", new_mesh),
        ("remove_again", lambda: sheet.vertex_groups["pin"].remove([5])),
        ("edit_assign", edit_assign),
    ]
    for number, (label, edit) in enumerate(edits):
        redraw()
        edit()
        if number % 2:
            bpy.context.view_layer.update()
        frame[0] += 1
        scene.frame_set(frame[0])
        redraw()
        rows[label] = drawn(sheet) == expected(sheet)

    bpy.ops.ed.undo_push(message="before")
    sheet.vertex_groups["pin"].remove(list(range(len(sheet.data.vertices))))
    sheet.vertex_groups["pin"].add([7], 1.0, "REPLACE")
    bpy.ops.ed.undo_push(message="after")
    redraw()
    rows["before_undo"] = drawn(sheet) == expected(sheet)
    after = expected(sheet)
    bpy.ops.ed.undo()
    sheet = bpy.data.objects["Sheet0"]
    sheets = [sheet, bpy.data.objects["Sheet1"]]
    scene = bpy.context.scene
    state = groups_mod.get_addon_data(scene).state
    redraw()
    rows["undo"] = drawn(sheet) == expected(sheet) and expected(sheet) != after
    bpy.ops.ed.redo()
    sheet = bpy.data.objects["Sheet0"]
    sheets = [sheet, bpy.data.objects["Sheet1"]]
    scene = bpy.context.scene
    state = groups_mod.get_addon_data(scene).state
    redraw()
    rows["redo"] = drawn(sheet) == expected(sheet) == after

    sheet.hide_viewport = True
    bpy.context.view_layer.update()
    sheet.vertex_groups["pin"].add([9], 1.0, "REPLACE")
    scene.frame_set(40)
    redraw()
    rows["hidden"] = drawn(sheet) == expected(sheet)
    sheet.hide_viewport = False
    bpy.context.view_layer.update()
    redraw()
    rows["shown"] = drawn(sheet) == expected(sheet)
    check("B_membership_edits_are_drawn", all(rows.values()), rows)

    # ----- C -----
    uploads = []
    real_batch = overlay.batch_for_shader

    def recording(shader, primitive, data):
        uploads.append(len(data["pos"]))
        return real_batch(shader, primitive, data)

    overlay.batch_for_shader = recording
    region_3d.view_perspective = "PERSP"
    region_3d.view_location = (1.5, 0.0, 0.0)
    region_3d.view_rotation = Euler((0.0, 0.0, 0.0)).to_quaternion()
    region_3d.view_distance = 30.0
    region_3d.update()
    redraw()
    uploads.clear()
    for _ in range(4):
        region_3d.view_rotation.rotate(Euler((0.02, 0.01, 0.03)))
        region_3d.update()
        redraw()
    orbit_uploads = list(uploads)
    # From inside the first sheet, looking along +X: its dots at x < 0 and
    # the eye are behind the camera, the second sheet's are in front.
    uploads.clear()
    region_3d.view_location = (1.5, 0.0, 0.0)
    region_3d.view_rotation = Euler((1.5707963, 0.0, -1.5707963)).to_quaternion()
    region_3d.view_distance = 1.5
    region_3d.update()
    redraw()
    clip = region_3d.window_matrix @ region_3d.view_matrix
    total = len(overlay._overlay_cache["pin_data"])
    front = sum(
        1 for dot in overlay._overlay_cache["pin_data"]
        if (clip @ dot[0].to_4d()).w > 0)
    overlay.batch_for_shader = real_batch
    check("C_orbit_uploads_no_points",
          orbit_uploads == [] and 0 < front < total and sum(uploads) == front,
          {"orbit": orbit_uploads, "behind": uploads, "front": front,
           "total": total})

    # ----- D -----
    real_lookup = counted(uuids, "get_object_by_uuid")
    static = api.create_group("Static", "STATIC")
    lookups = []
    category = utils.get_category_name()
    redraw()
    for region in area.regions:
        if region.type == "UI":
            region.active_panel_category = category
    made = 0
    # Both past the rows the object list shows, each of which looks its own
    # object up.
    for size in (8, 16):
        while made < size:
            ob = grid("Collider%d" % made, (made * 3.0, 6.0, 0.0))
            static.add(ob.name)
            made += 1
        bpy.context.view_layer.update()
        redraw()
        counts.clear()
        group_ops._cleanup_scheduled = True
        group_ops._apply_cleanup()
        cleanup = counts.pop("get_object_by_uuid", 0)
        for i in range(8):
            group = getattr(groups_mod.get_addon_data(scene), "object_group_%d" % i)
            if group.active:
                panels.group_has_stitch(group)
        stitch = counts.pop("get_object_by_uuid", 0)
        redraw()
        panel = counts.pop("get_object_by_uuid", 0)
        lookups.append((cleanup, stitch, panel))
    uuids.get_object_by_uuid = real_lookup
    check("D_lookups_do_not_grow_with_objects",
          lookups[0] == lookups[1] and lookups[0][:2] == (0, 0),
          {"cleanup_stitch_panel_at_8_and_16": lookups})

    # ----- E -----
    real_resolve_pin = counted(uuids, "resolve_pin")
    counts.clear()
    pins._object_dots.clear()
    pins._build_pin_data(scene, bpy.context.evaluated_depsgraph_get())
    resolved = counts.pop("resolve_pin", 0)
    uuids.resolve_pin = real_resolve_pin
    check("E_a_pin_is_looked_up_for_its_own_object", resolved == len(sheets),
          {"resolve_pin": resolved, "pins": len(sheets), "objects": len(sheets)})

    # ----- F -----
    data = groups_mod.get_addon_data(scene)
    group = next(
        g for g in (getattr(data, "object_group_%d" % i) for i in range(8))
        if g.active and g.object_type == "SHELL")
    group.preview_velocity = True
    for assigned in group.assigned_objects:
        kf = assigned.velocity_keyframes.add()
        kf.frame = scene.frame_current
        kf.enable_translational = True
        kf.speed = 2.0
        kf.direction = (1.0, 0.0, 0.0)
    pin_op = group.pin_vertex_groups[0].operations.add()
    pin_op.op_type = "MOVE_BY"
    pin_op.delta = (0.0, 0.0, 1.0)
    pin_op.show_overlay = True
    handed = []

    def keeping(shader, primitive, content):
        handed.append(content["pos"])
        return real_batch(shader, primitive, content)

    previews.batch_for_shader = keeping
    operations.batch_for_shader = keeping
    previews._build_velocity_arrow_batches(scene, 10.0)
    faces = sum(len(p.vertices) - 2 for p in sheets[0].data.polygons)
    fills = [p for p in handed if len(p) == 3 * faces]
    fill_arrays = len(fills) == len(sheets) and all(
        isinstance(p, np.ndarray) for p in fills)
    handed.clear()
    operations._build_operation_batches(
        scene, bpy.context.evaluated_depsgraph_get(), 10.0)
    pinned = len(expected(bpy.data.objects[group.assigned_objects[0].name]))
    arrows = [(type(p).__name__, len(p)) for p in handed]
    previews.batch_for_shader = real_batch
    operations.batch_for_shader = real_batch
    check("F_previews_are_built_from_arrays",
          fill_arrays and arrows == [("ndarray", 30 * pinned)],
          {"fills": len(fills), "faces": faces, "arrows": arrows,
           "pinned": pinned})

    # ----- G -----
    seams = __import__(pkg + ".mesh_ops.seam_ops", fromlist=["add_seam"])
    hold_ops = __import__(pkg + ".mesh_ops.hold_ops", fromlist=["slots"])
    chain = [grid("Sewn%d" % i, (i * 2.1, -6.0, 0.0)) for i in range(4)]
    for ob in chain:
        cloth.add(ob.name)
    bpy.context.view_layer.update()
    side = round(len(chain[0].data.vertices) ** 0.5)
    right = [j * side + side - 1 for j in range(side)]
    left = [j * side for j in range(side)]
    for one, other in zip(chain, chain[1:]):
        seams.add_seam(scene, one, right, other, left)
    names = ("_overlay_object_points", "_segment_tris")
    real = [counted(pins, name) for name in names] + [counted(hold_ops, "slots")]
    counts.clear()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    _batches, dots = pins._build_snap_batches(scene, depsgraph)
    pins._build_hold_batches(scene, depsgraph, state.overlay_version)
    seen = dict(counts)
    for name, was in zip(names, real):
        setattr(pins, name, was)
    hold_ops.slots = real[2]
    check("G_a_sewn_piece_is_read_once",
          seen == {"_overlay_object_points": len(chain), "_segment_tris": 1},
          {"counts": seen, "pieces": len(chain), "pairs": len(chain) - 1})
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
