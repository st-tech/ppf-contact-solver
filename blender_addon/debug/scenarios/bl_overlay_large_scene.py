# File: scenarios/bl_overlay_large_scene.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a draw, a panel and a dropdown do on a large scene, counted: none of it
# may hold the UI for a time that grows without bound.
#
#   A. members_are_read_in_slices: a draw reads at most one slice of a mesh's
#      vertex groups, a timer reads the rest a slice a tick, and the dots then
#      are those of a read made in one go. Where there is a window the draws
#      and ticks are Blender's own, and another timer runs between the ticks.
#   B. a_change_under_the_read_is_drawn: a group edited while its mesh is
#      being read is drawn as edited.
#   C. lists_do_not_scan_the_file_per_object: the assigned-object dropdowns,
#      the statistics rows and a panel redraw look objects up in one walk of
#      the file, not one scan of it per object.
#   D. the_one_walk_answers_as_the_scan_does: present, missing, renamed,
#      deleted, shared and linked identities.
#   E. rod_edges_are_thickened_in_one_call: the rod overlay does one thicken
#      call per color however many rods there are, over every edge, and none
#      for rods shown through their Wireframe modifier.
#
# Pure UI scenario: no server, no solver, no transfer. Headless, the slices are
# driven by hand and no panel is drawn.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import bpy, os, tempfile, traceback
import numpy as np
result.setdefault("errors", [])
result.setdefault("checks", {})

SLICE = 64


def check(name, ok, details=None):
    result["checks"][name] = {"ok": bool(ok), "details": details or {}}


def module(name):
    return __import__(pkg + "." + name, fromlist=["x"])


def flow():
    api = module("ops.api").solver
    groups_mod = module("models.groups")
    uuids = module("core.uuid_registry")
    overlay = module("ui.dynamics.overlay")
    pins = module("ui.dynamics.overlay_geometry.pins")
    object_group = module("ui.object_group")
    statistics = module("ui.dynamics.statistics")
    utils = module("core.utils")
    windowed = not bpy.app.background

    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)

    def grid(name, location, cuts):
        bpy.ops.mesh.primitive_grid_add(
            x_subdivisions=cuts, y_subdivisions=cuts, location=location)
        ob = bpy.context.active_object
        ob.name = name
        return ob

    cloth = api.create_group("Cloth", "SHELL")
    sheet = grid("Sheet", (0.0, 0.0, 0.0), 19)
    count = len(sheet.data.vertices)
    pinned = sheet.vertex_groups.new(name="pin")
    pinned.add(list(range(0, count, 2)), 1.0, "REPLACE")
    cloth.add(sheet.name)
    cloth.create_pin(sheet.name, "pin")
    bpy.context.view_layer.update()
    scene = bpy.context.scene
    state = groups_mod.get_addon_data(scene).state

    def depsgraph():
        return bpy.context.evaluated_depsgraph_get()

    def dots(points):
        return sorted(
            tuple(round(c, 4) for c in dot[0]) for dot in points)

    def expected():
        index = sheet.vertex_groups["pin"].index
        return sorted(
            tuple(round(c, 4) for c in sheet.matrix_world @ v.co)
            for v in sheet.data.vertices
            if any(g.group == index for g in v.groups))

    # ----- A, B -----
    reader = pins._members
    real_read = pins._vertex_group_members
    real_tick = pins._read_members_tick
    reads = []
    beats = [0]

    def read(mesh, start=0, stop=None, members=None):
        reads.append((
            (len(mesh.vertices) if stop is None else stop) - start,
            ticking[0], beats[0]))
        return real_read(mesh, start, stop, members)

    ticking = [False]

    def tick():
        ticking[0] = True
        try:
            return real_tick()
        finally:
            ticking[0] = False

    def beat():
        beats[0] += 1
        return 0.001

    def redraw():
        # A draw on Blender's own schedule where there is a window.
        for window in bpy.context.window_manager.windows:
            for area in window.screen.areas:
                area.tag_redraw()

    def stop_timer():
        if bpy.app.timers.is_registered(pins._read_members_tick):
            bpy.app.timers.unregister(pins._read_members_tick)

    pins._vertex_group_members = read
    pins._read_members_tick = tick
    saved = (reader.draw_slice, reader.tick_slice, reader.mesh_cost)
    reader.draw_slice = reader.tick_slice = SLICE
    reader.mesh_cost = 1
    bpy.app.timers.register(beat)

    def read_through(edit_at=None):
        # Draw and tick until the dots are read, running `edit_at` once the
        # read has begun. Returns the dots drawn.
        edited = False
        seen = None
        drawn = None
        for _ in range(4000):
            if windowed:
                yield 0.005
                drawn = overlay._overlay_cache["pin_data"]
                seen = overlay._overlay_cache["members_epoch"]
            elif seen != pins.members_epoch():
                # The draw Blender would make: the first one, and each the
                # reader asks for.
                reread, seen = seen is None, pins.members_epoch()
                pins.begin_members_draw(reread=reread)
                drawn = pins._build_pin_data(scene, depsgraph(), defer=True)
                stop_timer()
            elif reader.jobs:
                tick()
                stop_timer()
            if reads and edit_at and not edited:
                edit_at()
                edited = True
                if windowed:
                    redraw()
                else:
                    seen = -1
                continue
            if reads and not reader.jobs and seen == pins.members_epoch():
                return drawn
        raise AssertionError("the read never finished")

    try:
        reads.clear()
        pins.forget_memberships()
        state.overlay_version += 1
        redraw()
        drawn = yield from read_through()
        by_draw = [n for n, in_tick, _ in reads if not in_tick]
        by_tick = [(n, seen) for n, in_tick, seen in reads if in_tick]
        ticks_needed = (count - SLICE + SLICE - 1) // SLICE
        check("A_members_are_read_in_slices",
              dots(drawn) == expected()
              and by_draw and max(by_draw) <= SLICE
              and len(by_tick) >= ticks_needed
              and max(n for n, _ in by_tick) <= SLICE
              and (not windowed
                   or len({seen for _, seen in by_tick}) == len(by_tick)),
              {"vertices": count, "by_draw": by_draw,
               "ticks": len(by_tick), "needed": ticks_needed,
               "windowed": windowed, "dots": len(drawn),
               "expected": len(expected())})

        def edit():
            sheet.vertex_groups["pin"].add([1, 3, 5], 1.0, "REPLACE")
            sheet.vertex_groups["pin"].remove([0])
            bpy.context.view_layer.update()

        before = expected()
        reads.clear()
        pins.forget_memberships()
        state.overlay_version += 1
        redraw()
        drawn = yield from read_through(edit_at=edit)
        check("B_a_change_under_the_read_is_drawn",
              before != expected() and dots(drawn) == expected(),
              {"dots": len(drawn), "expected": len(expected()),
               "slices": len(reads)})
    finally:
        reader.draw_slice, reader.tick_slice, reader.mesh_cost = saved
        pins._vertex_group_members = real_read
        pins._read_members_tick = real_tick
        stop_timer()
        bpy.app.timers.unregister(beat)

    # ----- C -----
    scans = []

    class Counting(dict):
        def get(self, *args):
            scans.append(args[0])
            return super().get(*args)

    real_cache = uuids._cache
    uuids._cache = Counting(real_cache)
    static = api.create_group("Static", "STATIC")
    made = 0
    rows = []
    try:
        for size in (8, 16):
            while made < size:
                ob = grid("Collider%d" % made, (made * 3.0, 6.0, 0.0), 2)
                static.add(ob.name)
                made += 1
            bpy.context.view_layer.update()
            data = groups_mod.get_addon_data(scene)
            group = next(
                g for g in (getattr(data, "object_group_%d" % i)
                            for i in range(8))
                if g.active and g.object_type == "STATIC")
            scans.clear()
            items = object_group._build_assigned_object_enum_items(group)
            enum_scans = len(scans)
            scans.clear()
            groups_mod.get_vertex_group_items(group, None)
            vg_scans = len(scans)
            scans.clear()
            statistics._assigned_objects(scene)
            stat_scans = len(scans)
            panel_scans = None
            if windowed:
                window = bpy.context.window_manager.windows[0]
                area = next(a for a in window.screen.areas
                            if a.type == "VIEW_3D")
                area.spaces.active.show_region_ui = True
                redraw()
                yield 0.3
                for region in area.regions:
                    if region.type == "UI":
                        region.active_panel_category = utils.get_category_name()
                redraw()
                yield 0.3
                scans.clear()
                redraw()
                yield 0.3
                panel_scans = len(scans)
            listed = [i[1] for i in items]
            rows.append({
                "objects": size, "enum": enum_scans, "vertex_groups": vg_scans,
                "statistics": stat_scans, "panel": panel_scans,
                "listed": sum(1 for n in listed if n.startswith("Collider"))})
    finally:
        uuids._cache = real_cache
    check("C_lists_do_not_scan_the_file_per_object",
          all(row["enum"] == row["vertex_groups"] == row["statistics"] == 0
              and row["listed"] == row["objects"] for row in rows)
          and rows[0]["panel"] == rows[1]["panel"],
          {"rows": rows})

    # ----- D -----
    colliders = [bpy.data.objects["Collider%d" % i] for i in range(6)]
    ids = {ob.name: uuids.get_object_uuid(ob) for ob in colliders}
    wanted = list(ids.values()) + ["no-such-identity"]
    colliders[0].name = "Renamed"
    bpy.data.objects.remove(colliders[1])
    colliders[3][uuids._OBJ_UUID_KEY] = ids["Collider2"]
    # A linked object that carries the identity of a local one, and one whose
    # identity no local object has.
    folder = tempfile.mkdtemp()
    library = os.path.join(folder, "library.blend")
    bpy.data.libraries.write(library, {colliders[4], colliders[5]})
    bpy.data.objects.remove(colliders[5])
    with bpy.data.libraries.load(library, link=True) as (source, into):
        into.objects = list(source.objects)
    for ob in into.objects:
        bpy.context.scene.collection.objects.link(ob)
    bpy.context.view_layer.update()

    def named(ob):
        return None if ob is None else (ob.name, ob.library is not None)

    answers = {}
    for uid in wanted:
        uuids._cache.clear()
        scanned = named(uuids.get_object_by_uuid(uid))
        uuids._cache.clear()
        with uuids.object_index():
            walked = named(uuids.get_object_by_uuid(uid))
        answers[uid] = (scanned, walked)
    with uuids.object_index():
        kept = uuids.index_memo("k", lambda: [1])
        again = uuids.index_memo("k", lambda: [2])
    fresh = uuids.index_memo("k", lambda: [3])
    check("D_the_one_walk_answers_as_the_scan_does",
          all(a == b for a, b in answers.values())
          and answers[ids["Collider0"]][1] == ("Renamed", False)
          and answers[ids["Collider1"]][1] is None
          and answers[ids["Collider5"]][1] == ("Collider5", True)
          and answers[ids["Collider4"]][1] == ("Collider4", False)
          and (kept, again, fresh) == ([1], [1], [3]),
          {"answers": {k: str(v) for k, v in answers.items()}})

    # ----- E -----
    rods = api.create_group("Rods", "ROD")
    real_gpu, real_batch = pins.gpu, pins.batch_for_shader
    real_thicken = pins._lines_to_tris
    thickened = []
    batches = []

    class Gpu:
        class shader:
            @staticmethod
            def from_builtin(name):
                return name

    def thicken(starts, ends, thickness):
        thickened.append(len(starts))
        return real_thicken(starts, ends, thickness)

    def batch(shader, kind, data):
        batches.append(np.asarray(data["pos"], dtype=np.float32))
        return kind

    pins.gpu, pins.batch_for_shader = Gpu, batch
    pins._lines_to_tris = thicken
    made = []
    rows = []
    try:
        for size in (3, 9):
            while len(made) < size:
                i = len(made)
                mesh = bpy.data.meshes.new("Rod%d" % i)
                mesh.from_pydata(
                    [(i, 0.0, 0.0), (i, 1.0, 0.5 * i), (i, 2.0, 0.0)],
                    [(0, 1), (1, 2)], [])
                ob = bpy.data.objects.new("Rod%d" % i, mesh)
                bpy.context.scene.collection.objects.link(ob)
                rods.add(ob.name)
                made.append(ob.name)
            live = next(
                g for g in (getattr(groups_mod.get_addon_data(scene),
                                    "object_group_%d" % i) for i in range(8))
                if g.active and g.object_type == "ROD")
            live.show_overlay_color = True
            counts = []
            for wired in (True, False):
                for name in made:
                    ob = bpy.data.objects[name]
                    for m in list(ob.modifiers):
                        ob.modifiers.remove(m)
                    if wired:
                        ob.modifiers.new("Wire", "WIREFRAME")
                bpy.context.view_layer.update()
                thickened.clear()
                batches.clear()
                pins._build_rod_batches(scene, depsgraph())
                counts.append((list(thickened), len(batches)))
            corners = []
            for name in made:
                ob = bpy.data.objects[name]
                world = [ob.matrix_world @ v.co for v in ob.data.vertices]
                for edge in ob.data.edges:
                    a, b = edge.vertices
                    tris, _ = real_thicken(
                        np.array([tuple(world[a])], dtype=np.float32),
                        np.array([tuple(world[b])], dtype=np.float32), 0.003)
                    corners.append(tris.reshape(-1, 3))
            corners = np.concatenate(corners)
            rows.append({
                "rods": size, "wired": counts[0], "bare": counts[1],
                "same": bool(len(batches) == 1
                             and np.array_equal(batches[0], corners))})
    finally:
        pins.gpu, pins.batch_for_shader = real_gpu, real_batch
        pins._lines_to_tris = real_thicken
    check("E_rod_edges_are_thickened_in_one_call",
          all(row["wired"] == ([], 0)
              and row["bare"] == ([2 * row["rods"]], 1)
              and row["same"] for row in rows),
          {"rows": rows})


def failed(exc):
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())


steps = flow()


def drive():
    try:
        return next(steps)
    except StopIteration:
        return None
    except Exception as exc:
        failed(exc)
        return None


try:
    if bpy.app.background:
        for _ in steps:
            pass
    else:
        DEFERRED = drive
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
