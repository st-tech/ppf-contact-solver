# File: scenarios/bl_large_scene_reads.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What a redraw, a tick and a move of the pointer read in a scene of many objects.
#
# A lookup by name walks Blender's object list, so one lookup per object grows with
# the square of the scene: at 2000 shells the Multi-Pass Cloth box took 0.9 s of each
# redraw and Tailor mode 0.26 s of every half second. This counts the lookups for 6
# objects and for 24 instead of timing them. No solver runs.
#
# Subtests:
#   A. lookups_do_not_grow: the Solver panel with two passes and its list, the
#      Statistics panel, a tick of Tailor mode and the rows of an Objects node look up
#      as many objects by name for 24 objects as for 6.
#   B. rays_near_the_pointer: a move of Fasten or Tack casts a ray at the pieces near
#      it, and finds what a ray at every piece finds: turned, scaled, mirrored,
#      parented, deformed, animated and hidden ones too.
#   C. chosen_object: the object of the velocity and collision window lists is the one
#      the dropdown shows: never chosen, chosen, excluded, and gone.
#   D. capture_poll: Re-capture All answers for the pins as the list of them does.
#   E. rows_missing: a row of an Objects node is missing when the scene has no such
#      object, one row or many.
#   F. pieces_follow: a tick of Tailor mode sees a piece that was renamed, moved,
#      hidden, shown and deleted, and the lists of the passes one that was excluded.
#   G. choice_reads_no_list: a button that asks for that object does not list the
#      group, and a pin dropdown asked twice in one draw lists its vertex groups once.

from __future__ import annotations

from . import _mcp_lib as ml
from . import _runner as r

NEEDS_BLENDER = True

# Reads the scene; the solver steps nothing.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import importlib
import random
import sys
import traceback
from mathutils import Euler, Vector

mod = lambda name: importlib.import_module(pkg + "." + name)
groups = mod("models.groups")
uuids = mod("core.uuid_registry")
fasten = mod("mesh_ops.fasten_ops")
refine = mod("mesh_ops.refine_ops")
mode = mod("ui.dynamics.tailor_mode")
utils = mod("ui.dynamics.utils")
captures = mod("ui.dynamics.pin_capture_ops")
lists = mod("ui.dynamics.ui_lists")
stats = mod("ui.dynamics.statistics")
solver_ui = mod("ui.solver")
trees = mod("nodes.tree")
pickers = mod("nodes.pickers")
api = mod("ops.api").solver
scene = bpy.context.scene
state = groups.get_addon_data(scene).state
OBJECTS = {type(bpy.data.objects), type(scene.objects)}


class Layout:
    alerts = []
    rows = ()

    def template_list(self, name, *args, **kwargs):
        # Blender draws the rows of a list within the draw of its panel.
        for obj in Layout.rows if name == "SOLVER_UL_RefineObjects" else ():
            lists.SOLVER_UL_RefineObjects.draw_item(
                Self(), bpy.context, Layout(), scene, obj, 0, state, "refine_objects_index", 0)

    def __getattr__(self, name):
        return lambda *args, **kwargs: Layout()

    def __setattr__(self, name, value):
        if name == "alert":
            Layout.alerts.append(value)

    def panel(self, *args, **kwargs):
        return Layout(), Layout()


class Self:
    layout = Layout()


def lookups(fn):
    # How often *fn* asks a collection of objects for a name, and what it returns.
    seen = [0]

    def watch(_frame, event, arg):
        if event == "c_call" and getattr(arg, "__name__", "") == "get":
            home = arg.__self__
            if isinstance(home, bpy.types.bpy_prop_collection) and len(home) and isinstance(
                    next(iter(home)), bpy.types.Object):
                seen[0] += 1

    sys.setprofile(watch)
    try:
        got = fn()
    finally:
        sys.setprofile(None)
    return seen[0], got


def sheets(count):
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    made = []
    for i in range(count):
        mesh = bpy.data.meshes.new("S")
        mesh.from_pydata([(x, y, 0.0) for y in range(3) for x in range(3)], [],
                         [(y * 3 + x, y * 3 + x + 1, y * 3 + x + 4, y * 3 + x + 3) for y in range(2) for x in range(2)])
        uv = mesh.uv_layers.new(name="UVMap").uv
        uv.foreach_set("vector", [c for loop in mesh.loops for c in mesh.vertices[loop.vertex_index].co.xy])
        obj = bpy.data.objects.new("S%02d" % i, mesh)
        scene.collection.objects.link(obj)
        obj.location = 2.5 * (i % 5), 2.5 * (i // 5), 0.0
        made.append(obj)
    group = api.create_group("Cloth", "SHELL")
    group.add(*[obj.name for obj in made])
    bpy.context.view_layer.update()
    return made


def cloth():
    return next(g for g in groups.iterate_active_object_groups(scene) if len(g.assigned_objects))


try:
    state.show_passes = True
    state.run_passes = 2
    tree = bpy.data.node_groups.new("G", trees.TREE_ID)
    node = tree.nodes.new(trees.NODE_PREFIX + "objects")
    node.show_all_rows = True
    asked = {}
    for count in (6, 24):
        api.clear()
        made = sheets(count)
        session = mode.TailorSession(scene)
        with trees.writing():
            pickers.set_names(node, [obj.name for obj in made])

        def passes():
            Layout.rows = made
            try:
                solver_ui.SOLVER_PT_SolverPanel.draw(Self(), bpy.context)
            finally:
                Layout.rows = ()

        for what, call in (("passes", passes), ("wanted", lambda: refine.wanted(scene)),
                           ("statistics", lambda: stats.STATISTICS_PT_Statistics.draw(Self(), bpy.context)),
                           ("tick", session.sync), ("node", lambda: node.draw_rows(bpy.context, Layout()))):
            asked.setdefault(what, []).append(lookups(call)[0])
    mcp_check(result, "A_lookups_do_not_grow", all(many <= few + 2 for few, many in asked.values()), asked)

    # ----- C ---------------------------------------------------------
    group = cloth()
    row = {}
    for attr in ("velocity_object_selection", "collision_window_object_selection"):
        shown = lambda: getattr(group, attr)
        read = lambda: getattr(utils.get_assigned_by_selection_uuid(group, attr), "uuid", "NONE")
        seen = {"never": (shown(), read())}
        third = group.assigned_objects[2]
        setattr(group, attr, third.uuid)
        seen["chosen"] = (shown(), read())
        third.included = False
        seen["excluded"] = (shown(), read())
        third.included = True
        group.assigned_objects[0].included = False
        setattr(group, attr, group.assigned_objects[1].uuid)
        seen["first excluded"] = (shown(), read())
        group.assigned_objects[0].included = True
        gone = group.assigned_objects[1].uuid
        group.assigned_objects[1].uuid = "gone"
        seen["gone"] = (shown(), read())
        group.assigned_objects[1].uuid = gone
        row[attr] = seen
    mcp_check(result, "C_chosen_object",
              all((a or "NONE") == b for seen in row.values() for a, b in seen.values())
              and all(seen["chosen"][1] == group.assigned_objects[2].uuid for seen in row.values()), row)

    # ----- G ---------------------------------------------------------
    def calls(fn):
        # How many Python functions *fn* runs.
        seen = [0]
        sys.setprofile(lambda _frame, event, _arg: seen.__setitem__(0, seen[0] + (event == "call")))
        try:
            fn()
        finally:
            sys.setprofile(None)
        return seen[0]

    chosen = calls(lambda: utils.get_assigned_by_selection_uuid(group, "velocity_object_selection"))
    with uuids.object_index():
        items = lambda: groups.get_vertex_group_items(group, bpy.context)
        first, listing = calls(items), items()
        again = calls(items)
    alone = items()
    mcp_check(result, "G_choice_reads_no_list",
              chosen <= 8 and again <= 10 < first and [i[:2] for i in listing] == [i[:2] for i in alone],
              {"chosen": chosen, "first": first, "again": again, "rows": len(group.assigned_objects)})

    # ----- D ---------------------------------------------------------
    pinned = made[3]
    pinned.vertex_groups.new(name="pin").add([0, 1], 1.0, "REPLACE")
    poll = bpy.ops.solver.recapture_all_deformations.poll
    statics = mod("ui.dynamics.static_deform_ops")
    listed = lambda: bool(captures.collect_capturable_pins(bpy.context, cheap=True)
                          or statics.scene_has_capturable_static(bpy.context))
    with_pin = {"no pin": (listed(), poll())}
    item = group.pin_vertex_groups.add()
    item.name = groups.encode_vertex_group_identifier(pinned.name, "pin")
    item.object_uuid = uuids.get_object_uuid(pinned)
    with_pin["still"] = (listed(), poll())
    pinned.modifiers.new("Bend", "SIMPLE_DEFORM")
    bpy.context.view_layer.update()
    with_pin["deformed"] = (listed(), poll())
    op = item.operations.add()
    op.op_type = "TORQUE"
    with_pin["torque"] = (listed(), poll())
    item.operations.clear()
    group.object_type = "STATIC"
    with_pin["static"] = (listed(), poll())
    group.object_type = "SHELL"
    item.object_uuid = "gone"
    with_pin["gone"] = (listed(), poll())
    mcp_check(result, "D_capture_poll",
              all(a == b for a, b in with_pin.values()) and with_pin["deformed"][0] and not with_pin["still"][0],
              with_pin)
    group.pin_vertex_groups.clear()
    pinned.modifiers.clear()

    # ----- E ---------------------------------------------------------
    with trees.writing():
        pickers.set_names(node, [obj.name for obj in made] + ["Nobody"])
    scene.collection.objects.unlink(made[4])
    kept = {}
    for what in ("many", "few"):
        alone = [r_.missing() for r_ in node.object_rows]
        Layout.alerts.clear()
        node.draw_rows(bpy.context, Layout())
        # A row that names nothing has a red line of its own below it.
        kept[what] = alone, list(Layout.alerts)
        with trees.writing():
            pickers.set_names(node, [made[4].name, made[5].name, "Nobody"])
            node.object_rows[0].object = made[4]
    mcp_check(result, "E_rows_missing",
              kept["many"][0].count(True) == 2 and kept["few"][0] == [True, False, True]
              and all(drawn == alone + [True] for alone, drawn in kept.values()), kept)
    scene.collection.objects.link(made[4])

    # ----- F ---------------------------------------------------------
    session = mode.TailorSession(scene)
    names = lambda: (session.sync(), list(session.pieces))[1]
    before = names()
    made[0].name = "Renamed"
    renamed = names()
    was = session.pieces["Renamed"].center.copy()
    made[0].location.z += 1.0
    bpy.context.view_layer.update()
    names()
    moved = session.pieces["Renamed"].center[2] - was[2]
    made[1].hide_set(True)
    hidden = names()
    made[1].hide_set(False)
    back = names()
    row = group.assigned_objects[2]
    row.included = False
    unsent = made[2] not in [obj for _g, _a, obj in refine.shells(scene)]
    row.included = True
    bpy.data.objects.remove(made.pop())
    deleted = names()
    mcp_check(result, "F_pieces_follow",
              len(before) == 24 and sorted(renamed) == ["Renamed"] + before[1:] and abs(moved - 1.0) < 1e-6
              and hidden == [n for n in renamed if n != "S01"] and sorted(back) == sorted(renamed)
              and sorted(deleted) == sorted(n for n in renamed if n != "S23") and unsent,
              {"before": len(before), "moved": float(moved), "hidden": len(hidden), "deleted": len(deleted),
               "no longer sent": unsent})

    # ----- B ---------------------------------------------------------
    rng = random.Random(4)
    for i, obj in enumerate(made):
        obj.rotation_euler = Euler([rng.uniform(-3, 3) for _ in range(3)])
        obj.scale = [rng.choice((-1, 1)) * rng.uniform(0.3, 2.0) for _ in range(3)]
        if i % 5 == 1:
            obj.modifiers.new("Bend", "SIMPLE_DEFORM").angle = 2.0
        if i % 7 == 2:
            obj.parent = made[i - 1]
        if i % 6 == 3:
            obj.keyframe_insert("location", frame=1)
            obj.location.x += 4.0
            obj.keyframe_insert("location", frame=9)
        if i % 9 == 4:
            obj.hide_set(True)
    empty = bpy.data.objects.new("Empty", None)
    bare = bpy.data.objects.new("Bare", bpy.data.meshes.new("Bare"))
    for obj in (empty, bare):
        scene.collection.objects.link(obj)

    def every(origin, way):
        # The nearest of the hits on each piece alone.
        graph = bpy.context.evaluated_depsgraph_get()
        best = None
        for obj in bpy.context.visible_objects:
            if obj.type != "MESH" or obj is made[0] or not obj.data.polygons:
                continue
            shown = obj.evaluated_get(graph)
            to = shown.matrix_world.inverted_safe()
            hit, place, _n, _f = shown.ray_cast(to @ origin, (to.to_3x3() @ way).normalized())
            far = (shown.matrix_world @ place - origin).length if hit else 0.0
            if hit and (best is None or far < best[0]):
                best = far, obj.name
        return None if best is None else best[1]

    unlike, hits, most = [], 0, 0
    turned = [0]

    def watch(_frame, event, arg):
        if event == "c_call" and getattr(arg, "__name__", "") == "inverted_safe":
            turned[0] += 1

    rays = []
    for frame in (1, 5, 9):
        scene.frame_set(frame)
        for _ in range(100):
            end = Vector((rng.uniform(0, 12), rng.uniform(0, 12), rng.uniform(-1, 1)))
            start = Vector([rng.uniform(-9, 20) for _ in range(3)]) * rng.choice((1, 1, 100))
            way = (end - start).normalized()
            turned[0] = 0
            sys.setprofile(watch)
            try:
                met = fasten.cloth_under(bpy.context, made[0], start, way)
            finally:
                sys.setprofile(None)
            rays.append(turned[0])
            right = every(start, way)
            hits += right is not None
            if (met[0].name if met else None) != right:
                unlike.append([frame, list(start), list(way), str(met), right])
    # A ray through the row of pieces passes several of them.
    rays.sort()
    mcp_check(result, "B_rays_near_the_pointer",
              not unlike and hits > 50 and rays[len(rays) // 2] <= 12,
              {"unlike": unlike[:2], "hits": hits, "median asked": rays[len(rays) // 2], "pieces": len(made)})
except Exception:
    sys.setprofile(None)
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return ml.MCP_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
