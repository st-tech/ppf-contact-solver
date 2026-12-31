# File: scenarios/bl_tailor_buttons_yield.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The Tailor buttons whose work grows with the garment do it in slices: the
# event loop turns between their stages, and what they leave is what a script
# gets from the same operator in one call.
#
# Each stage is held up for longer than a slice, and the number of timer beats at
# its start is noted. The stages are functions the blocking buttons called too.
#
# Subtests:
#   A. a_scripted_call_blocks: the control. Run by EXEC the stages see no beat.
#   B. every_stage_yields: pressed as a button, each stage sees beats since the
#      one before.
#   C. the_result_is_the_scripted_one: objects, meshes, node groups, modifiers,
#      seams and lines are those EXEC leaves on the same input.
#   D. esc_leaves_nothing, E. a_failure_leaves_nothing: Esc at the last stage, or a
#      stage that raises, leaves the file as it was, the old view in its place.
#
# In the third share, on a finished view being made again:
#   F. a_second_press_is_refused
#   G. an_undo_ends_the_run, and nothing half made is in the file after it
#   H. a_deleted_piece_ends_the_run, with the old view still there
#   I. an_unregistered_operator_ends_the_run, as an add-on reload does
#   J. a_file_load_ends_the_run
#
# In the second share also:
#   K. draw_stitch_line_cuts_in_slices: Enter in Draw Stitch Line, and a line
#      that cannot be cut keeps its points.
#
# In the fourth share, on Refine Shells and Restore Original Mesh under a finished view:
#   L. the_view_follows_in_slices: the view of the new meshes is built with beats
#      between its stages, and is the one EXEC leaves. The old one rests meanwhile.
#   M. esc_keeps_the_old_view (Refine), N. a_failure_keeps_the_old_view (Restore): the meshes are the new ones,
#      nothing half made is left, the old view shows as it did and says it is to be made again.
#
# The same operators run headless are what bl_tailor_finished_view,
# bl_tailor_topstitch, bl_tailor_fasten and bl_stitch_lines check.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
# The runs are modal.
NEEDS_EVENT_LOOP = True

BACKENDS = ("real",)

_DRIVER_BODY = r"""
import json
import time
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

# Longer than the longest slice (core.stepped.MAX_BUDGET), so a stage ends the
# slice it is in.
STAGE_SECONDS = 0.06

dh = DriverHelpers(pkg, result)
mod = lambda name: __import__(pkg + "." + name, fromlist=["_"])
stepped = mod("core.stepped")
groups = mod("models.groups")
registry = mod("core.uuid_registry")
fin, seams = mod("mesh_ops.finished_ops"), mod("mesh_ops.seam_ops")
fasten, stitch, trim = mod("mesh_ops.fasten_ops"), mod("mesh_ops.stitch_ops"), mod("mesh_ops.trim_ops")
lines, cut, tidy = mod("mesh_ops.stitch_line_ops"), mod("mesh_ops.stitch_cut"), mod("mesh_ops.stitch_tidy")
dents = mod("mesh_ops.dent_ops")
suggest = mod("core.seam_suggest")
ops = bpy.ops.object
scene = lambda: bpy.context.scene
beats = [0]


def beat():
    beats[0] += 1
    return 0.004


def override():
    window = bpy.context.window_manager.windows[0]
    area = next(a for a in window.screen.areas if a.type == "VIEW_3D")
    region = next(x for x in area.regions if x.type == "WINDOW")
    return bpy.context.temp_override(window=window, screen=window.screen, area=area, region=region)


def modals():
    window = bpy.context.window_manager.windows[0]
    return [op for op in window.modal_operators if op is not None and op.bl_idname.startswith("OBJECT_OT_")
            and op.bl_idname != "OBJECT_OT_rig_click"]


# A button runs its operator from the event handling, with the loop's timers and
# a redraw after it. A modal operator does so here, which this driver's timer cannot.
clicked = []


class OBJECT_OT_rig_click(bpy.types.Operator):
    bl_idname = "object.rig_click"
    bl_label = "Rig click"
    bl_options = {"INTERNAL"}

    def invoke(self, context, event):
        self._timer = context.window_manager.event_timer_add(0.01, window=context.window)
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type != "TIMER" or not clicked:
            return {"PASS_THROUGH"}
        press, returned = clicked.pop()
        try:
            with override():
                returned.append(press("INVOKE_DEFAULT"))
        except Exception as error:  # noqa: BLE001 - the subtests judge it
            returned.append(str(error))
        context.window_manager.event_timer_remove(self._timer)
        return {"FINISHED"}


def start(press):
    returned = []
    clicked.append((press, returned))
    with override():
        ops.rig_click("INVOKE_DEFAULT")
    while not returned:
        yield 0.001
    return returned[0]


# ---- stages: each function's first call is held up ---------------------------

seen = []          # (stage, beats at its start)
failing = [None]   # the stage that raises
patched = []


def hold(owner, name):
    real = getattr(owner, name)

    def held(*args, **kwargs):
        if name not in [n for n, _b in seen]:
            seen.append((name, beats[0]))
            time.sleep(STAGE_SECONDS)
            if failing[0] == name:
                raise RuntimeError(f"injected failure in {name}")
        return real(*args, **kwargs)
    setattr(owner, name, held)
    patched.append((owner, name, real))


def restore():
    for owner, name, real in reversed(patched):
        setattr(owner, name, real)
    del patched[:]
    failing[0] = None


# ---- the scene ----------------------------------------------------------------

def clear():
    if bpy.context.object is not None and bpy.context.object.mode != "OBJECT":
        ops.mode_set(mode="OBJECT")
    for blocks in (bpy.data.objects, bpy.data.meshes, bpy.data.curves, bpy.data.node_groups):
        bpy.data.batch_remove(list(blocks))
    groups.get_addon_data(scene()).state.merge_pairs.clear()
    with override():
        if ops.delete_all_groups.poll():
            ops.delete_all_groups("EXEC_DEFAULT")


N = 6


def sheet(name, x, group):
    at = np.linspace(0.0, 1.0, N + 1)
    verts = [(x + 0.5 * a, b, 0.0) for b in at for a in at]
    faces = [(k, k + 1, k + N + 2, k + N + 1) for j in range(N) for k in range(j * (N + 1), j * (N + 1) + N)]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    uv = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        uv.uv[loop.index].vector = verts[loop.vertex_index][:2]
    obj = bpy.data.objects.new(name, mesh)
    scene().collection.objects.link(obj)
    if group is not None:
        row = group.assigned_objects.add()
        row.name, row.uuid = obj.name, registry.get_or_create_object_uuid(obj)
    return obj


def side(right):
    return [r * (N + 1) + (N if right else 0) for r in range(N + 1)]


def select(*objects):
    for obj in scene().objects:
        obj.select_set(obj in objects)
    bpy.context.view_layer.objects.active = objects[0] if objects else None


def edit(obj, vertices, picked=False):
    import bmesh
    select(obj)
    bpy.context.tool_settings.mesh_select_mode = (True, False, False)
    ops.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bpy.ops.mesh.select_all(action="DESELECT")
    for v in vertices:
        bm.verts[v].select = True
        if picked:
            bm.select_history.add(bm.verts[v])
    for e in bm.edges:
        if all(v.select for v in e.verts):
            e.select = True
    bmesh.update_edit_mesh(obj.data)


def garment(sewn=True):
    clear()
    with override():
        ops.create_group()
    group = next(groups.iterate_active_object_groups(scene()))
    group.object_type = "SHELL"
    a, b, free = sheet("A", 0.0, group), sheet("B", 0.51, group), sheet("Free", 3.0, group)
    bpy.context.view_layer.update()
    if sewn:
        seams.add_seam(scene(), a, side(True), b, side(False))
    select(a)
    return a, b, free


def viewed():
    a, *_ = garment()
    fin.add_finished_view(scene(), [a])
    select(a)


def buttoned(simulated=True):
    a, *_ = garment()
    bpy.ops.mesh.primitive_cube_add(size=0.05, location=(0.25, 0.5, 0.2))
    button = bpy.context.object
    button.name = "Button"
    fasten.fasten(scene(), button, a, (0.25, 0.5))
    select(button)
    if not simulated:
        return
    with override():
        ops.tailor_fasten_simulate("EXEC_DEFAULT")
    for group in [g for g in bpy.data.node_groups if fasten.MARK in g]:     # nothing is fastened now
        bpy.data.node_groups.remove(group)


def drawn():
    *_, free = garment()
    curve = bpy.data.curves.new("Curve", "CURVE")
    curve.dimensions = "3D"
    spline = curve.splines.new("POLY")
    spline.points.add(2)
    for point, at in zip(spline.points, ((3.03, 0.1, 0.0), (3.31, 0.45, 0.0), (3.4, 0.91, 0.0))):
        point.co = (*at, 1.0)
    path = bpy.data.objects.new("Curve", curve)
    scene().collection.objects.link(path)
    select(free, path)


def lined():
    *_, free = garment()
    lines.add_line(scene(), free, runs=[[v + 2 for v in side(False)]], name="Line 1")
    select(free)


def state():
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()
    out = {"groups": sorted((g.name, len(g.nodes), len(g.links)) for g in bpy.data.node_groups),
           "meshes": sorted(m.name for m in bpy.data.meshes),
           "pairs": [(p.object_a, p.object_b, len(seams.read_seams(p)))
                     for p in groups.get_addon_data(scene()).state.merge_pairs]}
    for obj in bpy.data.objects:
        row = [json.loads(obj.get(fin.MARK, "{}")).get("firm"), bool(obj.users_scene), obj.hide_render, [round(x, 6) for r in obj.matrix_world for x in r],
               [(m.name, m.type, m.node_group.name if m.type == "NODES" and m.node_group else "") for m in obj.modifiers]]
        if obj.type == "MESH":
            row += [[round(x, 6) for v in obj.data.vertices for x in v.co], [tuple(e.vertices) for e in obj.data.edges],
                    sorted(a.name for a in obj.data.attributes if not a.name.startswith(".")),
                    [(i.name, round(i.path_length, 6)) for i in obj.ppf_stitch_lines]]
            if obj.mode == "OBJECT":
                row.append([round(x, 5) for v in obj.evaluated_get(depsgraph).data.vertices for x in v.co])
        out["object " + obj.name] = row
    return out


def changed(a, b):
    return [k for k in {**a, **b} if a.get(k) != b.get(k)]


# ---- the buttons: name, input, press, stages -----------------------------------

CASES = [
    ("finished_view", garment, lambda how: ops.tailor_finished_view(how),
     ((fin, "_seams_mark"), (fin, "_faces_out"), (fin, "_groove_nodes"), (fin, "_border_nodes"), (dents, "place_nodes"))),
    ("finished_view_again", viewed, lambda how: ops.tailor_finished_view(how, again=True),
     ((fin, "_seams_mark"), (fin, "_faces_out"), (fin, "_remove_view"))),
    ("firm_edge", viewed, lambda how: ops.tailor_firm_edge(how),
     ((fin, "_seams_mark"), (fin, "_faces_out"), (fin, "_remove_view"))),
    ("find_seams", lambda: garment(False), lambda how: ops.tailor_find_seams(how, sew=True),
     ((seams, "_piece_arrays"), (suggest, "_score"), (seams, "_through_body"), (seams, "add_seam"))),
    ("topstitch", lambda: edit(garment()[2], [v + 2 for v in side(False)]), lambda how: ops.tailor_topstitch(how),
     ((fin, "_Nodes"), (stitch, "topstitch"))),
    ("bar_tack", lambda: edit(garment()[2], [24, 25]), lambda how: ops.tailor_bar_tack(how),
     ((fin, "_Nodes"), (stitch, "bar_tack"))),
    ("buttonhole", lambda: edit(garment()[2], [23, 25], True), lambda how: ops.tailor_buttonhole(how),
     ((fin, "_Nodes"), (stitch, "buttonhole"))),
    ("line_thread", lined, lambda how: ops.stitch_line_thread(how, index=0),
     ((fin, "_Nodes"), (stitch, "topstitch"))),
    ("simulate_off", buttoned, lambda how: ops.tailor_fasten_simulate(how),
     ((fin, "_Nodes"), (trim, "stop"))),
    ("simulate_on", lambda: buttoned(False), lambda how: ops.tailor_fasten_simulate(how),
     ((fasten, "_triangle_corners_now"), (fasten, "_per_meter_now"), (trim, "start"))),
    ("stitch_along_curve", drawn, lambda how: ops.stitch_line_from_curve(how),
     ((cut.Cutter, "point"), (cut.Cutter, "_step"), (cut.Cutter, "_unflatten"), (tidy.Tidy, "_mend"))),
]
SHARE = <<SHARE>>
CASES = [CASES[:3], CASES[3:], CASES[1:2], [], []][SHARE]
# They end as the one before them in the list does.
ENDS_ALIKE = ("firm_edge", "bar_tack", "buttonhole")


def until_done(limit=30.0):
    deadline = time.monotonic() + limit
    while modals():
        if time.monotonic() > deadline:
            raise RuntimeError("a run did not end")
        yield 0.005


def key(name):
    return type("Event", (), {"type": name, "value": "PRESS"})()


def begin(build, press, stages, until):
    # Press, and turn the loop until *until* stages were met. Returns what the press did.
    build()
    before = state()
    with override():
        bpy.ops.ed.undo_push(message="rig: before")
    del seen[:]
    for owner, name in stages:
        hold(owner, name)
    returned = yield from start(press)
    deadline = time.monotonic() + 30.0
    while modals() and len(seen) < until and time.monotonic() < deadline:
        yield 0.001
    return returned, before


def script():
    if SHARE == 2:
        yield from interrupted()
        return
    if SHARE == 3:
        yield from followed()
        return
    if SHARE == 4:
        yield from more()
        return
    blocked, yielded, same, canceled, failed = {}, {}, {}, {}, {}
    for name, build, press, stages in CASES:
        print("T", name, time.perf_counter(), flush=True)
        build()
        del seen[:]
        for owner, stage in stages:
            hold(owner, stage)
        with override():
            press("EXEC_DEFAULT")
        restore()
        blocked[name] = len(seen) == len(stages) and len({b for _n, b in seen}) == 1 or list(seen)
        scripted = state()
        yield 0.01

        returned, before = yield from begin(build, press, stages, 99)
        yield from until_done()
        restore()
        counts = [b for _n, b in seen]
        yielded[name] = (returned == {"RUNNING_MODAL"} and len(seen) == len(stages)
                         and all(a < b for a, b in zip(counts, counts[1:]))) or [str(returned), list(seen)]
        now = state()
        same[name] = (not changed(now, scripted) and (bool(changed(now, before)) or name == "finished_view_again")
                      ) or [changed(now, scripted), changed(now, before)]

        if name in ENDS_ALIKE:
            continue
        last = seen[-1][0] if seen else None
        for kind, told in (("esc", canceled), ("fail", failed)):
            failing[0] = last if kind == "fail" else None
            # Esc once the stage before the last is over: the last one is the write.
            returned, before = yield from begin(build, press, stages, len(stages) - 1 if kind == "esc" else 99)
            under_way = bool(modals())
            if kind == "esc":
                with override():
                    for op in modals():
                        op.modal(bpy.context, key("ESC"))
            yield from until_done()
            restore()
            yield 0.01
            told[name] = (returned == {"RUNNING_MODAL"} and (under_way or kind == "fail")
                          and not stepped.running_label() and not changed(state(), before)
                          ) or [str(returned), under_way, changed(state(), before)]
    dh.record("A_a_scripted_call_blocks", all(v is True for v in blocked.values()), blocked)
    dh.record("B_every_stage_yields", all(v is True for v in yielded.values()), yielded)
    dh.record("C_the_result_is_the_scripted_one", all(v is True for v in same.values()), same)
    dh.record("D_esc_leaves_nothing", all(v is True for v in canceled.values()), canceled)
    dh.record("E_a_failure_leaves_nothing", all(v is True for v in failed.values()), failed)
    if SHARE == 1:
        yield from drawing()


def fetched():
    # As if a solve had bent the pieces: Refine Shells reads the animation.
    import os
    viewed()
    pc2 = mod("core.pc2")
    kept = groups.get_addon_data(scene()).state
    kept.frame_count = 10
    for obj in [o for o in scene().objects if not o.get(fin.MARK)]:
        at = np.array([v.co for v in obj.data.vertices], dtype=np.float32)
        wave = np.zeros_like(at)
        wave[:, 2] = 0.05 * np.sin(9.0 * at[:, 0])
        path = pc2.get_pc2_path(pc2.object_pc2_key(obj))
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pc2.write_pc2(path, [at + k * wave for k in range(kept.frame_count)])
        pc2.setup_mesh_cache_modifier(obj, path)
    for k in range(kept.frame_count):
        kept.add_fetched_frame(k)


def refined():
    fetched()
    with override():
        ops.refine_shells("EXEC_DEFAULT", max_increase=2.0)


def followed():
    stages = ((fin, "_seams_mark"), (fin, "_faces_out"), (fin, "_remove_view"))
    follows, canceled, failed = {}, {}, {}
    for name, build, press in (("refine", fetched, lambda how: ops.refine_shells(how, max_increase=2.0)),
                               ("restore", refined, lambda how: ops.restore_original_meshes(how))):
        build()
        with override():
            press("EXEC_DEFAULT")
        scripted = state()
        yield 0.01
        returned, before = yield from begin(build, press, stages, 2)
        rests = [view.hide_viewport for view in fin.finished_views(scene())]
        yield from until_done()
        restore()
        counts = [b for _n, b in seen]
        follows[name] = (returned == {"RUNNING_MODAL"} and len(seen) == len(stages)
                         and all(x < y for x, y in zip(counts, counts[1:])) and True in rests
                         and not changed(state(), scripted) and bool(changed(before, scripted))
                         and [view.hide_viewport for view in fin.finished_views(scene())] == [False]
                         and not fin.view_problem(scene())
                         ) or [str(returned), list(seen), rests, changed(state(), scripted), fin.view_problem(scene())]
        for kind, told in ((("esc", canceled),) if name == "refine" else (("fail", failed),)):
            failing[0] = "_remove_view" if kind == "fail" else None
            returned, before = yield from begin(build, press, stages, 2 if kind == "esc" else 99)
            under_way = bool(modals())
            if kind == "esc":
                with override():
                    for op in modals():
                        op.modal(bpy.context, key("ESC"))
            yield from until_done()
            restore()
            yield 0.01
            views = fin.finished_views(scene())
            left = ([o.name for o in bpy.data.objects if not o.users_scene]
                    + [g.name for g in bpy.data.node_groups if not g.users])
            now = state()
            told[name] = (returned == {"RUNNING_MODAL"} and (under_way or kind == "fail") and not stepped.running_label()
                          and not left and [view.hide_viewport for view in views] == [False]
                          and "changed" in fin.view_problem(scene())
                          and all(now["object " + n] == scripted["object " + n] for n in ("A", "B"))
                          ) or [str(returned), under_way, left, [view.hide_viewport for view in views],
                                fin.view_problem(scene()), changed(now, scripted)]
    dh.record("L_the_view_follows_in_slices", all(v is True for v in follows.values()), follows)
    dh.record("M_esc_keeps_the_old_view", all(v is True for v in canceled.values()), canceled)
    dh.record("N_a_failure_keeps_the_old_view", all(v is True for v in failed.values()), failed)


def interrupted():
    _name, build, press, stages = CASES[0]
    checks = {}

    def leftovers():
        # Of a view given up: an object in no scene, a mesh nobody has, a node group nobody uses.
        return ([o.name for o in bpy.data.objects if not o.users_scene]
                + [m.name for m in bpy.data.meshes if not m.users and m.name != "B"]
                + [g.name for g in bpy.data.node_groups if not g.users])

    # Two stages in, the new view stands beside the old one, in no scene.
    returned, before = yield from begin(build, press, stages, 2)
    beside = leftovers()
    try:
        with override():
            second = press("EXEC_DEFAULT")
    except RuntimeError as error:
        second = str(error)
    yield from until_done()
    restore()
    checks["F_a_second_press_is_refused"] = (
        second != {"FINISHED"} and len(fin.finished_views(scene())) == 1 and not leftovers(), [str(second), beside])

    returned, before = yield from begin(build, press, stages, 2)
    with override():
        bpy.ops.ed.undo_push(message="rig: during")
        bpy.ops.ed.undo()
    yield from until_done()
    restore()
    checks["G_an_undo_ends_the_run"] = (
        not stepped.running_label() and len(fin.finished_views(scene())) == 1, [str(returned), changed(state(), before)])

    returned, before = yield from begin(build, press, stages, 2)
    bpy.data.objects.remove(bpy.data.objects["B"])
    yield from until_done()
    restore()
    checks["H_a_deleted_piece_ends_the_run"] = (
        not stepped.running_label() and len(fin.finished_views(scene())) == 1 and not leftovers()
        and "object " + fin.finished_views(scene())[0].name in before, leftovers())

    returned, before = yield from begin(build, press, stages, 2)
    mod("ui.dynamics.utils").unregister_classes((fin.OBJECT_OT_TailorFinishedView,))
    yield 0.02
    restore()
    now = changed(state(), before)
    bpy.utils.register_class(fin.OBJECT_OT_TailorFinishedView)
    checks["I_an_unregistered_operator_ends_the_run"] = (
        not modals() and not stepped.running_label() and not now, now)

    returned, before = yield from begin(build, press, stages, 2)
    with bpy.context.temp_override(window=bpy.context.window_manager.windows[0]):
        bpy.ops.wm.read_homefile(use_factory_startup=True)
    restore()
    yield 0.1
    ended = not modals() and not stepped.running_label()
    build()
    with override():
        after = press("EXEC_DEFAULT")
    checks["J_a_file_load_ends_the_run"] = (ended and after == {"FINISHED"}, [ended, str(after)])
    for name, (ok, details) in checks.items():
        dh.record(name, ok, details)


<<MORE>>


def drawing():
    stages = ((cut.Cutter, "point"), (cut.Cutter, "_step"))
    told = {}

    def draw(points):
        *_, free = garment()
        select(free)
        del seen[:]
        for owner, name in stages:
            hold(owner, name)
        with override():
            ops.stitch_line_draw("INVOKE_DEFAULT")
        lines.drawing["points"].extend(points)
        yield from start(lambda _how: [op.modal(bpy.context, key("RET")) for op in modals()])
        deadline = time.monotonic() + 30.0
        while stepped.running_label() and time.monotonic() < deadline:
            yield 0.005
        yield 0.3                                   # the drawing reads the outcome at its own timer
        restore()
        return free

    points = [(3.03, 0.1, 0.0), (3.31, 0.45, 0.0), (3.4, 0.91, 0.0)]
    free = yield from draw(points)
    told["stages"] = list(seen)
    told["yields"] = len(seen) == 2 and seen[0][1] < seen[1][1]
    told["drawn"] = [i.name for i in free.ppf_stitch_lines] == ["Line 1"] and not lines.drawing and not modals()

    free = yield from draw([points[0], (9.0, 0.5, 0.0)])
    told["refused"] = not free.ppf_stitch_lines and len(lines.drawing.get("points", ())) == 2 and len(modals()) == 1
    with override():
        for op in modals():
            op.modal(bpy.context, key("ESC"))
    yield 0.2
    told["ended"] = not lines.drawing and not modals()
    dh.record("K_draw_stitch_line_cuts_in_slices", all(told.values()), told)


# A loaded machine's slow loop turns would lengthen the slices past a stage.
stepped.SLOW_BUDGET = stepped.MAX_BUDGET = 0.05
bpy.app.timers.register(beat, persistent=True)
bpy.utils.register_class(OBJECT_OT_rig_click)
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
    bpy.utils.unregister_class(OBJECT_OT_rig_click)
    bpy.app.timers.unregister(beat)
    return None
"""

_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


# Four scenarios, this one and ``_part2`` to ``_part4``: the finished view, the other
# buttons, what interrupts a run, and a view that Refine Shells makes again.
def build_driver(ctx: r.ScenarioContext, share: int = 0, more: str = "") -> str:
    """*more*: the body of the fifth share, ``bl_tailor_mode_yields``."""
    return _DRIVER_TEMPLATE.replace("<<SHARE>>", str(share)).replace("<<MORE>>", more)


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
