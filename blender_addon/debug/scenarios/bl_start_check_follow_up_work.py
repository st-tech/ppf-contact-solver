# File: scenarios/bl_start_check_follow_up_work.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What Check Start Pose costs while it reads, and after it.
#
# Once a check stood, moving any object read every checked object again at each
# redraw: a drag at 2000 objects took 255 ms a step instead of 149. A pinned
# mesh was read in one slice, 125 ms at 160,000 vertices. Selecting what was
# found took a Python step per vertex, edge and face, a second for that mesh.
#
# Subtests:
#   A. a_drag_reads_only_what_moved: moving an object the check did not look at
#      reads no checked object, and an edit undone reads them all once.
#   B. a_changed_object_drops_the_marks: a move, an edit in Edit Mode and an
#      edit of a mesh two objects share each end the check.
#   C. pins_are_read_in_slices: the event loop ticks while the pins of one mesh
#      are read, and the report is the one of a script's call.
#   D. selecting_takes_no_step_per_element: the selection is the one of a loop
#      over the elements, from a bounded number of Python lines.
#   E. loose_edges_read_as_one_block: the stitch row's answer, on a mesh with
#      and without a loose edge, asks no face corner for its edge.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
# Nothing is sent to a server.
BACKENDS = ("real",)
# Redraws and slices are the subject, and `--background` has neither.
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import json
import sys
import time

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def imp(name):
    return __import__(pkg + name, fromlist=["_"])


dh = DriverHelpers(pkg, result)
check = imp(".core.start_check")
marks = imp(".core.start_marks")
stepped = imp(".core.stepped")
utils = imp(".core.utils")
overlay = imp(".ui.dynamics.overlay")
panels = imp(".ui.dynamics.panels")
solver_ui = imp(".ui.solver")
SIDE = 24
reads = []
real_signature = marks.signature


def signature(obj):
    reads.append(obj.name)
    return real_signature(obj)


def window_context():
    return bpy.context.temp_override(
        window=bpy.context.window_manager.windows[0])


def grid(name, x):
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=SIDE, y_subdivisions=SIDE, location=(x, 0.0, 0.0))
    obj = bpy.context.active_object
    obj.name = obj.data.name = name
    return obj


def run_check():
    with window_context():
        bpy.ops.solver.check_start_pose()
    start = time.monotonic()
    while stepped.running_label() and time.monotonic() - start < 60:
        yield


def held():
    # What a redraw asks.
    return marks.result(bpy.context.scene, overlay.object_update_epoch())


def turn():
    # The update handlers of an edit run in the event loop, or in this call.
    bpy.context.view_layer.update()
    yield
    yield


class Said:
    def report(self, *_args):
        pass


def selected(obj):
    mesh = obj.data
    return [[i for i, e in enumerate(part) if e.select]
            for part in (mesh.vertices, mesh.edges, mesh.polygons)]


def script():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    sheets = [grid("Sheet%d" % i, 4.0 * i) for i in range(4)]
    for obj in sheets:
        group = obj.vertex_groups.new(name="Pin")
        group.add(list(range(0, len(obj.data.vertices), 3)), 1.0, "REPLACE")
        cloth.add(obj.name)
        cloth.create_pin(obj.name, "Pin")
    free = grid("Free", 40.0)
    scene = bpy.context.scene
    scene.frame_set(scene.frame_start)
    with window_context():
        bpy.ops.ed.undo_push(message="built")
    yield
    marks.signature = signature
    names = [obj.name for obj in sheets]

    # A.
    yield from run_check()
    free.location.z += 0.1
    yield from turn()
    first = held()
    reads.clear()
    epoch = overlay.object_update_epoch()
    steps = 0
    for _ in range(5):
        free.location.z += 0.1
        yield from turn()
        steps += held() is not None
    moves = overlay.object_update_epoch() - epoch
    dragged = list(reads)
    with window_context():
        bpy.ops.ed.undo_push(message="moved")
        reads.clear()
        bpy.ops.ed.undo()
    yield
    undone = held()
    after_undo = sorted(set(reads))
    dh.record(
        "A_a_drag_reads_only_what_moved",
        first is not None and steps == 5 and moves >= 5 and dragged == []
        and undone is not None and after_undo == names,
        {"kept": steps, "moves": moves, "read": dragged,
         "read_after_undo": after_undo, "held_after_undo": undone is not None})

    # B. The names are looked up again: the undo replaced the objects.
    rows = {}

    def move():
        bpy.data.objects["Sheet1"].location.z += 0.5

    def edit():
        obj = bpy.data.objects["Sheet2"]
        bpy.context.view_layer.objects.active = obj
        with window_context():
            bpy.ops.object.mode_set(mode="EDIT")
            bpy.ops.mesh.select_all(action="SELECT")
            bpy.ops.transform.translate(value=(0.0, 0.0, 0.2))

    def shared():
        twin = bpy.data.objects["Free"]
        twin.data = bpy.data.objects["Sheet3"].data
        twin.data.vertices[0].co.z += 0.3
        twin.data.update()

    for name, act in (("move", move), ("edit", edit), ("shared", shared)):
        yield from run_check()
        bpy.data.objects["Free"].location.z += 0.1
        yield from turn()
        before = held() is not None
        act()
        yield from turn()
        rows[name] = [before, held() is None]
        if bpy.context.mode != "OBJECT":
            with window_context():
                bpy.ops.object.mode_set(mode="OBJECT")
    dh.record("B_a_changed_object_drops_the_marks",
              all(v == [True, True] for v in rows.values()), rows)

    # C. One vertex group read of several parts, each longer than a slice.
    want = json.dumps(check.check_start_pose(bpy.context), sort_keys=True)
    real_steps, per_step = utils._read_vertex_groups_steps, utils._GROUP_VERTICES_PER_STEP
    during = [0]
    reading = [False]

    def slow_steps(obj, wanted):
        inner = real_steps(obj, wanted)
        reading[0] = True
        try:
            while True:
                time.sleep(0.09)
                try:
                    next(inner)
                except StopIteration as stop:
                    return stop.value
                yield
        finally:
            reading[0] = False

    utils._read_vertex_groups_steps = slow_steps
    utils._GROUP_VERTICES_PER_STEP = 150
    try:
        with window_context():
            bpy.ops.solver.check_start_pose("INVOKE_DEFAULT")
        start = time.monotonic()
        while stepped.running_label() and time.monotonic() - start < 60:
            during[0] += reading[0]
            yield
    finally:
        utils._read_vertex_groups_steps = real_steps
        utils._GROUP_VERTICES_PER_STEP = per_step
    got = json.dumps(getattr(check, "last_report", {}), sort_keys=True)
    dh.record("C_pins_are_read_in_slices", during[0] >= 4 and got == want,
              {"ticks_while_reading": during[0], "same": got == want})

    # D.
    obj = bpy.data.objects["Sheet1"]
    mesh = obj.data
    vertices = [v for v in range(len(mesh.vertices)) if v % (SIDE + 1) < 5]
    inside = set(vertices)
    wanted = [vertices,
              [i for i, e in enumerate(mesh.edges) if inside.issuperset(e.vertices)],
              [i for i, f in enumerate(mesh.polygons) if inside.issuperset(f.vertices)]]
    lines = [0]

    def trace(frame, event, _arg):
        if frame.f_code is not solver_ui._select_found.__code__:
            return None

        def line(_frame, _event, _arg):
            lines[0] += 1
            return line
        return line

    with window_context():
        sys.settrace(trace)
        try:
            answer = solver_ui._select_found(Said(), bpy.context, [(obj.name, vertices)])
        finally:
            sys.settrace(None)
        mode = bpy.context.mode
        bpy.ops.object.mode_set(mode="OBJECT")
    found = selected(obj)
    dh.record("D_selecting_takes_no_step_per_element",
              answer == {"FINISHED"} and mode == "EDIT_MESH" and found == wanted
              and all(wanted) and 0 < lines[0] < 200,
              {"lines": lines[0], "same": found == wanted,
               "counts": [len(w) for w in wanted]})

    # E.
    class Corners:
        def __init__(self, loops):
            self._loops = loops

        def __len__(self):
            return len(self._loops)

        def foreach_get(self, *_args):
            raise AssertionError("asked every face corner")

    class Watched:
        def __init__(self, mesh):
            self._mesh = mesh
            self.loops = Corners(mesh.loops)

        def __getattr__(self, name):
            return getattr(self._mesh, name)

    loose = bpy.data.meshes.new("Loose")
    loose.from_pydata([(0, 0, 0), (1, 0, 0), (0, 1, 0), (2, 2, 0)],
                      [(2, 3)], [(0, 1, 2)])
    panels._stitch_cache.clear()
    try:
        answers = [panels._mesh_has_loose_edge(Watched(m)) for m in (mesh, loose)]
    except AssertionError as exc:
        answers = [str(exc)]
    dh.record("E_loose_edges_read_as_one_block", answers == [False, True],
              {"answers": answers})


_steps = script()


def DEFERRED():
    try:
        next(_steps)
        return 0.005
    except StopIteration:
        return None
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
