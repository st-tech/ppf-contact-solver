# File: scenarios/bl_tailor_hold.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Hold: the waist of a skirt held on the body, on a figure that is a tube with
# a narrow waist, and a skirt of two halves sewn at the sides.
#
#   A. a_wide_waist_slides: Check says how far a waist wider than the body goes
#      down; one that fits, one off the body and one with a pin do not slide.
#   B. one_press_holds_the_waist: the button beside it holds both halves, the
#      line is drawn along the edge in place of the dots of a pin, and nothing
#      slides any more. The Finished View shows neither it
#      nor the colors of the groups.
#   C. the_same_button_lets_go: in Edit Mode the button is pressed in on the
#      held edge, a press lets go, one more holds it again.
#   D. one_pin_per_piece: a second edge joins the pin of the first, what another
#      pin holds stays with it, and letting go of all removes the pin.
#   E. refusals: they change nothing.
#   F. calls: the tools and the Python calls hold, list and let go.
#   G. next_step: Arrange while the halves are apart, then on to the solver; the
#      Finished View once there is a result, then Start Over.
#   H. holds: in the solved result the held waist stays on the moving body, and
#      the same skirt without a hold goes down.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_wide_waist_slides",
    "B_one_press_holds_the_waist",
    "C_the_same_button_lets_go",
    "D_one_pin_per_piece",
    "E_refusals",
    "F_calls",
    "G_next_step",
    "H_holds",
)

_DRIVER_BODY = r"""
import math
from dataclasses import replace

import bmesh
import numpy as np

WAIST, HIP, WAIST_Z, HIP_Z = 0.10, 0.16, 1.0, 0.8
SIDES, ROWS = 12, 10


def link(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def figure():
    # Narrow at the waist, straight below the hip.
    levels = [(0.0, HIP), (HIP_Z, HIP), (WAIST_Z, WAIST), (1.1, 0.12), (1.5, 0.12)]
    n = 48
    verts = [(ra * math.cos(2 * math.pi * k / n), ra * math.sin(2 * math.pi * k / n), z) for z, ra in levels for k in range(n)]
    faces = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k)
             for i in range(len(levels) - 1) for k in range(n)]
    faces += [tuple(range(n))[::-1], tuple(range((len(levels) - 1) * n, len(levels) * n))]
    return link("Figure", verts, faces)


def half(name, side, waist, apart=0.0015):
    # Half a skirt, from its waist down to its hem.
    verts = []
    for i in range(ROWS + 1):
        z = WAIST_Z - 0.4 * i / ROWS
        ra = waist + 0.10 * min(1.0, i / 4)
        for k in range(SIDES + 1):
            t = math.pi * k / SIDES
            verts.append((side * ra * math.cos(t), side * (ra * math.sin(t) + apart / 2), z))
    at = lambda i, k: i * (SIDES + 1) + k
    faces = [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(ROWS) for k in range(SIDES)]
    return link(name, verts, faces)


TOP = list(range(SIDES + 1))
HEM = [ROWS * (SIDES + 1) + k for k in range(SIDES + 1)]
RIGHT = [i * (SIDES + 1) for i in range(ROWS + 1)]
LEFT = [i * (SIDES + 1) + SIDES for i in range(ROWS + 1)]


def skirt(waist, apart=0.0015):
    for name in ("Front", "Back"):
        obj = bpy.data.objects.get(name)
        if obj is not None:
            cloth.remove(name)
            bpy.data.objects.remove(obj)
    pair = half("Front", 1, waist, apart), half("Back", -1, waist, apart)
    for obj in pair:
        cloth.add(obj.name)
    bpy.context.view_layer.update()
    solver.sew_seam("Front", RIGHT, "Back", LEFT, weld=True)
    solver.sew_seam("Front", LEFT, "Back", RIGHT, weld=True)
    return pair


def drawn_marks():
    # The batches of the held line, the pins drawn as dots, and whether body
    # and cloth wear the colors of their groups.
    geometry, depsgraph = mod("ui.dynamics.overlay_geometry"), bpy.context.evaluated_depsgraph_get()
    tinted = [bpy.data.objects[n].color[:] != (1.0, 1.0, 1.0, 1.0) for n in ("Figure", "Front")]
    pins = mod("ui.dynamics.overlay_geometry.pins")
    real_gpu, real_batch = pins.gpu, pins.batch_for_shader
    # A background Blender has no GPU to make a batch with, and never draws;
    # the batches are only counted here.
    if bpy.app.background:
        import types
        pins.gpu = types.SimpleNamespace(shader=types.SimpleNamespace(from_builtin=lambda name: None))
        pins.batch_for_shader = lambda *args, **kwargs: None
    try:
        # As a draw does: without it the reader has no vertices to spend.
        pins.begin_members_draw()
        held = len(geometry._build_hold_batches(scene, depsgraph, 1))
    finally:
        pins.gpu, pins.batch_for_shader = real_gpu, real_batch
    return held, len(geometry._build_pin_data(scene, depsgraph)), tinted


def slides():
    return [(sorted(n for n, _ in item["runs"]), sorted(sum((run for _, run in item["runs"]), [])), round(item["slides"], 3))
            for item in hold.sliding(scene)]


def holds():
    return {(h["object"], h["body"]): h["vertices"] for h in hold.described(scene)}


def pins(name):
    return len(hold._pins_of(hold._group_of(scene, bpy.data.objects[name]), bpy.data.objects[name]))


def said(fn):
    try:
        fn()
    except (ValueError, RuntimeError) as exc:
        return str(exc)
    return ""


def edit(name, run):
    if bpy.context.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    obj = bpy.data.objects[name]
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.context.tool_settings.mesh_select_mode = (False, True, False)
    bm = bmesh.from_edit_mesh(obj.data)
    ends = {frozenset(e) for e in zip(run[:-1], run[1:])}
    for e in bm.edges:
        e.select_set(frozenset(v.index for v in e.verts) in ends)
    bmesh.update_edit_mesh(obj.data)
    obj.update_from_editmode()


try:
    dh = DriverHelpers(pkg, result)
    hold, seam_ops = mod("mesh_ops.hold_ops"), mod("mesh_ops.seam_ops")
    solver, scene = dh.api.solver, bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "hold.blend")
    dh.configure_state(project_name="hold", frame_count=30)
    body = figure()
    still = solver.create_group("Body", "STATIC")
    still.add("Figure")
    cloth = solver.create_group("Cloth", "SHELL")
    for group in (still, cloth):
        group.param.use_group_bounding_box_diagonal = False
        group.param.contact_gap = 0.001

    # ----- A --------------------------------------------------------
    # The tube is 0.3 wider in radius per meter of height below the waist.
    seen = {}
    for radius in (0.102, 0.12, 0.14):
        skirt(radius)
        seen[radius] = slides()
    body.location.x = 3.0
    bpy.context.view_layer.update()
    beside = slides()
    body.location.x = 0.0
    bpy.context.view_layer.update()
    fits = [round((ra - WAIST) / 0.3, 3) for ra in (0.12, 0.14)]
    found = [seen[ra][0] if seen[ra] else None for ra in (0.12, 0.14)]
    report = must("check_start_pose")["slides"]
    record("A_a_wide_waist_slides",
           seen[0.102] == [] and beside == []
           and all(f and f[0] == ["Back", "Front"] and f[1] == sorted(TOP * 2) and abs(f[2] - want) < 0.012
                   for f, want in zip(found, fits))
           and len(report) == 1 and {r_["object"] for r_ in report[0]["runs"]} == {"Front", "Back"},
           {"fits": seen[0.102], "beside": beside, "found": [f and f[2] for f in found], "by the slope": fits})

    # ----- B --------------------------------------------------------
    epoch = 1
    offered = len(hold.found(scene, epoch))
    pressed = sorted(bpy.ops.object.tailor_hold("EXEC_DEFAULT", True, sliding=True))
    now = holds()
    lines = {name: sorted(map(sorted, hold.outline(bpy.data.objects[name], TOP).tolist())) for name in ("Front", "Back")}
    edge = sorted(map(sorted, zip(TOP[:-1], TOP[1:])))
    marks = [drawn_marks()]
    solver.add_finished_view()
    marks.append(drawn_marks())
    solver.remove_finished_view()
    marks.append(drawn_marks())
    area = hold.outline(bpy.data.objects["Front"], TOP + [v + SIDES + 1 for v in TOP]).tolist()
    record("B_one_press_holds_the_waist",
           offered == 1 and pressed == ["FINISHED"] and now == {("Front", "Figure"): TOP, ("Back", "Figure"): TOP}
           and slides() == [] and hold.found(scene, epoch) == [] and lines == {"Front": edge, "Back": edge}
           and len(area) == 2 * SIDES + 2 and marks == [(1, 0, [True] * 2), (0, 0, [False] * 2), (1, 0, [True] * 2)],
           {"drawn": marks, "offered": offered, "pressed": pressed, "held": {str(k): len(v) for k, v in now.items()}, "round an area": len(area)})

    # ----- C --------------------------------------------------------
    edit("Front", HEM)
    other = hold.is_held(bpy.context)
    edit("Front", TOP)
    steps = [hold.is_held(bpy.context)]
    drawn = [len(hold.outline_in_edit(bpy.data.objects["Front"], hold.slots(scene, bpy.data.objects["Front"])))]
    for _ in range(2):
        bpy.ops.object.tailor_hold("EXEC_DEFAULT", True)
        steps.append(hold.is_held(bpy.context))
        drawn.append(len(hold.outline_in_edit(bpy.data.objects["Front"], hold.slots(scene, bpy.data.objects["Front"]))))
    mode = bpy.context.mode
    bpy.ops.object.mode_set(mode="OBJECT")
    record("C_the_same_button_lets_go",
           other is False and steps == [True, False, True] and drawn == [SIDES, 0, SIDES] and mode == "EDIT_MESH"
           and holds().get(("Front", "Figure")) == TOP and pins("Front") == 1,
           {"hem": other, "pressed in": steps, "edges drawn": drawn, "mode": mode, "pins": pins("Front")})

    # ----- D --------------------------------------------------------
    hold.hold(scene, bpy.data.objects["Front"], HEM)
    joined = pins("Front"), len(holds()[("Front", "Figure")])
    bpy.data.objects["Back"].vertex_groups.new(name="Own").add(HEM, 1.0, "REPLACE")
    cloth.create_pin("Back", "Own")
    own = said(lambda: hold.hold(scene, bpy.data.objects["Back"], HEM))
    # In Object Mode the button lets go of all that is held of the active piece.
    bpy.context.view_layer.objects.active = bpy.data.objects["Front"]
    bpy.ops.object.tailor_hold("EXEC_DEFAULT", True)
    left = pins("Front"), [vg.name for vg in bpy.data.objects["Front"].vertex_groups]
    hold.release(scene, bpy.data.objects["Back"])
    kept = pins("Back"), [vg.name for vg in bpy.data.objects["Back"].vertex_groups]
    record("D_one_pin_per_piece",
           joined == (1, 2 * (SIDES + 1)) and own != "" and left == (0, []) and kept == (1, ["Own"]) and holds() == {},
           {"joined": joined, "pinned already": own, "let go": left, "own pin": kept})
    skirt(0.12)

    # ----- E --------------------------------------------------------
    front = bpy.data.objects["Front"]
    loose = link("Loose", [(5, 0, 0), (6, 0, 0), (6, 1, 0)], [(0, 1, 2)])
    refused = {
        "not cloth": said(lambda: solver.hold_edge("Loose", [0])),
        "no vertex": said(lambda: solver.hold_edge("Front", [10 ** 6])),
        "none named": said(lambda: solver.hold_edge("Front", [])),
        "not a body": said(lambda: solver.hold_edge("Front", TOP, "Loose")),
        "nothing held": said(lambda: solver.release_edge("Front")),
    }
    still.remove("Figure")
    refused["no body"] = said(lambda: solver.hold_edge("Front", TOP))
    still.add("Figure")
    bare = front.vertex_groups.keys(), pins("Front")
    record("E_refusals", all(refused.values()) and bare == ([], 0), {**refused, "left behind": str(bare)})

    # ----- F --------------------------------------------------------
    first = must("hold_edge", object_name="Front", vertices=TOP)
    second = solver.hold_edge("Back", TOP, "Figure")
    listed = must("list_held_edges")
    part = must("release_edge", object_name="Front", vertices=TOP[:3])
    after = {h["object"]: len(h["vertices"]) for h in solver.get_held_edges()}
    solver.release_edge("Front").release_edge("Back")
    record("F_calls",
           first["body"] == second["body"] == "Figure" and first["count"] == second["count"] == len(TOP)
           and listed["count"] == 2 and part["count"] == 3 and after == {"Front": len(TOP) - 3, "Back": len(TOP)}
           and solver.get_held_edges() == [],
           {"first": first, "after a part": after})

    # ----- G --------------------------------------------------------
    panel, control = mod("ui.dynamics.tailor_panel"), mod("ui.solver")
    engine, stm = mod("core.facade").engine, mod("core.state")
    kept_state = engine._state
    ready = {"phase": stm.Phase.ONLINE, "server": stm.Server.RUNNING}

    def steps_now(**fields):
        with engine._lock:
            engine._state = replace(stm.AppState(), **fields)
        panel._info_cache.clear()
        return [s[0].split(".")[1] for s in panel._next_steps(bpy.context)]

    blocks, shown = control.local_animation_blocks_run, panel.finished_ops.is_shown
    try:
        way = {"on the body": steps_now(solver=stm.Solver.NO_DATA, **ready), "ready": steps_now(solver=stm.Solver.READY, **ready)}
        skirt(0.12, apart=0.2)
        way["apart"] = steps_now(solver=stm.Solver.NO_DATA, **ready)
        control.local_animation_blocks_run = lambda _context: True
        way["fetched"] = steps_now(solver=stm.Solver.READY, **ready)
        panel.finished_ops.is_shown = lambda _scene: True
        way["shown"] = steps_now(solver=stm.Solver.READY, **ready)
    finally:
        control.local_animation_blocks_run, panel.finished_ops.is_shown = blocks, shown
        with engine._lock:
            engine._state = kept_state
    record("G_next_step", way == {
        "on the body": ["transfer"], "ready": ["run", "transfer"], "apart": ["tailor_arrange", "transfer"],
        "fetched": ["tailor_finished_view", "clear_animation"], "shown": ["clear_animation"]}, way)

    # ----- H --------------------------------------------------------
    # The body goes 10 cm to the side while the skirt hangs on it.
    bpy.data.objects.remove(loose)
    for frame, x in ((1, 0.0), (30, 0.1)):
        body.location.x = x
        body.keyframe_insert("location", frame=frame)
    scene.frame_set(1)
    skirt(0.12)
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="hold")
    solver.param.frame_count = 30
    solver.param.gravity = (0.0, 0.0, -9.8)

    def solved():
        dh.build_and_wait(*dh.encode_payload(), message="hold:build", timeout=120.0)
        dh.run_and_wait(timeout=240.0)
        dh.force_frame_query(expected_frames=29, timeout=15.0)
        dh.settle_idle(timeout=15.0)
        dh.fetch_and_drain()
        out = []
        for frame in (1, 30):
            scene.frame_set(frame)
            graph_ = bpy.context.evaluated_depsgraph_get()
            obj = bpy.data.objects["Front"].evaluated_get(graph_)
            out.append(np.array([obj.matrix_world @ obj.data.vertices[v].co for v in TOP]))
        scene.frame_set(1)
        return out

    start, end = solved()
    fell = float((start - end)[:, 2].mean())
    bpy.ops.solver.clear_animation("EXEC_DEFAULT")
    dh.settle_idle(timeout=15.0)
    for item in hold.sliding(scene):
        for name, run in item["runs"]:
            hold.hold(scene, bpy.data.objects[name], run)
    start, end = solved()
    off = float(np.abs(end - start - np.array([0.1, 0.0, 0.0])).max())
    record("H_holds", fell > 0.01 and off < 2e-3, {"goes down without, m": fell, "off the body with, m": off})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=600.0)
