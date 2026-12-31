# File: bl_tailor_sew_first.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0
#
# Sew First: the seams draw together before the cloth falls.
#
#   A. one_press_is_one_second: the button sets the frames of one second at the
#      scene's rate, and a second press turns it off.
#   B. what_the_solver_is_told: the still time and the closing time, in seconds
#      of the solver's clock; the longer of Sew First and Inactive Momentum
#      Frames keeps the cloth still; the artist's gravity keyframes go over as
#      they are; nothing without a Shell group.
#   C. a_body_that_moves_early: named with its frame by the start check, moved
#      by its own keyframes, by a parent, by an operation or by a capture, and
#      not once the sewing is over before that.
#   D. calls: the MCP tool and the Python call set the frames.
#   E. the_flap_lies_down: a front and a back over a bar and a flap before the
#      front, with the weak gravity by hand the flap swings up and the seam
#      slides off the bar; with Sew First it does neither.
#   F. an_even_pace: the gaps shrink steadily over the frames, and are closed
#      when gravity comes in.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _nodes_lib as nl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_one_press_is_one_second",
    "B_what_the_solver_is_told",
    "C_a_body_that_moves_early",
    "D_calls",
    "E_the_flap_lies_down",
    "F_an_even_pace",
)

_DRIVER_BODY = r"""
import math

import numpy as np

BAR_Z, BAR = 1.0, 0.02
W, H, NX, NZ = 0.30, 0.40, 20, 28
FLAP_W, FLAP_H, FX, FZ, FLAP_Z = 0.15, 0.08, 10, 6, 0.86
TOP = BAR_Z + BAR + 0.02
FPS, SEW, FRAMES = 24, 24, 48
ROW = round((TOP - FLAP_Z) / (H / NZ)) * (NX + 1)
LINE = [ROW + k for k in range(5, 16)]


def link(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    return obj


def sheet(name, y, top, w, h, nx, nz):
    verts = [(w * (k / nx - 0.5), y, top - h * i / nz) for i in range(nz + 1) for k in range(nx + 1)]
    at = lambda i, k: i * (nx + 1) + k
    return link(name, verts, [(at(i, k), at(i + 1, k), at(i + 1, k + 1), at(i, k + 1)) for i in range(nz) for k in range(nx)])


def bar():
    n = 32
    verts = [(x, BAR * math.cos(2 * math.pi * k / n), BAR_Z + BAR * math.sin(2 * math.pi * k / n)) for x in (-0.25, 0.25) for k in range(n)]
    faces = [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    return link("Bar", verts, faces)


def told():
    with_scene = importlib.import_module(pkg + ".core.encoder.params")
    from_fps = importlib.import_module(pkg + ".core.encoder").resolve_solver_fps(state)
    params = with_scene._encode_scene_params(bpy.context, state, from_fps)
    return {k: round(params[k], 4) for k in ("inactive-momentum", "stitch-closing") if k in params}


def early():
    return [(item["object"], item["frame"]) for item in must("check_start_pose")["moves_early"]]


def at(name):
    obj = bpy.data.objects[name].evaluated_get(bpy.context.evaluated_depsgraph_get())
    co = np.empty(len(obj.data.vertices) * 3, np.float32)
    obj.data.vertices.foreach_get("co", co)
    m = np.array(obj.matrix_world)
    return co.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]


def solved():
    dh.build_and_wait(*dh.encode_payload(), message="sewfirst:build", timeout=120.0)
    dh.run_and_wait(timeout=900.0)
    dh.force_frame_query(expected_frames=FRAMES - 1, timeout=30.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    out = {"shoulder": [], "flap": [], "out": [], "off": []}
    for frame in range(1, FRAMES + 1):
        scene.frame_set(frame)
        f, b, p = at("Front"), at("Back"), at("Flap")
        out["shoulder"].append(round(1000 * float(np.linalg.norm(f[:NX + 1] - b[:NX + 1], axis=1).max()), 1))
        out["flap"].append(round(1000 * float(np.linalg.norm(p[:FX + 1] - f[LINE], axis=1).max()), 1))
        # How far the lower edge of the flap stands out, as a part of its height.
        out["out"].append(round(-float((p[-(FX + 1):] - p[:FX + 1])[:, 1].mean()) / FLAP_H, 2))
        out["off"].append(round(1000 * float(abs(f[:NX + 1, 1].mean())), 1))
    scene.frame_set(1)
    bpy.ops.solver.clear_animation("EXEC_DEFAULT")
    dh.settle_idle(timeout=15.0)
    return out


try:
    dh = DriverHelpers(pkg, result)
    solver, scene = dh.api.solver, bpy.context.scene
    sew_first, tailor = mod("core.sew_first"), bpy.ops.object
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "sewfirst.blend")
    dh.configure_state(project_name="sewfirst", frame_count=FRAMES, frame_rate=FPS, step_size=0.002)
    state = scene.zozo_contact_solver.state
    state.disable_contact, state.air_density = False, 0.001
    body_obj = bar()

    # ----- A, B -----------------------------------------------------
    still = solver.create_group("Body", "STATIC").add("Bar")
    state.sew_first_frames = SEW
    alone = told()
    state.sew_first_frames = 0
    sheet("Front", -0.05, TOP, W, H, NX, NZ)
    sheet("Back", 0.05, TOP, W, H, NX, NZ)
    sheet("Flap", -0.08, FLAP_Z, FLAP_W, FLAP_H, FX, FZ)
    cloth = solver.create_group("Cloth", "SHELL").add("Front", "Back", "Flap")
    for name in ("Body", "Cloth"):
        group = {"Body": still, "Cloth": cloth}[name]
        group.param.use_group_bounding_box_diagonal = False
        group.param.contact_gap = 0.001
    bpy.context.view_layer.update()
    solver.sew_seam("Front", list(range(NX + 1)), "Back", list(range(NX + 1)), weld=True)
    solver.sew_seam("Flap", list(range(FX + 1)), "Front", LINE)
    pressed = []
    for rate in (24, 30):
        state.frame_rate = rate
        for _ in range(2):
            tailor.tailor_sew_first("EXEC_DEFAULT", True)
            pressed.append(state.sew_first_frames)
    state.frame_rate = FPS
    record("A_one_press_is_one_second", pressed == [24, 0, 30, 0], pressed)

    ways = {"off": told()}
    state.sew_first_frames = SEW
    ways["on"] = told()
    state.time_scale = 0.5
    ways["half speed"] = told()
    state.time_scale = 1.0
    state.inactive_momentum_frames = 36
    ways["longer still"] = told()
    state.inactive_momentum_frames = 0
    solver.param.gravity = (0, 0, -0.5)
    solver.param.dyn("gravity").time(12).hold().time(30).change((0, 0, -9.8))
    encode_keys = lambda: importlib.import_module(pkg + ".core.encoder.scene_anim").encode_scene_param_anim(state, FPS, 1, FRAMES)
    keyed = encode_keys()
    state.sew_first_frames = 0
    same = repr(keyed) == repr(encode_keys()) and "gravity" in keyed
    record("B_what_the_solver_is_told", same and alone == {} and ways == {
        "off": {}, "on": {"inactive-momentum": 1.0, "stitch-closing": 1.0},
        "half speed": {"inactive-momentum": 2.0, "stitch-closing": 2.0},
        "longer still": {"inactive-momentum": 1.5, "stitch-closing": 1.0}},
        {**ways, "no cloth": alone, "gravity keys kept": same})

    # ----- E, by hand -----------------------------------------------
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="sewfirst")
    solver.param.frame_count = FRAMES
    by_hand = solved()
    solver.param.dyn("gravity").clear()
    solver.param.gravity = (0, 0, -9.8)

    # ----- C --------------------------------------------------------
    solver.param.sew_first_frames = SEW
    seen, epoch_kept = {"still": early()}, []
    for key, x in ((10, 0.0), (20, 0.1)):
        body_obj.location.x = x
        body_obj.keyframe_insert("location", frame=key)
        epoch_kept.append(len(sew_first.found(scene, 1)))
    scene.frame_set(1)
    seen["own keys"] = early()
    state.sew_first_frames = 6
    seen["sewn before"] = early()
    state.sew_first_frames = SEW
    keyed_action = body_obj.animation_data.action
    body_obj.animation_data_clear()
    carrier = bpy.data.objects.new("Carrier", None)
    scene.collection.objects.link(carrier)
    body_obj.parent = carrier
    carrier.animation_data_create().action = keyed_action
    if keyed_action.slots:
        carrier.animation_data.action_slot = keyed_action.slots[0]
    scene.frame_set(1)
    seen["parent"] = early()
    body_obj.parent = None
    bpy.data.objects.remove(carrier)
    body_obj.location.x = 0.0
    bpy.context.view_layer.update()
    root = scene.zozo_contact_solver
    row = next(a for g in (root.object_group_0, root.object_group_1) if g.object_type == "STATIC" for a in g.assigned_objects)
    op = row.static_ops.add()
    op.op_type, op.frame_start, op.frame_end = "MOVE_BY", 5, 15
    seen["operation"] = early()
    epoch_kept.append(len(sew_first.found(scene, 1)))
    op.frame_start, op.frame_end = 30, 40
    epoch_kept.append(len(sew_first.found(scene, 1)))
    row.static_ops.clear()
    body_obj.shape_key_add(name="Basis")
    bend = body_obj.shape_key_add(name="Bend")
    for v in bend.data:
        v.co.z += 0.05
    for key, value in ((12, 0.0), (20, 1.0)):
        bend.value = value
        bend.keyframe_insert("value", frame=key)
    scene.frame_set(1)
    solver.recapture_all_deformations(wait=True)
    seen["capture"] = early()
    record("C_a_body_that_moves_early", seen["still"] == [] and seen["sewn before"] == [] and epoch_kept == [0, 1, 1, 0]
           and all(seen[k] and seen[k][0][0] == "Bar" and seen[k][0][1] in at_ for k, at_ in (
               ("own keys", (11,)), ("parent", (11,)), ("operation", (6,)), ("capture", (13, 14)))),
           {**seen, "seen without an object update": epoch_kept})
    solver.clear_all_deformations()
    body_obj.data.shape_keys.animation_data_clear()
    body_obj.shape_key_clear()

    # ----- D --------------------------------------------------------
    must("set_scene_parameters", sew_first_frames=12)
    twelve = state.sew_first_frames, must("get_scene_parameters")["parameters"]["sew_first_frames"]
    solver.param.sew_first_frames = SEW
    record("D_calls", twelve == (12, 12) and state.sew_first_frames == SEW, twelve)

    # ----- E, F -----------------------------------------------------
    sewn = solved()
    last = {k: v[-1] for k, v in sewn.items()}
    # By hand the flap passes the mark that Sew First keeps it under, and the
    # seam goes well past its own. How far depends on the Newton steps: over 1
    # to 12 of them the flap stands out 0.61 to 0.95 and the seam is 6.8 to
    # 12.4 mm off, where Sew First gives 0.43 and 0.2 at most.
    record("E_the_flap_lies_down",
           max(by_hand["out"]) > 0.5 > max(sewn["out"]) and abs(last["out"]) < 0.15
           and by_hand["off"][-1] > 5.0 and last["off"] < 2.0,
           {"by hand": by_hand, "sew first": sewn})
    gaps = [sewn[k] for k in ("shoulder", "flap")]
    even = [[round(g[0] * (1 - k / SEW), 1) for k in range(SEW + 1)] for g in gaps]
    away = [max(abs(a - b) for a, b in zip(g, e)) / g[0] for g, e in zip(gaps, even)]
    record("F_an_even_pace", all(a < 0.15 for a in away) and all(g[SEW + 1] < 2.0 for g in gaps),
           {"farthest from even, part of the gap": [round(a, 2) for a in away], "gaps": gaps})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=1500.0)
