# File: scenarios/bl_start_trims.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Start From This Frame with a trimming that takes part in the solve: a button on
# a strip that falls and swings, sewn to a second strip as well. For real.
#
#   A. refusals: a button that is out of its group, or that has keyframes, is
#      named, and nothing changes.
#   B. goes_along: with the strip alone chosen, the button and the strip behind it
#      start where the frame has them, the button by its place and turn. A drawn
#      part fastened to the button follows.
#   C. no_jump: the next solve begins there and the button stays on its place.
#   D. twice: a second start is one more step, and the first place stays the same.
#   E. back: Back to the First Start puts place, turn and the record back.
#   F. sewn_on_later: a button sewn on at a later start has no first place, and
#      Back names it.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = ("A_refusals", "B_goes_along", "C_no_jump", "D_twice", "E_back", "F_sewn_on_later")

_DRIVER_BODY = r"""
import time

import bmesh
import numpy as np

FRAMES, NX, NY = 12, 11, 17
try:
    dh = DriverHelpers(pkg, result)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    scene = bpy.context.scene
    flat = np.array([(0.01 * i - 0.05, -0.01 * j) for j in range(NY) for i in range(NX)])

    def strip(name, z):
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(x, y, z) for x, y in flat], [],
                         [(j*NX+i, (j+1)*NX+i, (j+1)*NX+i+1, j*NX+i+1) for j in range(NY - 1) for i in range(NX - 1)])
        of = [loop.vertex_index for loop in mesh.loops]
        mesh.uv_layers.new(name="Cut").uv.foreach_set("vector", flat[of].astype("f4").ravel())
        obj = bpy.data.objects.new(name, mesh)
        scene.collection.objects.link(obj)
        obj.vertex_groups.new(name="top").add(list(range(NX)), 1.0, "REPLACE")
        return obj

    front, behind = strip("Front", 0.0), strip("Behind", -0.004)
    bm = bmesh.new()
    bmesh.ops.create_cone(bm, cap_ends=True, cap_tris=True, segments=16, radius1=0.005, radius2=0.005, depth=0.0015)
    bmesh.ops.triangulate(bm, faces=list(bm.faces))
    disc = bpy.data.meshes.new("Button")
    bm.to_mesh(disc)
    bm.free()
    button = bpy.data.objects.new("Button", disc)
    button.scale = (2.0, 2.0, 2.0)
    prong_mesh = bpy.data.meshes.new("Prong")
    prong_mesh.from_pydata([(0.0, -0.115, 0.006), (0.012, -0.115, 0.006), (0.0, -0.113, 0.009)], [], [(0, 1, 2)])
    prong = bpy.data.objects.new("Prong", prong_mesh)
    for obj in (button, prong):
        scene.collection.objects.link(obj)
    bpy.context.view_layer.update()
    dh.save_blend(PROBE_DIR, "start_trims.blend")
    solver = dh.api.solver
    solver.clear()
    root = dh.configure_state(project_name="start_trims", frame_count=FRAMES, frame_rate=30, gravity=(0.0, 0.0, -9.8))
    root.state.disable_contact = False
    cloth = solver.create_group("Cloth", "SHELL")
    for obj in (front, behind):
        cloth.add(obj.name)
        cloth.create_pin(obj.name, "top")
        solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name=obj.name, source="UV_PATTERN", pattern_uv_map="Cut")
    solver.fasten("Button", "Front", at=(0.0, -0.12), lift=0.001)
    solver.fasten("Button", "Front", simulate=True, grams=2.0, points=[0, 4, 8, 12], also=[{"piece": "Behind", "vertices": [2, 10]}])
    solver.fasten("Prong", "Button")
    ops, trims = mod("ui.dynamics.start_frame_ops"), mod("mesh_ops.trim_ops")
    encoder = mod("core.encoder")

    def shown(obj):
        bpy.context.view_layer.update()
        seen = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
        return np.array([(seen.matrix_world @ v.co)[:] for v in seen.data.vertices])

    def state_of():
        bpy.context.view_layer.update()
        co = [np.array([v.co[:] for v in o.data.vertices]) for o in (front, behind, button)]
        return co + [np.array(button.matrix_world)]

    def solve(tag):
        scene.frame_set(1)
        data, param, _d, _h = encoder.prepare_upload(bpy.context)
        if tag == "first":
            dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name="start_trims")
        dh.build_and_wait(data, param, tag, timeout=120.0)
        dh.run_and_wait(timeout=180.0)
        dh.force_frame_query(expected_frames=FRAMES - 1, timeout=15.0)
        dh.settle_idle(timeout=15.0)
        dh.fetch_and_drain()
        out = {}
        for obj in (front, behind, button):
            at, m = np.asarray(dh.read_pc2(dh.find_pc2_for(obj)), dtype=np.float64), np.array(obj.matrix_world)
            out[obj.name] = at @ m[:3, :3].T + m[:3, 3]
        return out

    def start():
        # As the button does, with the front strip alone chosen. Returns the refusal, or "".
        scene.frame_set(FRAMES)
        op = dh.staged_stub(ops.OBJECT_OT_StartFromFrame)
        op.pieces, op.frame = ops.get_object_uuid(front), ops._NOWHERE
        if op.execute(bpy.context) == {"RUNNING_MODAL"}:
            end = time.time() + 60.0
            while not op.is_complete():
                dh.facade.tick()
                time.sleep(0.02)
                if time.time() > end:
                    raise RuntimeError("the frame did not arrive in a minute")
            op.on_complete(bpy.context)
        return op.error() or ""

    def far(a, b):
        return float(np.linalg.norm(a - b, axis=-1).max())

    UNDER = int(np.argmin(np.linalg.norm(flat - (0.0, -0.12), axis=1)))

    def off(run, k):
        return float(np.linalg.norm(run["Button"][k].mean(axis=0) - run["Front"][k][UNDER]))

    begin, record_, group = state_of(), button[trims.KEY], trims._group_of(scene, button)
    run = solve("first")

    # ----- A
    row = next(a for a in group.assigned_objects if a.name == "Button")
    row.included = False
    out = start()
    row.included = True
    button.keyframe_insert("location", frame=1)
    keyed = start()
    button.animation_data_clear()
    record("A_refusals", "'Button' is sewn to 'Front' and takes no part" in out and "place 'Button'" in keyed
           and all((x == y).all() for x, y in zip(state_of(), begin)), {"out": out, "keyed": keyed})

    # ----- B
    scene.frame_set(FRAMES)
    drawn = shown(prong)
    said = start()
    now = {o.name: shown(o) for o in (front, behind, button)}
    miss = {name: far(now[name], run[name][-1]) for name in now}
    turn = np.array(button.matrix_world)[:3, :3] / 2.0
    tilt = float(np.degrees(np.arccos(np.clip(turn[2, 2], -1.0, 1.0))))
    follows = far(shown(prong), drawn)
    record("B_goes_along", not said and max(miss.values()) < 1e-4 and far(run["Button"][-1], run["Button"][0]) > 0.03 and tilt > 10.0
           and follows < 2e-4 and (state_of()[2] == begin[2]).all() and ops.start_frame_of(button) == FRAMES,
           {"said": said, "miss": miss, "tilt": tilt, "prong": follows, "frame": ops.start_frame_of(button)})

    # ----- C
    again = solve("second")
    step = {name: far(again[name][1], again[name][0]) for name in again}
    offs = [off(run, 0), off(run, -1), off(again, 0), off(again, -1)]
    record("C_no_jump", max(far(again[n][0], run[n][-1]) for n in again) < 1e-4 and max(step.values()) < 0.01
           and max(offs) - min(offs) < 0.002, {"first step": step, "from its place": offs})

    # ----- D
    kept = json.loads(button[trims.FIRST])
    said = start()
    held = json.loads(button[trims.FIRST])
    record("D_twice", not said and held == kept and far(shown(button), again["Button"][-1]) < 1e-4, {"said": said})

    # ----- E
    names = must("back_to_first_start", object_names=["Behind"])["objects"]
    ended = state_of()
    record("E_back", sorted(names) == ["Behind", "Button", "Front"] and all((x == y).all() for x, y in zip(ended[:3], begin))
           and np.abs(ended[3] - begin[3]).max() < 1e-6 and json.loads(button[trims.KEY]) == json.loads(record_)
           and trims.FIRST not in button, {"names": names, "off": float(np.abs(ended[3] - begin[3]).max())})

    # ----- F
    solve("third")
    said = start()
    solver.fasten("Button", "Front", simulate=False)
    solver.fasten("Button", "Front", simulate=True, points=[0, 4, 8, 12])
    refused = tool("back_to_first_start", object_names=["Front"]).get("message", "")
    solver.fasten("Button", "Front", simulate=False)
    must("back_to_first_start", object_names=["Front"])
    record("F_sewn_on_later", not said and "'Button' was sewn on at a later start" in refused and (state_of()[0] == begin[0]).all(),
           {"said": said, "refused": refused})
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=300.0)
