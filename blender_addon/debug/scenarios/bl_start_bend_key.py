# File: scenarios/bl_start_bend_key.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Start From This Frame on a curved, stiff strip, as a waistband is: flat as cut,
# and bent at rest as its shape key "Curve" says. For real.
#
#   A. refusals: the start shape as the bend, the Basis as the reference key, the
#      whole mix, a second key, and a reference key that shapes the cloth itself
#      (Value, driver, Shape Key Lock) are refused by name and change nothing.
#   B. the_bend_stays: started from the last frame, the mesh and its Basis are that
#      frame, the key is as before, and so are the bend and the cut that are sent.
#   C. bends_as_before: the second solve goes on from there, and the strip keeps
#      its curve.
#   D. back: Back to the First Start puts the mesh and the Basis back, not the key.
#   E. two_passes: started from the frame, it runs in two passes, and the refined
#      key still holds the curve.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
NEEDS_EVENT_LOOP = True

_CHECKS = (
    "A_refusals",
    "B_the_bend_stays",
    "C_bends_as_before",
    "D_back",
    "E_two_passes",
)

_DRIVER_BODY = r"""
import time

import numpy as np

PROJECT = "start_bend_key"
FRAMES, NX, NZ, STEP, RADIUS = 20, 25, 4, 0.0125, 0.1
try:
    dh = DriverHelpers(pkg, result)
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    turn = [i * STEP / RADIUS for i in range(NX)]
    mesh = bpy.data.meshes.new("Band")
    mesh.from_pydata([(RADIUS * np.cos(t), RADIUS * np.sin(t), -k * STEP) for k in range(NZ) for t in turn], [],
                     [(k*NX+i, k*NX+i+1, (k+1)*NX+i+1, (k+1)*NX+i) for k in range(NZ - 1) for i in range(NX - 1)])
    band = bpy.data.objects.new("Band", mesh)
    bpy.context.scene.collection.objects.link(band)
    cut = mesh.uv_layers.new(name="Cut")
    for loop in mesh.loops:
        k, i = divmod(loop.vertex_index, NX)
        cut.uv[loop.index].vector = (i * STEP, -k * STEP)
    band.shape_key_add(name="Basis")
    band.shape_key_add(name="Curve")
    band.vertex_groups.new(name="Held").add([k * NX + i for k in range(NZ) for i in (0, 1)], 1.0, "REPLACE")
    dh.save_blend(PROBE_DIR, "start_bend_key.blend")
    root = dh.configure_state(project_name=PROJECT, frame_count=FRAMES, frame_rate=25, gravity=(0.0, 0.0, -9.8))
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=PROJECT)
    solver = mod("ops.api").solver
    cloth = solver.create_group("Cloth", type="SHELL")
    cloth.add("Band").create_pin("Band", "Held")
    cloth.param.bend = 20.0
    solver.set_rest_shape_source(group_uuid=cloth.uuid, object_name="Band", source="UV_PATTERN", pattern_uv_map="Cut")
    group = next(g for g in dh.groups.iterate_active_object_groups(bpy.context.scene) if g.name == "Cloth")
    row, state = group.assigned_objects[0], root.state
    group.bend_rest_angle_source = "FROM_REFERENCE"
    encoder = mod("core.encoder")

    def curve():
        must("set_bend_reference_shape_key", group_uuid=cloth.uuid, object_name="Band", shape_key_name="Curve")

    def co(data):
        out = np.empty(3 * len(data), dtype=np.float32)
        data.foreach_get("co", out)
        return out.reshape(-1, 3)

    def key(name):
        return co(band.data.shape_keys.key_blocks[name].data)

    def sent():
        for g in DriverHelpers.decode_addon_blob(encoder.prepare_upload(bpy.context)[0]):
            for o in g.get("object", []) if isinstance(g, dict) else ():
                if o["name"] == "Band":
                    return [np.asarray(o[k], dtype=np.float64).reshape(-1, 3) for k in ("bend_rest_vert", "rest_vert")]

    def solve(tag):
        bpy.context.scene.frame_set(1)
        data, param, _d, _h = encoder.prepare_upload(bpy.context)
        dh.build_and_wait(data, param, tag, timeout=120.0)
        dh.run_and_wait(timeout=180.0)
        dh.force_frame_query(expected_frames=FRAMES - 1, timeout=15.0)
        dh.settle_idle(timeout=15.0)
        dh.fetch_and_drain()
        return np.array(dh.read_pc2(dh.find_pc2_for(band)), dtype=np.float64)

    def turned(points):
        # How far the strip turns from one end to the other, in degrees, seen in space.
        line = points.reshape(-1, NX, 3).mean(axis=0) if len(points) == NX * NZ else points
        way = np.diff(line, axis=0)
        way /= np.linalg.norm(way, axis=1, keepdims=True)
        return float(np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1.0, 1.0))).sum())

    ops = mod("ui.dynamics.start_frame_ops")

    def start():
        # As the button does. Returns the refusal, or "".
        bpy.context.scene.frame_set(FRAMES)
        op = dh.staged_stub(ops.OBJECT_OT_StartFromFrame)
        op.pieces, op.frame = ops.get_object_uuid(band), ops._NOWHERE
        if op.execute(bpy.context) == {"RUNNING_MODAL"}:
            end = time.time() + 60.0
            while not op.is_complete():
                dh.facade.tick()
                time.sleep(0.02)
                if time.time() > end:
                    raise RuntimeError("the frame did not arrive in a minute")
            op.on_complete(bpy.context)
        return op.error() or ""

    def session():
        curve()
        first, held = co(band.data.vertices), key("Curve")
        before = sent()
        run = solve("first")

        # ----- A
        keys, said = band.data.shape_keys, {}

        def refused(name):
            said[name] = start()

        group.bend_rest_angle_source = "FROM_GEOMETRY"
        refused("start shape")
        group.bend_rest_angle_source = "FLAT"
        refused("unused key")
        group.bend_rest_angle_source = "FROM_REFERENCE"
        must("set_bend_reference_shape_key", group_uuid=cloth.uuid, object_name="Band", shape_key_name="Basis")
        refused("basis")
        must("set_bend_reference_shape_key_mix", group_uuid=cloth.uuid, object_name="Band")
        refused("mix")
        curve()
        keys.key_blocks["Curve"].value = 0.5
        refused("value")
        keys.key_blocks["Curve"].value = 0.0
        keys.key_blocks["Curve"].driver_add("value").driver.expression = "0"
        refused("driver")
        keys.animation_data_clear()
        band.active_shape_key_index, band.show_only_shape_key = 1, True
        refused("lock")
        band.show_only_shape_key = False
        extra = band.shape_key_add(name="Extra")
        refused("second key")
        band.shape_key_remove(extra)
        words = {"start shape": "with a shape key that holds the bend", "unused key": "Remove the shape keys", "basis": "holds the bend",
                 "mix": "holds the bend", "value": "Set its Value to 0", "driver": "Set its Value to 0", "lock": "Shape Key Lock off",
                 "second key": "Remove the shape keys"}
        record("A_refusals", all(words[k] in said[k] for k in words) and (co(band.data.vertices) == first).all()
               and (key("Basis") == first).all() and (key("Curve") == held).all(), {"said": said})

        # ----- B
        reply = start()
        moved = float(np.linalg.norm(co(band.data.vertices) - first, axis=1).max())
        after = sent()
        record("B_the_bend_stays",
               not reply and moved > 0.002
               and np.abs(co(band.data.vertices) - run[-1]).max() < 1e-4 and (key("Basis") == co(band.data.vertices)).all()
               and (key("Curve") == held).all() and all((x == y).all() for x, y in zip(before, after)) and np.allclose(before[0], held),
               {"reply": reply, "moved": moved, "off the frame": float(np.abs(co(band.data.vertices) - run[-1]).max()),
                "bend moved": float(np.abs(before[0] - after[0]).max()), "cut moved": float(np.abs(before[1] - after[1]).max())})

        # ----- C
        again = solve("second")
        bent = [turned(held), turned(run[-1]), turned(again[-1])]
        record("C_bends_as_before", np.abs(again[0] - run[-1]).max() < 1e-4 and bent[2] > 0.8 * bent[0], {"turned": bent})

        # ----- D
        must("back_to_first_start", object_names=["Band"])
        record("D_back", (co(band.data.vertices) == first).all() and (key("Basis") == first).all() and (key("Curve") == held).all(),
               {"off": float(np.abs(key("Basis") - first).max())})

        # ----- E
        solve("third")
        reply = start()
        begin = co(band.data.vertices)
        state.run_passes, state.run_max_increase = 2, 2.0
        bpy.ops.object.run_shell_passes()
        waited = 0.0
        while waited < 150.0:
            done = must("get_remote_status")["passes"]
            if done["state"] != "RUNNING":
                break
            waited += 0.1
            yield 0.1
        count = len(band.data.vertices)
        out = np.hypot(*key("Curve")[:, :2].T)
        record("E_two_passes",
               not reply and done["state"] == "FINISHED" and count > NX * NZ
               and np.abs(key("Basis")[:NX * NZ] - begin).max() == 0.0 and np.abs(key("Curve")[:NX * NZ] - held).max() == 0.0
               and abs(out - RADIUS).max() < 0.001,
               {"reply": reply, "status": done, "vertices": count, "off the curve": float(abs(out - RADIUS).max())})
    steps = session()

    def advance():
        try:
            return next(steps)
        except StopIteration:
            pass
        except Exception as exc:
            failed(exc)
        return None

    DEFERRED = advance
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=300.0)
