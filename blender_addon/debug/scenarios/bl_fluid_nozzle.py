# File: scenarios/bl_fluid_nozzle.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The air nozzle: a generated emitter that blows along its own Z axis. It
# starts no solve and connects to no server.
#
# Subtests:
#   A. the_operator_adds_one: with no simulator it makes one, the nozzle is at
#      the 3D cursor, selected, an emitter with aim OBJECT that can be sent.
#   B. the_payload_follows_the_object: the speed goes out along the object's
#      own Z with `follow` set, the matrices turn that Z onto the object's axis
#      in the solver's axes, and a world-velocity emitter goes out as before.
#   C. tools_and_api: add_air_nozzle places, aims and sizes a nozzle from the
#      MCP tool and the Python API, and refuses a size of 0 leaving nothing.
#   D. the_handles_and_aim: what the two viewport handles and Aim at Point
#      write.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r


NEEDS_BLENDER = True
# Nothing in it is backend-specific: it starts no solve.
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import traceback

import numpy as np
from mathutils import Vector

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})


def mod(name):
    return __import__(pkg + "." + name, fromlist=["_"])


try:
    dh = DriverHelpers(pkg, result)
    solver = dh.api.solver
    model, nozzle = mod("models.fluid_sims"), mod("models.nozzle")
    params = mod("core.encoder.params")
    scene = bpy.context.scene
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj)
    dh.save_blend(PROBE_DIR, "fluid_nozzle.blend")
    root = dh.configure_state(project_name="fluid_nozzle", frame_count=6)
    state = root.state
    bpy.ops.mesh.primitive_grid_add(x_subdivisions=4, y_subdivisions=4)
    bpy.context.object.name = "Sheet"
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Sheet")

    def entries():
        bpy.context.view_layer.update()
        return params._build_param_dict(bpy.context)["fluid_sim"]["sims"][0]["emitters"]

    # ----- A --------------------------------------------------------
    scene.cursor.location = (0.5, -0.25, 1.0)
    bpy.ops.scene.fluid_nozzle_add()
    sim = model.active_sim(state)
    obj = bpy.context.active_object
    emitter = sim.emitters[0]
    origin, _, axis = nozzle.frame(obj)
    seen = {"sims": len(state.fluid_sims), "name": obj.name, "selected": obj.select_get(),
            "aim": emitter.aim, "speed": emitter.speed, "at": list(origin), "axis": list(axis),
            "problem": model.emitter_problem(scene, emitter), "idle": model.emitter_is_idle(emitter),
            "size": nozzle.opening_size(obj), "active": nozzle.active_nozzle(bpy.context) is not None}
    dh.record("A_the_operator_adds_one",
              seen["sims"] == 1 and seen["selected"] and seen["aim"] == "OBJECT" and seen["active"]
              and (origin - scene.cursor.location).length < 1e-6
              and (axis - Vector((1, 0, 0))).length < 1e-6
              and not seen["problem"] and not seen["idle"] and abs(seen["size"] - 0.1) < 1e-3, seen)

    bpy.ops.scene.fluid_nozzle_aim("EXEC_DEFAULT", point=(0.5, 2.0, 1.0))
    bpy.ops.scene.fluid_nozzle_drag("EXEC_DEFAULT", what="SPEED", value=12.0)
    bpy.ops.scene.fluid_nozzle_drag("EXEC_DEFAULT", what="RADIUS", value=0.08)
    bpy.context.view_layer.update()
    seen = {"axis": list(nozzle.frame(obj)[2]), "speed": emitter.speed,
            "size": nozzle.opening_size(obj)}
    dh.record("D_the_handles_and_aim",
              (nozzle.frame(obj)[2] - Vector((0, 1, 0))).length < 1e-5 and seen["speed"] == 12.0
              and abs(seen["size"] - 0.16) < 1e-4, seen)

    # ----- B --------------------------------------------------------
    cloth.param.fluid_sim = sim.name
    obj.rotation_euler = (0.3, 1.1, -0.7)
    obj.scale = (2.0, 0.5, 1.0)
    emitter.speed = 7.0
    entry = entries()[0]
    matrix = np.asarray(entry["transforms"], float)[0]
    turned = matrix[:, :3] @ np.asarray(entry["velocity"], float)
    turned /= np.linalg.norm(turned)
    bpy.context.view_layer.update()
    z = nozzle.frame(obj)[2]
    yup = np.array([z.x, z.z, -z.y])
    emitter.aim = "WORLD"
    emitter.velocity = (1.0, 2.0, 3.0)
    world = entries()[0]
    seen = {"velocity": list(entry["velocity"]), "follow": entry.get("follow"),
            "turned": turned.tolist(), "expect": yup.tolist(),
            "world": np.asarray(world["velocity"], float).tolist(), "world_follow": "follow" in world}
    dh.record("B_the_payload_follows_the_object",
              seen["velocity"] == [0.0, 0.0, 7.0] and seen["follow"] is True
              and float(np.abs(turned - yup).max()) < 1e-5
              and seen["world"] == [1.0, 3.0, -2.0] and not seen["world_follow"], seen)

    # ----- C --------------------------------------------------------
    name = solver.add_air_nozzle(sim.name, shape="SLOT", width=0.2, height=0.03,
                                 location=(1.0, 0.0, 0.0), direction=(0.0, 0.0, -1.0), speed=3.0)
    bpy.context.view_layer.update()
    second = scene.objects[name]
    origin, _, axis = nozzle.frame(second)
    before = len(bpy.data.objects), len(bpy.data.meshes)
    try:
        solver.add_air_nozzle(sim.name, radius=0.0)
        why = ""
    except ValueError as exc:
        why = str(exc)
    seen = {"name": name, "at": list(origin), "axis": list(axis),
            "size": nozzle.opening_size(second), "refused": why,
            "left": [before, (len(bpy.data.objects), len(bpy.data.meshes))]}
    dh.record("C_tools_and_api",
              (origin - Vector((1, 0, 0))).length < 1e-6 and (axis - Vector((0, 0, -1))).length < 1e-6
              and abs(seen["size"] - 0.03) < 1e-4 and "above 0" in why
              and seen["left"][0] == seen["left"][1], seen)
except Exception:
    result["errors"].append(traceback.format_exc())
"""

_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
