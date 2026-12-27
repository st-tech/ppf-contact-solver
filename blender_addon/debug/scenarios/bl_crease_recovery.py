# File: scenarios/bl_crease_recovery.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Bend Recovery, Creep Max Speed (public issues 179 and 180) and Repeatable
# Runs (issue 178), set in Blender and carried to the solved cloth.
#
#   A. values_are_sent: the group's two values reach the parameters under the
#      solver's names, 0 while Bend Plasticity is off, and Repeatable Runs is
#      sent as it is set.
#   B. plain_keeps_its_crease: a strip bent to a loop quickly and let go with
#      Bend Plasticity alone stays bent. The control of C and D.
#   C. recovery_opens_it: the same strip with Bend Recovery gets flat again.
#   D. fast_bending_takes_no_crease: the same strip with a Creep Max Speed far
#      below the speed it is bent at gets flat again.
#   E. greyed_values_are_refused: set_group_material_properties refuses both
#      values while nothing on the group makes creases, and takes them with
#      Bend Plasticity on in the same call.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The solve is real: the emulator has no elasticity.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

FRAME_COUNT = 150
CLOSED = 40
NX, NY, STEP = 5, 25, 0.005
LENGTH = (NY - 1) * STEP
CLOTH = dict(shell_density=0.2, shell_young_modulus=5000.0, bend=20.0, bending_damping=0.02, enable_strain_limit=False)
CREASE = dict(enable_bend_plasticity=True, bend_plasticity=20.0)
STRIPS = {
    "Plain": CREASE,
    "Recovers": dict(CREASE, bend_recovery=8.0),
    "Fast": dict(CREASE, bend_creep_max_speed=0.02),
    "Off": dict(bend_recovery=8.0, bend_creep_max_speed=0.02),
}


def strip(name, x):
    # A flat strip along Y. The first two rows are held, the last two moved.
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([(x + i * STEP, k * STEP, 0.0) for k in range(NY) for i in range(NX)], [],
                     [(k * NX + i, k * NX + i + 1, (k + 1) * NX + i + 1, (k + 1) * NX + i)
                      for k in range(NY - 1) for i in range(NX - 1)])
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.vertex_groups.new(name="Held").add(list(range(2 * NX)), 1.0, "REPLACE")
    obj.vertex_groups.new(name="Moved").add(list(range((NY - 2) * NX, NY * NX)), 1.0, "REPLACE")
    return obj


try:
    dh = DriverHelpers(pkg, result)
    uuid_of = __import__(pkg + ".core.uuid_registry", fromlist=["x"]).get_or_create_object_uuid
    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    group_tools = __import__(pkg + ".mcp.handlers.group", fromlist=["refuse_unshown_material"])
    groups = __import__(pkg + ".models.groups", fromlist=["x"])
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    dh.save_blend(PROBE_DIR, "crease_recovery.blend")
    root = dh.configure_state(project_name="crease_recovery", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    solver = dh.api.solver
    strips = {}
    for k, (name, values) in enumerate(STRIPS.items()):
        obj = strips[name] = strip(name, 0.1 * k)
        group = solver.create_group(name, "SHELL")
        for key, value in dict(CLOTH, **values).items():
            setattr(group.param, key, value)
        group.add(obj.name)
        group.create_pin(obj.name, "Held")
        moved = group.create_pin(obj.name, "Moved")
        moved.move_by((0.0, -0.3 * LENGTH, 0.3 * LENGTH), 1, CLOSED // 2)
        moved.move_by((0.0, -0.5 * LENGTH, -0.25 * LENGTH), CLOSED // 2, CLOSED)
        moved.unpin(CLOSED + 1)

    # ----- A ------------------------------------------------------
    def sent():
        data, param, _d, _h = encoder.prepare_upload(bpy.context)
        tree = DriverHelpers.decode_addon_blob(param)
        rows = {}
        for name, obj in strips.items():
            values = next(p for p, _names, uuids in tree["group"] if uuid_of(obj) in uuids)
            rows[name] = [round(float(values[k]), 5) for k in ("bend-recovery", "bend-creep-max-speed")]
        return data, param, rows, tree["scene"]["repeatable"]

    off = sent()[3]
    root.state.repeatable = True
    data_bytes, param_bytes, rows, on = sent()
    want = {"Plain": [0.0, 0.0], "Recovers": [8.0, 0.0], "Fast": [0.0, 0.02], "Off": [0.0, 0.0]}
    dh.record("A_values_are_sent", rows == want and off is False and on is True,
              {"sent": rows, "expected": want, "repeatable": [off, on]})

    # ----- E ------------------------------------------------------
    plain = next(g for g in groups.iterate_active_object_groups(bpy.context.scene) if g.name == "Off")

    def refused(values):
        try:
            group_tools.refuse_unshown_material(plain, values)
        except Exception as exc:
            return str(exc)
        return None

    alone = [refused({"bend_recovery": 1.0}), refused({"bend_creep_max_speed": 1.0})]
    together = refused({"enable_bend_plasticity": True, "bend_recovery": 1.0, "bend_creep_max_speed": 1.0})
    dh.record("E_greyed_values_are_refused",
              all(m and "enable_bend_plasticity" in m for m in alone) and together is None,
              {"alone": alone, "together": together})

    # ----- B, C, D ------------------------------------------------
    # Repeatable Runs is refused by Metal and ROCm, which A has no part in.
    if "<<BACKEND>>" not in ("cuda", "cpu"):
        root.state.repeatable = False
        data_bytes, param_bytes, _rows, _on = sent()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "crease_recovery:build", timeout=120.0)
    dh.run_and_wait(timeout=240.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def turned(rows):
        # Degrees the strip turns through from one end to the other.
        middle = rows.reshape(-1, NX, 3).mean(axis=1)
        way = np.diff(middle, axis=0)
        way /= np.linalg.norm(way, axis=1)[:, None]
        return float(np.degrees(np.arccos(np.clip((way[1:] * way[:-1]).sum(axis=1), -1.0, 1.0)).sum()))

    frames = {n: dh.read_pc2(dh.find_pc2_for(o)) for n, o in strips.items()}
    closed = {n: turned(m[CLOSED - 1]) for n, m in frames.items()}
    after = {n: float(np.mean([turned(f) for f in m[-15:]])) for n, m in frames.items()}
    said = {"closed_deg": closed, "after_deg": after}
    dh.record("B_plain_keeps_its_crease", closed["Plain"] > 180.0 and after["Plain"] > 0.6 * closed["Plain"], said)
    dh.record("C_recovery_opens_it", closed["Recovers"] > 180.0 and after["Recovers"] < 0.25 * after["Plain"], said)
    dh.record("D_fast_bending_takes_no_crease", closed["Fast"] > 180.0 and after["Fast"] < 0.25 * after["Plain"], said)

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
        .replace("<<BACKEND>>", str(ctx.backend))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 400.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
