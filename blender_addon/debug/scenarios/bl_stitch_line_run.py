# File: scenarios/bl_stitch_line_run.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A stitch line drawn in the add-on acts in the simulation. Two flat sheets
# float freely, one with a gathering line across its middle.
#
# Subtests:
#   A. ``line_pulls_in``: the line ends clearly shorter than drawn, and the
#      sheet without one keeps its shape.
#   B. ``keyframed_shrink_refused``: Transfer names the sheet with the line,
#      and only when its own group is the one keyframed.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

import numpy as np

result.setdefault("errors", [])
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 8

try:
    dh = DriverHelpers(pkg, result)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    sheets = []
    for name, y in (("Stitched", 0.0), ("Plain", 3.0)):
        bpy.ops.mesh.primitive_grid_add(x_subdivisions=10, y_subdivisions=10, size=1.0,
                                        location=(0.0, y, 0.0))
        bpy.context.object.name = name
        sheets.append(bpy.context.object)
    stitched, plain = sheets
    bpy.context.view_layer.update()
    solver = dh.api.solver
    solver.add_stitch_line("Stitched", [(-0.41, 0.03, 0.0), (0.42, -0.04, 0.0)],
                           preset="GATHER", name="Gather")
    line = np.array(solver.get_stitch_lines("Stitched")[0]["edges"])

    dh.save_blend(PROBE_DIR, "stitch_line_run.blend")
    root = dh.configure_state(project_name="stitch_line_run", frame_count=FRAME_COUNT, frame_rate=30)
    cloth = solver.create_group("Cloth", "SHELL")
    cloth.add("Stitched")
    other = solver.create_group("Other", "SHELL")
    other.add("Plain")
    data, param = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data, param, "stitch_line_run:build")
    dh.run_and_wait(timeout=90.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    at = np.asarray(dh.read_pc2(dh.find_pc2_for(stitched)), dtype=np.float64)
    lengths = np.linalg.norm(at[:, line[:, 0]] - at[:, line[:, 1]], axis=2).sum(axis=1)
    still = np.asarray(dh.read_pc2(dh.find_pc2_for(plain)), dtype=np.float64)
    moved = float(np.abs(still - still[0]).max())
    dh.record("A_line_pulls_in", lengths[-1] < 0.95 * lengths[0] and moved < 1e-3,
              {"lengths": lengths.tolist(), "plain_moved": moved})

    def refusal(group, prop="shrink_x", start=1.0, end=0.9):
        slot = dh.groups.get_active_group_by_uuid(bpy.context.scene, group.uuid)
        setattr(slot, prop, start)
        slot.keyframe_insert(prop, frame=1)
        setattr(slot, prop, end)
        slot.keyframe_insert(prop, frame=5)
        try:
            dh.encode_payload()
            return ""
        except ValueError as exc:
            return str(exc)
        finally:
            slot.keyframe_delete(prop, frame=1)
            slot.keyframe_delete(prop, frame=5)
            setattr(slot, prop, start)

    own, others = refusal(cloth), refusal(other)
    dh.record("B_keyframed_shrink_refused",
              "Stitched" in own and "stitch lines" in own and others == "",
              {"own": own, "others": others})
    damped = {p: [refusal(g, p, 0.0, 0.1) for g in (cloth, other)]
              for p in ("deformation_damping", "bending_damping")}
    dh.record("C_keyframed_damping_refused",
              all("stitch lines" in a and p in a and b == "" for p, (a, b) in damped.items()), damped)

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
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
