# File: scenarios/bl_tailor_arrange_cut.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Arrange keeps the shape a flat piece lay in as the cut the solver works from.
#
#   A. solved_at_the_cut_size: two panels too narrow for a body start stretched
#      round it, on a shape the check faults and Ease In lets start. With the
#      body gone they come back to the size they were cut at.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r
from ._tailor_arrange_lib import PIECES

NEEDS_BLENDER = True

# The solve is real: the emulator has no elasticity.
BACKENDS = ("real",)

_SETUP = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
FRAME_COUNT = 30


def mod(name):
    return __import__(pkg + "." + name, fromlist=["x"])


"""

_DRIVER_BODY = r"""
def edges(mesh):
    return np.array([e.vertices[:] for e in mesh.edges])


def lengths(points, pairs):
    return np.linalg.norm(points[pairs[:, 0]] - points[pairs[:, 1]], axis=1)


try:
    dh = DriverHelpers(pkg, result)
    encoder = mod("core.encoder")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    dh.save_blend(PROBE_DIR, "arrange_cut.blend")
    root = dh.configure_state(project_name="arrange_cut", frame_count=FRAME_COUNT)
    root.state.gravity_3d = (0.0, 0.0, 0.0)
    n = round(0.88 * math.pi * 0.124 / S)
    body = tube("Tube", 0.12, 0.5)
    front, fs = sheet("Front", n, 8, lambda u, v: (u - n * S / 2, -0.2, v - 0.08))
    back, bs = sheet("Back", n, 8, lambda u, v: (u - n * S / 2, 0.2, v - 0.08), True)
    dress([front, back], [body])
    solver.sew_seam("Front", fs["right"], "Back", bs["right"])
    solver.sew_seam("Front", fs["left"], "Back", bs["left"])
    group = next(g for g in dh.groups.iterate_active_object_groups(bpy.context.scene) if g.object_type == "SHELL")
    for obj in (front, back):
        solver.set_rest_shape_source(group_uuid=group.uuid, object_name=obj.name, source="INITIAL")
    pairs = edges(front.data)
    cut = lengths(np.array([v.co for v in front.data.vertices]), pairs)
    done = solver.arrange_on()
    begun = lengths(np.array([v.co for v in front.data.vertices]), pairs)
    faulted = found()
    group.ease_in = True
    bodies.pop().delete()
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "arrange_cut:build", timeout=120.0)
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    ended = lengths(np.asarray(dh.read_pc2(dh.find_pc2_for(front))[-1], dtype=float), pairs)
    ratio = [float(x.sum() / cut.sum()) for x in (begun, ended)]
    dh.record("A_solved_at_the_cut_size",
              sorted(done["patterns"]) == ["Back", "Front"] and faulted["over_strain"] > 0
              and ratio[0] > 1.03 and abs(ratio[1] - 1.0) < 0.01,
              {"done": done, "faulted": faulted, "length over cut, begun and ended": ratio})
except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        (dl.DRIVER_LIB + _SETUP + PIECES + _DRIVER_BODY)
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
