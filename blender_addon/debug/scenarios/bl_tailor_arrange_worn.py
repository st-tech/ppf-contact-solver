# File: scenarios/bl_tailor_arrange_worn.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An arranged garment is worn: solved on a figure, with contact and gravity on.
#
#   A. it_hangs_on_the_figure: two panels arranged round a cone that widens
#      downward start clean, slide down to where the cone is as wide as their cut,
#      and stop there, outside the cone in every frame and as large as cut.
#      Without gravity they do not come down, without contact they do not stop.
#      A frame is a straight blend of the two solver states around it, so a
#      vertex crossing a facet edge is written just inside the edge; a tenth of
#      the contact gap is allowed for that.

from __future__ import annotations

from . import REPO_ROOT_POSIX
from . import _driver_lib as dl
from . import _runner as r
from ._tailor_arrange_lib import PIECES

NEEDS_BLENDER = True

# The solve is real: the emulator has neither contact nor elasticity.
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


# The cone's radius at a height.
def wide(z):
    return 0.12 - 0.16 * z


try:
    dh = DriverHelpers(pkg, result)
    encoder = mod("core.encoder")
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)
    dh.save_blend(PROBE_DIR, "arrange_worn.blend")
    root = dh.configure_state(project_name="arrange_worn", frame_count=FRAME_COUNT, frame_rate=30,
                              gravity=(0.0, 0.0, -9.8))
    # The rig's setup turns contact off.
    root.state.disable_contact = False
    n = 19
    bpy.ops.mesh.primitive_cone_add(vertices=96, radius1=wide(-0.25), radius2=wide(0.25), depth=0.5)
    body = bpy.context.object
    body.name = "Cone"
    front, fs = sheet("Front", n, 8, lambda u, v: (u - n * S / 2, -0.2, v + 0.06))
    back, bs = sheet("Back", n, 8, lambda u, v: (u - n * S / 2, 0.2, v + 0.06), True)
    dress([front, back], [body])
    # Without friction the cut alone decides where it stops.
    for group in dh.groups.iterate_active_object_groups(bpy.context.scene):
        group.friction = 0.0
    solver.sew_seam("Front", fs["right"], "Back", bs["right"])
    solver.sew_seam("Front", fs["left"], "Back", bs["left"])
    pairs = edges(front.data)
    cut = lengths(np.array([v.co for v in front.data.vertices]), pairs)
    solver.arrange_on()
    start = found()
    data_bytes, param_bytes, _d, _h = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, "arrange_worn:build", timeout=120.0)
    dh.run_and_wait(timeout=200.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=15.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()
    runs = {o.name: np.asarray(dh.read_pc2(dh.find_pc2_for(o)), dtype=float) for o in (front, back)}
    every = np.concatenate(list(runs.values()), axis=1)
    # Outside the cone's own facets, which lie within its round radius.
    off = np.hypot(every[..., 0], every[..., 1]) - wide(every[..., 2]) * math.cos(math.pi / 96)
    low = np.concatenate([runs["Front"][:, fs["low"], 2], runs["Back"][:, bs["low"], 2]], axis=1).mean(axis=1)
    # Where the cone is as wide as the two panels together.
    fits = (0.12 - n * S / math.pi) / 0.16
    ratio = lengths(runs["Front"][-1], pairs) / cut
    dh.record("A_it_hangs_on_the_figure",
              start == NOTHING and off.min() > -1e-4 and low[0] - low[-1] > 0.03
              and abs(low[-1] - fits) < 0.02 and abs(low[-1] - low[-6]) < 0.002
              and 0.95 < ratio.min() and ratio.max() < 1.05,
              {"start": start, "nearest to the cone": float(off.min()), "hem at": low[[0, 5, 10, 20, -6, -1]].tolist(),
               "fits at": fits, "length over cut": [float(ratio.min()), float(ratio.max())]})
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
