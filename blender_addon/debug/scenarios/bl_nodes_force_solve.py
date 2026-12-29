# File: scenarios/bl_nodes_force_solve.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A force made of nodes moves simulated cloth by the amount it says: graph,
# Apply, encode, the server's compile, the solver, and the fetched frames.
#
# Three free sheets, no gravity and no air, so each moves as a point does:
#
#   A. a_steady_force_lifts: a = 2 along Blender Z where x < -1.5, so the left
#      sheet travels a t^2 / 2 along Z.
#   B. a_growing_force_follows_the_time: a = 12 t along Blender Y where
#      x > 1.5, so the right sheet travels 12 t^3 / 6 along Y.
#   C. nothing_acts_between: the middle sheet stays where it is.
#
# One short solve, set up by the graph alone.

from __future__ import annotations

from . import _nodes_lib as nl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_CHECKS = (
    "A_a_steady_force_lifts",
    "B_a_growing_force_follows_the_time",
    "C_nothing_acts_between",
)

_DRIVER_BODY = r"""
import numpy as np

FRAMES, FPS = 11, 25
try:
    dh = DriverHelpers(pkg, result)
    sheets(3, cuts=2)
    for i in range(3):
        bpy.data.objects["Cloth%d" % i].location = (4.0 * (i - 1), 0.0, 0.0)
    dh.save_blend(PROBE_DIR, "nodes_force_solve.blend")
    root = dh.configure_state(project_name="nodes_force_solve", frame_count=FRAMES)
    graph("F", [
        node("World", "scene_settings", gravity=[0.0, 0.0, 0.0], air_density=0.0, frame_rate=FPS, frame_count=FRAMES),
        node("All", "find_objects", pattern="Cloth*"), node("Cloth", "group"),
        node("Position", "field_position"), node("Time", "field_time"), node("Axes", "separate_xyz"),
        node("Left", "compare", {"operation": "LESS"}, b=-1.5), node("Lift", "switch", off=0.0, on=2.0),
        node("Right", "expression", {"expression": "where(x > 1.5, 12 * t, 0)", "variables": "x, t"}),
        node("Push", "combine_xyz"), node("Force", "force_script"),
    ], [("World.scene", "Setup.scene"), ("All.objects", "Cloth.objects"), ("Cloth.group", "Setup.groups"),
        ("Position.position", "Axes.vector"), ("Axes.x", "Left.a"), ("Left.result", "Lift.switch"),
        ("Axes.x", "Right.x"), ("Time.seconds", "Right.t"), ("Right.value", "Push.y"), ("Lift.result", "Push.z"),
        ("Push.vector", "Force.acceleration"), ("Force.scene", "Setup.scene")])
    must("apply_node_graph", name="F")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path="<<LOCAL_PATH>>", server_port=<<SERVER_PORT>>, project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="nodes_force_solve:build", timeout=300.0)
    dh.run_and_wait(timeout=300.0)
    dh.force_frame_query(expected_frames=FRAMES - 1, timeout=120.0)
    dh.settle_idle(timeout=15.0)
    dh.fetch_and_drain()

    def travel(name):
        frames = dh.read_pc2(dh.find_pc2_for(bpy.data.objects[name]))
        return len(frames), (frames[-1] - frames[0]).mean(axis=0), float(np.ptp(frames[-1] - frames[0], axis=0).max())

    seconds = (FRAMES - 1) / FPS
    detail = {"seconds": seconds, "error": dh.facade.engine.state.error}
    moved = {}
    for name in ("Cloth0", "Cloth1", "Cloth2"):
        rows, mean, spread = travel(name)
        moved[name] = mean
        detail[name] = {"rows": rows, "moved": [round(float(v), 6) for v in mean], "spread": spread}

    def near(got, want):
        # A step is 0.01 s, so the time integration is off by a few percent.
        return bool(np.abs(got - np.array(want)).max() < 0.06 * max(np.abs(want)))
    record("A_a_steady_force_lifts", near(moved["Cloth0"], (0.0, 0.0, seconds ** 2)), detail)
    record("B_a_growing_force_follows_the_time", near(moved["Cloth2"], (0.0, 2.0 * seconds ** 3, 0.0)), detail)
    record("C_nothing_acts_between", np.abs(moved["Cloth1"]).max() < 1e-6, detail)
except Exception as exc:
    failed(exc)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return nl.driver(_DRIVER_BODY, LOCAL_PATH=REPO_ROOT_POSIX, SERVER_PORT=str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    return nl.verdict(ctx, _CHECKS, timeout=600.0)
