# File: scenarios/bl_still_pinned_plane_runs_to_end.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A plane with every vertex pinned and a pin that never moves is built as a
# static object, which leaves the solver no free vertex. The run must still
# step through its frames and finish: the solver used to repeat its first step
# at time 0 forever, writing log lines without end and never a frame.
#
#   A. run_finishes: the run reaches READY with the last frame reported.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
# Frame Count's minimum is 10 (ui/state.py); a smaller value is raised to it.
FRAME_COUNT = 10

dh = None
try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="StillMesh")
    root = dh.configure_state(project_name="still_pinned_plane",
                              frame_count=FRAME_COUNT)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("StillMesh")
    cloth.create_pin("StillMesh", "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    solver, error = dh.build_verdict("still:build")
    if solver != "READY":
        raise RuntimeError(f"build: {solver} {error}")
    saw_running = dh.run_and_wait(timeout=30.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1, timeout=10.0)
    state = dh.facade.engine.state
    dh.record(
        "A_run_finishes",
        saw_running and state.solver.name == "READY"
        and state.frame == FRAME_COUNT - 1,
        {"saw_running": saw_running, "solver": state.solver.name,
         "frame": state.frame},
    )

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
finally:
    # A run that never ends is stopped here, so a failing check does not
    # leave a solver writing its log after the scenario.
    if dh is not None and dh.facade.engine.state.solver.name in (
            "STARTING", "RUNNING"):
        dh.com.terminate()
        dh.settle_idle(timeout=15.0)
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
