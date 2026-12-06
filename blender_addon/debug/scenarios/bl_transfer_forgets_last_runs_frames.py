# File: scenarios/bl_transfer_forgets_last_runs_frames.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A project is built and run to its last frame, then transferred again. The
# fresh build re-exports the session, which removes the run's frames. The
# server must stop reporting the run's last frame: the add-on reads that frame
# as frames on the server still to fetch, so it offers Fetch All Animation for
# frames that are gone, warns that they are unfetched, and refuses Bake
# Animation until they are fetched.
#
#   A. fresh_build_reports_no_frame: after the second transfer the server
#      reports frame 0 (it reported the run's last frame before it).
#   B. nothing_left_to_fetch: Fetch All Animation is not offered and the
#      unfetched-frames check behind the warning and the bake refusal is
#      false.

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

try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="TransferMesh")
    root = dh.configure_state(project_name="transfer_forgets_frames",
                              frame_count=FRAME_COUNT)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("TransferMesh")
    # A pin that does not move leaves the run nothing to advance.
    pin = cloth.create_pin("TransferMesh", "AllPin")
    pin.move_by(delta=(0.1, 0.0, 0.0), frame_start=1, frame_end=8,
                transition="LINEAR")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    solver, error = dh.build_verdict("transfer:first")
    if solver != "READY":
        raise RuntimeError(f"first build: {solver} {error}")
    dh.run_and_wait(timeout=120.0)
    dh.force_frame_query(expected_frames=FRAME_COUNT - 1)
    ran = int(dh.com.info.response.get("frame", 0) or 0)
    dh.log(f"run reported frame {ran}")

    solver, error = dh.build_verdict("transfer:second")
    if solver != "READY":
        raise RuntimeError(f"second build: {solver} {error}")
    dh.settle_idle()
    response = dh.com.info.response
    after = int(response.get("frame", 0) or 0)
    dh.record(
        "A_fresh_build_reports_no_frame",
        ran > 0 and after == 0,
        {"frame_after_run": ran, "frame_after_transfer": after,
         "status": response.get("status")},
    )

    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_OT_FetchData"])
    bake_ops = __import__(pkg + ".ui.dynamics.bake_ops",
                          fromlist=["_has_unfetched_frames"])
    fetch_offered = bool(solver_ui.SOLVER_OT_FetchData.poll(bpy.context))
    unfetched = bool(bake_ops._has_unfetched_frames(bpy.context.scene))
    dh.record(
        "B_nothing_left_to_fetch",
        ran > 0 and not fetch_offered and not unfetched,
        {"fetch_offered": fetch_offered, "unfetched": unfetched,
         "frame_after_transfer": after},
    )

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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
