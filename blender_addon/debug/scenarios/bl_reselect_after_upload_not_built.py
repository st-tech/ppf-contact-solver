# File: scenarios/bl_reselect_after_upload_not_built.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A project is built, then its parameters alone are transferred again without
# a build, so the server reports it NO_BUILD under the new upload. Switching
# to another project and back makes the server read the project from its
# folder. It must still read NO_BUILD: the earlier build was made from the
# payload the second transfer replaced, and reading it as READY would let Run
# launch the old scene under the new upload's id and hashes.
#
#   A. reselect_after_upload_reads_no_build: after the switch back, the
#      status is NO_BUILD under the second upload's id, not READY.
#   B. param_only_upload_keeps_data_hash: the parameter-only transfer leaves
#      the data in place, and the server still reports the data's hash, which
#      Run compares with the scene's to refuse edited geometry.
#   C. no_scene_info_without_build: the Scene Info box describes the scene a
#      build made. Reported while built, it is not reported once the second
#      transfer leaves the project NO_BUILD: the build it describes was made
#      from the payload that transfer replaced.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)

# The co-located transport a local server uses by default: the add-on writes
# the payloads into the project folder and the server only stamps them.
KNOBS = {"PPF_FORCE_TCP_TRANSFER": "0"}


_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>


def pump_until(pred, timeout):
    deadline = time.time() + timeout
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        if pred():
            return True
        time.sleep(0.05)
    return False


try:
    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="ReselectMesh")
    root = dh.configure_state(project_name="reselect_built", frame_count=2)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("ReselectMesh")
    cloth.create_pin("ReselectMesh", "AllPin")

    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    data_bytes, param_bytes, data_hash, param_hash = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.com.build_pipeline(data=data_bytes, param=param_bytes, data_hash=data_hash,
                          param_hash=param_hash, message="reselect:build")
    pump_until(lambda: not dh.facade.engine.state.busy
               and dh.facade.engine.state.solver.name in ("READY", "FAILED"), 90.0)
    s = dh.facade.engine.state
    first_upload = s.server_upload_id
    if s.solver.name != "READY":
        raise RuntimeError(build_failure_message(dh.facade, dh.com))
    info_built = "scene_info" in dh.com.info.response
    dh.log(f"built solver={s.solver.name} upload={first_upload}")

    dh.com.upload_only(data=b"", param=param_bytes, param_hash=param_hash,
                       message="reselect:upload")
    pump_until(lambda: not dh.facade.engine.state.busy
               and dh.facade.engine.state.server_upload_id not in ("", first_upload),
               60.0)
    s = dh.facade.engine.state
    second_upload = s.server_upload_id
    before = s.solver.name
    dh.log(f"uploaded solver={before} upload={second_upload}")
    info_after_upload = "scene_info" in dh.com.info.response
    dh.record(
        "C_no_scene_info_without_build",
        info_built and before == "NO_BUILD" and not info_after_upload,
        {"scene_info_when_built": info_built, "status_after_upload": before,
         "scene_info_after_upload": info_after_upload},
    )
    dh.record(
        "B_param_only_upload_keeps_data_hash",
        second_upload not in ("", first_upload) and s.server_data_hash == data_hash,
        {"data_hash": data_hash, "server_data_hash": s.server_data_hash},
    )

    for name in ("reselect_other", "reselect_built"):
        why = dh.com.switch_project(name)
        if why:
            raise RuntimeError(f"switch to {name} refused: {why}")
        pump_until(lambda: dh.com.project_ready() and not dh.facade.engine.state.busy,
                   30.0)
    pump_until(lambda: dh.facade.engine.state.server_upload_id == second_upload, 10.0)
    s = dh.facade.engine.state
    dh.record(
        "A_reselect_after_upload_reads_no_build",
        before == "NO_BUILD" and second_upload not in ("", first_upload)
        and s.server_upload_id == second_upload and s.solver.name == "NO_BUILD",
        {"before_switch": before, "after_switch": s.solver.name,
         "first_upload": first_upload, "second_upload": second_upload,
         "upload_after_switch": s.server_upload_id},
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
