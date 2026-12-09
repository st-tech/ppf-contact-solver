# File: scenarios/bl_server_reads_damaged_scene_info.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A built project whose scene summary (scene_info.json) was left half written
# refused its own selection: the server answered every request for it with the
# parse error, so nothing could build, transfer or delete it.
#
#   A. damaged_summary_is_named: after a switch away, damaging the file and
#      switching back, the switch is not refused and the answer names the
#      damaged file.
#   B. transfer_replaces_it: a Transfer is taken and ends READY, with a
#      summary that reads.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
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
    dh.reset_scene_to_pinned_plane(name="DamagedMesh")
    root = dh.configure_state(project_name="damaged_summary", frame_count=2)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("DamagedMesh")
    cloth.create_pin("DamagedMesh", "AllPin")

    encoder = __import__(pkg + ".core.encoder", fromlist=["prepare_upload"])
    data_bytes, param_bytes, data_hash, param_hash = encoder.prepare_upload(bpy.context)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.com.build_pipeline(data=data_bytes, param=param_bytes, data_hash=data_hash,
                          param_hash=param_hash, message="damaged:build")
    pump_until(lambda: not dh.facade.engine.state.busy
               and dh.facade.engine.state.solver.name in ("READY", "FAILED"), 90.0)
    s = dh.facade.engine.state
    first_upload = s.server_upload_id
    if s.solver.name != "READY":
        raise RuntimeError(build_failure_message(dh.facade, dh.com))
    project = s.remote_root

    def switch(name):
        why = dh.com.switch_project(name)
        if why:
            raise RuntimeError(f"switch to {name} refused: {why}")
        pump_until(lambda: dh.com.project_ready() and not dh.facade.engine.state.busy,
                   30.0)

    switch("damaged_other")
    path = os.path.join(project, "scene_info.json")
    existed = os.path.isfile(path)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write("{")
    switch("damaged_summary")
    pump_until(lambda: "scene_info_error" in dh.com.info.response, 20.0)
    named = str(dh.com.info.response.get("scene_info_error"))
    dh.record(
        "A_damaged_summary_is_named",
        existed and "scene_info.json" in named,
        {"existed": existed, "scene_info_error": named},
    )

    taken = dh.com.build_pipeline(data=data_bytes, param=param_bytes,
                                  data_hash=data_hash, param_hash=param_hash,
                                  message="damaged:rebuild")
    pump_until(lambda: not dh.facade.engine.state.busy
               and dh.facade.engine.state.solver.name == "READY"
               and "scene_info" in dh.com.info.response, 90.0)
    s = dh.facade.engine.state
    response = dh.com.info.response
    dh.record(
        "B_transfer_replaces_it",
        taken and s.solver.name == "READY" and s.remote_root == project
        and "scene_info" in response and "scene_info_error" not in response,
        {"taken": taken, "solver": s.solver.name, "error": s.error,
         "keys": sorted(response)},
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
