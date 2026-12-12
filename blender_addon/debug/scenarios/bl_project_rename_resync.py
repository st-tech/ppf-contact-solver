# File: scenarios/bl_project_rename_resync.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Project rename mid-session. The server keys every request by project name
# and keeps each project in its own folder, so renaming the project while
# connected switches the open connection to the new project
# (``communicator.switch_project``): no disconnect, no reconnect. The switch
# clears what the client held for the old project, the upload folder first,
# and the new project's first status response restores it. A switch waits
# while the old project has work in flight.
#
# Subtests:
#   A. ``proj_a_initial_upload``: after the first transfer + build under
#      ``proj_A``, proj_A's folder carries data.pickle + param.pickle +
#      upload_id.txt.
#   B. ``rename_switches_without_reconnect``: writing
#      ``state.project_name = "proj_B"`` while connected switches the runner
#      to proj_B, and the connection's upload folder becomes proj_B's once the
#      server answers, on the same session (no reconnect).
#   C. ``proj_b_upload_lands_in_its_own_folder``: a build after the rename
#      writes proj_B's folder, with its own upload id, and leaves proj_A's
#      upload untouched.
#   D. ``switch_waits_while_busy``: a rename while a build is in flight
#      leaves the connection on the busy project, ``switch_project`` says so
#      naming it, and once the build is done the Transfer guard
#      (``_check_project_name_sync``) completes the switch back to proj_A,
#      whose status (READY, its folder) the server reports again.
#   F. ``other_scene_rename_leaves_the_connection``: another scene's
#      project_name changing does not move the connection off the shown scene.
#   E. ``clear_keeps_the_project``: ``solver.clear()`` resets the scene's
#      parameters but not the project name, so the open connection stays on
#      its project: same name, folder, upload id and verdict. Resetting it
#      switched the connection to project 'default' and back, and a build
#      sent in between was dropped.

from __future__ import annotations

import os

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND, established by RUNNING it rather than by reading
# it. A full rig sweep against a CPU build passed it, and that run is the
# evidence this line rests on.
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


def _project_root_for(probe_dir, name):
    # PROBE_DIR is ``<workspace>/probe``; the worker's
    # PPF_CTS_DATA_ROOT shadow lives at ``<workspace>/project`` and
    # uploads land under ``<shadow>/<project_name>/`` (the Rust
    # ``ppf-cts-server`` joins PPF_CTS_DATA_ROOT with the project
    # name directly; the historical ``git-debug`` segment from the
    # python solver is gone).
    workspace = os.path.dirname(probe_dir)
    return os.path.join(workspace, "project", name)


def _read_upload_id(root):
    path = os.path.join(root, "upload_id.txt")
    if not os.path.isfile(path):
        return ""
    with open(path) as f:
        return f.read().strip()


def _build_under(dh, *, message, timeout=90.0):
    encoder_mesh = __import__(dh.pkg + ".core.encoder.mesh",
                              fromlist=["compute_data_hash"])
    encoder_params = __import__(dh.pkg + ".core.encoder.params",
                                fromlist=["compute_param_hash"])
    data_bytes, param_bytes = dh.encode_payload()
    dh.facade.engine.dispatch(dh.events.BuildPipelineRequested(
        data=data_bytes, param=param_bytes,
        data_hash=encoder_mesh.compute_data_hash(bpy.context),
        param_hash=encoder_params.compute_param_hash(bpy.context),
        message=message,
    ))
    deadline = time.time() + timeout
    while time.time() < deadline:
        dh.facade.engine.dispatch(dh.events.PollTick())
        dh.facade.tick()
        s = dh.facade.engine.state
        if (s.activity.name == "IDLE"
                and s.solver.name in ("READY", "RESUMABLE", "FAILED")):
            return s.solver.name
        time.sleep(0.3)
    return dh.facade.engine.state.solver.name


try:
    dh = DriverHelpers(pkg, result)
    dh.log("setup_start")
    plane = dh.reset_scene_to_pinned_plane(name="RenameMesh")
    dh.save_blend(PROBE_DIR, "rename.blend")
    root = dh.configure_state(project_name="proj_A", frame_count=4)

    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    pin = cloth.create_pin(plane.name, "AllPin")
    pin.move_by(delta=(0.05, 0.0, 0.0), frame_start=1, frame_end=2,
                transition="LINEAR")

    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
                     project_name=root.state.project_name)
    dh.log("connected_as_proj_A")

    solver_a = _build_under(dh, message="rename:proj_A:build")
    dh.log(f"proj_A built solver={solver_a}")

    proj_root_a = _project_root_for(PROBE_DIR, "proj_A")
    data_a = os.path.join(proj_root_a, "data.pickle")
    param_a = os.path.join(proj_root_a, "param.pickle")
    upload_id_a = _read_upload_id(proj_root_a)
    data_a_mtime = os.path.getmtime(data_a) if os.path.isfile(data_a) else 0.0

    # ----- A: proj_A's first upload landed --------------------------
    dh.record(
        "A_proj_a_initial_upload",
        os.path.isfile(data_a)
        and os.path.isfile(param_a)
        and bool(upload_id_a)
        and dh.facade.runner.project_name == "proj_A",
        {
            "proj_root_a": proj_root_a,
            "data_exists": os.path.isfile(data_a),
            "param_exists": os.path.isfile(param_a),
            "upload_id_a": upload_id_a,
            "runner_project": dh.facade.runner.project_name,
        },
    )

    session_before = dh.facade.engine.state.session_id
    solver_ui = __import__(dh.pkg + ".ui.solver",
                           fromlist=["_check_project_name_sync"])

    def wait_for(pred, timeout=30.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if pred():
                return True
            time.sleep(0.1)
        return False

    def root_is(name):
        r = dh.facade.engine.state.remote_root.rstrip("/")
        return os.path.basename(r) == name

    # ----- B: a rename switches the connection, no reconnect ----------
    root.state.project_name = "proj_B"
    switched = wait_for(lambda: root_is("proj_B"))
    st = dh.facade.engine.state
    dh.record(
        "B_rename_switches_without_reconnect",
        switched
        and dh.facade.runner.project_name == "proj_B"
        and st.phase.name == "ONLINE"
        and st.session_id == session_before,
        {
            "switched": switched,
            "runner_project": dh.facade.runner.project_name,
            "remote_root": st.remote_root,
            "phase": st.phase.name,
            "same_session": st.session_id == session_before,
        },
    )

    # ----- C: the next build lands in proj_B's own folder --------------
    solver_b = _build_under(dh, message="rename:proj_B:build")
    proj_root_b = _project_root_for(PROBE_DIR, "proj_B")
    data_b = os.path.join(proj_root_b, "data.pickle")
    param_b = os.path.join(proj_root_b, "param.pickle")
    upload_id_b = _read_upload_id(proj_root_b)
    proj_a_untouched = (
        os.path.isfile(data_a)
        and os.path.getmtime(data_a) == data_a_mtime
        and _read_upload_id(proj_root_a) == upload_id_a
    )
    dh.record(
        "C_proj_b_upload_lands_in_its_own_folder",
        solver_b in ("READY", "RESUMABLE")
        and os.path.isfile(data_b)
        and os.path.isfile(param_b)
        and bool(upload_id_b)
        and upload_id_b != upload_id_a
        and proj_a_untouched,
        {
            "solver_b": solver_b,
            "proj_root_b": proj_root_b,
            "upload_id_a": upload_id_a,
            "upload_id_b": upload_id_b,
            "proj_a_untouched": proj_a_untouched,
        },
    )

    # ----- D: a switch waits while the project is busy -----------------
    encoder_mesh = __import__(dh.pkg + ".core.encoder.mesh",
                              fromlist=["compute_data_hash"])
    encoder_params = __import__(dh.pkg + ".core.encoder.params",
                                fromlist=["compute_param_hash"])
    data_bytes, param_bytes = dh.encode_payload()
    dh.facade.engine.dispatch(dh.events.BuildPipelineRequested(
        data=data_bytes, param=param_bytes,
        data_hash=encoder_mesh.compute_data_hash(bpy.context),
        param_hash=encoder_params.compute_param_hash(bpy.context),
        message="rename:proj_B:rebuild",
    ))
    dh.facade.tick()
    busy_at_rename = dh.com.busy()
    root.state.project_name = "proj_A"
    stayed = dh.facade.runner.project_name == "proj_B"
    refusal = dh.com.switch_project("proj_A")
    built = wait_for(
        lambda: dh.facade.engine.state.activity.name == "IDLE"
        and dh.facade.engine.state.solver.name in ("READY", "RESUMABLE", "FAILED"),
        timeout=90.0,
    )
    guard = solver_ui._check_project_name_sync(bpy.context)
    st = dh.facade.engine.state
    back_on_a = wait_for(
        lambda: root_is("proj_A")
        and dh.facade.engine.state.solver.name in ("READY", "RESUMABLE"),
        timeout=30.0,
    )
    dh.record(
        "D_switch_waits_while_busy",
        busy_at_rename
        and stayed
        and "proj_B" in refusal
        and built
        and guard == ""
        and dh.facade.runner.project_name == "proj_A"
        and back_on_a,
        {
            "busy_at_rename": busy_at_rename,
            "stayed_on_proj_B": stayed,
            "refusal": refusal,
            "built": built,
            "guard": guard,
            "runner_project": dh.facade.runner.project_name,
            "remote_root": dh.facade.engine.state.remote_root,
            "solver": dh.facade.engine.state.solver.name,
        },
    )

    # ----- E: clearing the solver leaves the connection's project ------
    st = dh.facade.engine.state
    held = (st.remote_root, st.server_upload_id, st.solver.name)
    dh.api.solver.clear()
    st = dh.facade.engine.state
    dh.record(
        "E_clear_keeps_the_project",
        root.state.project_name == "proj_A"
        and dh.facade.runner.project_name == "proj_A"
        and bool(held[0])
        and (st.remote_root, st.server_upload_id, st.solver.name) == held,
        {
            "project_name": root.state.project_name,
            "runner_project": dh.facade.runner.project_name,
            "held": list(held),
            "after": [st.remote_root, st.server_upload_id, st.solver.name],
        },
    )

    # ----- F: another scene's rename leaves the connection alone --------
    other = bpy.data.scenes.new("rename_other_scene")
    try:
        other.zozo_contact_solver.state.project_name = "proj_Z"
        time.sleep(0.5)
        dh.facade.tick()
        dh.record(
            "F_other_scene_rename_leaves_the_connection",
            dh.facade.runner.project_name == "proj_A"
            and root_is("proj_A"),
            {
                "runner_project": dh.facade.runner.project_name,
                "remote_root": dh.facade.engine.state.remote_root,
            },
        )
    finally:
        bpy.data.scenes.remove(other)

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    repo_root = REPO_ROOT_POSIX
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", repo_root)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
