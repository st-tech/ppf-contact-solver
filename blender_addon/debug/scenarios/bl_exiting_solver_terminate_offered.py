# File: scenarios/bl_exiting_solver_terminate_offered.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A build is refused while the solver of a run that has ended still holds the
# project's session, and the refusal tells the artist to Terminate it if it
# does not exit. The panel drew Terminate only while a run was simulating, so
# after the refusal the button it names was not on the panel.
#
#   A. no_terminate_without_refusal: after a finished run, with no error
#      standing, the Backend Communicator panel draws no Terminate.
#   B. terminate_offered_on_refusal: with the session's liveness lock held
#      the way an exiting solver holds it, Update Params is refused with the
#      server's own text, and the panel draws Terminate beside it.
#   E. flag_drives_terminate: the refusal arrives with the server's
#      `exiting_refusal` flag set, and the flag alone decides the button: the
#      refusal's text with the flag clear draws no Terminate, and another
#      text with the flag set draws it. get_remote_status reports the flag.
#   C. refusal_gone_after_terminate: pressing that Terminate ends the
#      refusal: the server no longer reports it, and the button is gone.
#   D. terminate_gone_after_build: once the lock is free, Update Params
#      builds, no error stands, and no Terminate is drawn.
#
# A 3-frame pinned plane run to its end, so its status record carries an
# outcome; the scenario then holds `status.lock` itself, which is what the
# server reads as the ended run's solver still exiting.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True

# The lock is taken with flock, the call the server's own check makes on these
# two; Windows locks a byte range through another API.
PLATFORMS = ("linux", "darwin")

BACKENDS = ("real",)


_DRIVER_BODY = r"""
import dataclasses
import fcntl
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>


class _Recorder:
    # Records operator() calls; every other layout call is accepted and
    # returns a recorder, so the whole panel can be drawn without a UILayout.
    def __init__(self, ops):
        self.ops = ops
        self.enabled = True
        self.alert = False

    def operator(self, idname, *a, **kw):
        self.ops.append(idname)
        return _Recorder(self.ops)

    def __getattr__(self, name):
        return lambda *a, **kw: _Recorder(self.ops)


class _PanelSelf:
    def __init__(self, layout):
        self.layout = layout


def drawn_operators():
    ops = []
    main_panel.MAIN_PT_RemotePanel.draw(_PanelSelf(_Recorder(ops)), bpy.context)
    return ops


def poll_once():
    dh.facade.engine.dispatch(dh.events.PollTick())
    dh.facade.tick()


def update_params(timeout=60.0):
    before_id = dh.facade.engine.state.server_upload_id
    bpy.ops.solver.update_params()
    deadline = time.time() + timeout
    while time.time() < deadline:
        poll_once()
        s = dh.facade.engine.state
        if s.activity.name == "IDLE" and s.server_upload_id != before_id:
            break
        time.sleep(0.05)
    dh.settle_idle(timeout=15.0)
    return dh.facade.engine.state


try:
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["MAIN_PT_RemotePanel"])
    TERMINATE = "solver.terminate"

    dh = DriverHelpers(pkg, result)
    dh.reset_scene_to_pinned_plane(name="ExitingMesh")
    dh.save_blend(PROBE_DIR, "exiting_solver.blend")
    root = dh.configure_state(project_name="exiting_solver", frame_count=3)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("ExitingMesh")
    cloth.create_pin("ExitingMesh", "AllPin")

    data_bytes, param_bytes = dh.encode_payload()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.build_and_wait(data_bytes, param_bytes, message="exiting:build")
    output_dir = os.path.join(dh.facade.engine.state.remote_root, "session", "output")
    ran = dh.run_and_wait(timeout=90.0)
    dh.settle_idle(timeout=15.0)
    s = dh.facade.engine.state
    ops = drawn_operators()
    dh.record("A_no_terminate_without_refusal",
              ran and s.solver.name in ("READY", "RESUMABLE") and not s.server_error
              and TERMINATE not in ops,
              {"ran": ran, "solver": s.solver.name, "error": s.server_error[:200],
               "terminate_drawn": TERMINATE in ops})

    lock = open(os.path.join(output_dir, "status.lock"), "a+")
    try:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        root.state.cg_max_iter = root.state.cg_max_iter + 1
        s = update_params()
        ops = drawn_operators()
    finally:
        lock.close()
    dh.record("B_terminate_offered_on_refusal",
              "still exiting" in s.server_error and TERMINATE in ops,
              {"solver": s.solver.name, "error": s.server_error[:300],
               "terminate_drawn": TERMINATE in ops})

    engine = dh.facade.engine
    refused = engine.state
    try:
        engine._state = dataclasses.replace(refused, exiting_refusal=False)
        text_without_flag = TERMINATE in drawn_operators()
        engine._state = dataclasses.replace(
            refused, server_error="Some other build failure.", exiting_refusal=True)
        flag_without_text = TERMINATE in drawn_operators()
    finally:
        engine._state = refused
    status_tool = __import__(pkg + ".mcp.handlers.connection",
                             fromlist=["get_remote_status"])
    mcp_flag = status_tool.get_remote_status({}).get("exiting_refusal")
    dh.record("E_flag_drives_terminate",
              refused.exiting_refusal is True and not text_without_flag
              and flag_without_text and mcp_flag is True,
              {"exiting_refusal": refused.exiting_refusal, "mcp_exiting_refusal": mcp_flag,
               "terminate_for_text_without_flag": text_without_flag,
               "terminate_for_flag_without_text": flag_without_text})

    bpy.ops.solver.terminate()
    dh.settle_idle(timeout=15.0)
    poll_once()
    s = dh.facade.engine.state
    ops = drawn_operators()
    dh.record("C_refusal_gone_after_terminate",
              "still exiting" not in s.server_error and TERMINATE not in ops,
              {"solver": s.solver.name, "activity": s.activity.name,
               "error": s.server_error[:300], "terminate_drawn": TERMINATE in ops})

    root.state.cg_max_iter = root.state.cg_max_iter + 1
    s = update_params()
    ops = drawn_operators()
    dh.record("D_terminate_gone_after_build",
              not s.server_error and TERMINATE not in ops,
              {"solver": s.solver.name, "error": s.server_error[:300],
               "terminate_drawn": TERMINATE in ops})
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
