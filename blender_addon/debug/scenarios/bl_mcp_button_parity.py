# File: scenarios/bl_mcp_button_parity.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Every button of the Backend Communicator and Solver panels against the MCP
# tool that does what it does, in each state of a connection and a run: where
# the panel offers no button (not drawn, or greyed), the tool refuses.
#
# The panels are drawn through a stand-in layout that records each button and
# whether the row holding it is enabled; Blender's own poll gives the rest.
# A tool is called only where its button is not offered, so a correct answer
# is a refusal and changes nothing. A button the table below does not name
# fails the check, so a new one cannot be added without saying what answers
# for it.
#
# The states: offline, connected with nothing built, built, simulating,
# after the run was terminated, and connected with the server stopped. Then
# the states a live run passes through too fast to hold, or would be slow to
# reach, are set on the engine over a stand-in backend: connecting, the server
# starting and stopping, an upload, a build, a fetch, an apply, a query and an
# abort in flight, a resumable run, a crashed one, a refusal that asks for
# Terminate, the server busy with another project, and a bake or a deformation
# capture running.
#
#   A. every_button_is_listed
#   B. tools_refuse_where_no_button_is_offered
#   C. buttons_offered_where_expected -- Terminate and Save and Quit are
#      offered while simulating and in no other state, so the comparison
#      above is not passing over states it never reached. The set states
#      are held to a button only they offer, for the same reason.
#   D. update_status_during_a_build -- the button stays enabled and only
#      redraws, so the tool takes the call too.
#
# A pinned plane and a run slowed by PPF_STEP_DELAY_MS keep it short.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)
KNOBS = {"PPF_STEP_DELAY_MS": "300"}


_DRIVER_BODY = r"""
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

# Button -> (tool, arguments).
SCRATCH = tempfile.mkdtemp(prefix="parity-")
BUTTONS = {
    "ssh.run_command": ("connect", {}),
    "ssh.disconnect": ("disconnect", {}),
    "ssh.cancel_connect": ("disconnect", {}),
    "ssh.abort": ("abort_operation", {}),
    "ssh.start_server": ("start_remote_server", {}),
    "ssh.stop_server": ("stop_remote_server", {}),
    "ssh.cancel_start_server": ("stop_remote_server", {}),
    "ssh.refresh_gpu_devices": ("refresh_solver_gpus", {}),
    "ssh.open_profile": ("load_profile", {"kind": "CONNECTION", "name": "Parity"}),
    "ssh.save_profile": ("save_profile", {"kind": "CONNECTION", "name": "Parity"}),
    "ssh.reload_profile": ("load_profile", {"kind": "CONNECTION", "name": "Parity"}),
    "ssh.clear_profile": ("clear_profile_path", {"kind": "CONNECTION"}),
    "solver.force_terminate_port": ("force_terminate_server", {}),
    "solver.update_status": ("update_remote_status", {}),
    "solver.show_console": ("show_console", {}),
    "solver.kill_other_solvers": ("kill_other_solvers", {}),
    "solver.save_quit": ("save_and_quit_simulation", {}),
    "solver.terminate": ("terminate_simulation", {}),
    "solver.check_start_pose": ("check_start_pose", {}),
    "solver.transfer": ("transfer_data", {}),
    "solver.update_params": ("update_params", {}),
    "solver.run": ("run_simulation", {}),
    "solver.resume_from": ("resume_simulation_from", {"frame": 1}),
    "solver.fetch_remote_data": ("fetch_animation", {}),
    "solver.delete_remote_data": ("delete_remote_data", {}),
    "solver.clear_animation": ("clear_local_animation", {}),
    "solver.bake_all_animation": ("bake_all_animation", {}),
    "solver.bake_all_single_frame": ("bake_all_single_frame", {}),
    "object.resolve_all_intersections_abort": ("abort_resolve_intersections", {}),
    "solver.bake_abort": ("abort_bake", {}),
    "solver.capture_abort": ("abort_static_deformation_capture", {}),
    "solver.pin_capture_abort": ("abort_pin_deformation_capture", {}),
    "solver.recapture_all_deformations": ("recapture_all_deformations", {}),
    "solver.clear_all_deformations": ("clear_all_deformations", {}),
    "solver.migrate_pc2_folder": ("migrate_pc2_cache", {}),
    "solver.remove_stale_caches": ("remove_stale_caches", {}),
    "solver.export_usd": ("export_usd", {"filepath": SCRATCH + "/a.usd"}),
    "solver.export_alembic": ("export_alembic", {"filepath": SCRATCH + "/a.abc"}),
    "solver.jupyter_export": ("export_jupyter_notebook", {}),
    "solver.jupyter_open": ("export_jupyter_notebook", {}),
    "solver.jupyter_delete": ("delete_jupyter_notebook", {}),
    "debug.build": ("build_remote_scene", {}),
    "debug.transfer_without_build": ("debug_transfer_without_build", {}),
    "debug.compile": ("compile_project", {}),
    "debug.data_send": ("debug_data_send", {}),
    "debug.data_receive": ("debug_data_receive", {}),
    "debug.execute_server": ("execute_server_command", {"server_script": "--request list"}),
    "debug.execute_shell": ("execute_shell_command", {"shell_command": "true"}),
    "debug.git_pull": ("git_pull_remote", {}),
    "debug.git_pull_local": ("git_pull_local", {}),
    "debug.delete_log": ("delete_log_file", {"log_file_path": SCRATCH + "/none.log"}),
    "debug.browse_log_path": ("set_console_log_path", {"log_file_path": ""}),
    "debug.clear_log_path": ("set_console_log_path", {"log_file_path": ""}),
    "debug.render_animation": ("render_animation", {}),
    "debug.stop_render_animation": ("stop_render_animation", {}),
    "debug.run_uuid_migration": ("run_uuid_migration", {}),
    "ssh.remove_isolated_vertices": ("remove_isolated_static_vertices", {}),
    "ssh.triangulate_degenerate_faces": ("triangulate_degenerate_faces", {}),
}
# Buttons no tool stands for: tooling of the add-on's own development, the MCP
# server itself, and the ones that open a program on the user's desktop.
NO_TOOL = (
    "addon.", "mcp.", "wm.open_github_link", "solver.open_session_folder",
)
# Tools that answer where no button is offered, and why.
ACCEPTED_WITHOUT_BUTTON = {
    # The button is drawn only beside an error that names it. The tool takes
    # what the button's poll takes: it also ends a server left by an earlier
    # session, which a client has no error line to learn of.
    "solver.force_terminate_port": "drawn beside the error that asks for it",
    # The panel draws it inside the GPU picker, which it hides for a CPU or
    # macOS solver and greys while the server runs. The tool only reads from
    # the host, and its listing of solver builds is wanted in those cases.
    "ssh.refresh_gpu_devices": "reads only, and lists the builds too",
    # Cleanups that answer that there was nothing to clean, and change
    # nothing.
    "solver.remove_stale_caches": "says there are no stale caches",
    "ssh.remove_isolated_vertices": "says no isolated vertex was found",
}


class _Recorder:
    def __init__(self, ops, parent=None):
        self.ops = ops
        self.parent = parent
        self.enabled = True
        self.active = True
        self.alert = False

    def _on(self):
        node = self
        while node is not None:
            if not node.enabled:
                return False
            node = node.parent
        return True

    def operator(self, idname, *a, **kw):
        self.ops.append((idname, self._on()))
        return _Recorder(self.ops, self)

    def __getattr__(self, name):
        return lambda *a, **kw: _Recorder(self.ops, self)


class _PanelSelf:
    def __init__(self, layout):
        self.layout = layout


def expand_boxes():
    root = groups.get_addon_data(bpy.context.scene)
    for owner in (root.state, root.ssh_state):
        for prop in owner.bl_rna.properties:
            if prop.type == "BOOLEAN" and prop.identifier.startswith("show_"):
                setattr(owner, prop.identifier, True)
    # The fields a button reads, holding what its tool is given.
    root.state.debug_mode = True
    root.state.shell_command = "true"
    root.state.server_script = "--request list"


def offered_buttons():
    expand_boxes()
    drawn = []
    for panel in (main_panel.MAIN_PT_RemotePanel, solver_ui.SOLVER_PT_SolverPanel):
        panel.draw(_PanelSelf(_Recorder(drawn)), bpy.context)
    offered = {}
    for idname, enabled in drawn:
        namespace, _, name = idname.partition(".")
        op = getattr(getattr(bpy.ops, namespace), name)
        offered[idname] = offered.get(idname, False) or (enabled and op.poll())
    return offered


try:
    dh = DriverHelpers(pkg, result)
    main_panel = __import__(pkg + ".ui.main_panel", fromlist=["MAIN_PT_RemotePanel"])
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["SOLVER_PT_SolverPanel"])
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    com = dh.com

    unlisted = set()
    disagreements = []
    seen = {}

    def compare(state_name):
        offered = offered_buttons()
        seen[state_name] = sorted(k for k, v in offered.items() if v)
        unlisted.update(
            idname for idname in offered
            if idname not in BUTTONS and not idname.startswith(NO_TOOL)
        )
        for idname, (name, arguments) in BUTTONS.items():
            # Two buttons can share a tool; it may answer if either is offered.
            if any(offered.get(other) for other, (t, _) in BUTTONS.items() if t == name):
                continue
            if idname in ACCEPTED_WITHOUT_BUTTON:
                continue
            answer = registry[name]["func"](dict(arguments))
            if answer.get("status") != "error":
                found = {
                    "state": state_name, "button": idname, "tool": name,
                    "answer": str(answer.get("message", answer))[:160],
                }
                disagreements.append(found)
                result["phases"].append((time.time(), str(found)))
                dh.settle_idle(timeout=20.0)
            dh.facade.tick()
        result["phases"].append((time.time(), "compared " + state_name))

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    dh.reset_scene_to_pinned_plane(name="ParityMesh")
    dh.save_blend(PROBE_DIR, "button_parity.blend")
    root = dh.configure_state(project_name="button_parity", frame_count=60)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add("ParityMesh")
    cloth.create_pin("ParityMesh", "AllPin")
    data_bytes, param_bytes = dh.encode_payload()
    # A bound connection profile, so the panel draws its whole profile row,
    # which it greys while a connection is up or being made.
    PROFILE = SCRATCH + "/connection.toml"
    with open(PROFILE, "w") as handle:
        handle.write('[Parity]\ntype = "Linux Native"\n')
    root.ssh_state.profile_path = PROFILE

    compare("offline")

    # The fields the Parity entry would write are the connect's own.
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle(timeout=20.0)
    compare("connected")

    dh.build_and_wait(data_bytes, param_bytes, message="parity:build")
    dh.settle_idle(timeout=20.0)
    compare("built")

    com.run()
    simulating = wait(
        lambda: com.response.get("status") == "BUSY" and not com.busy(), 60.0)
    compare("simulating")

    com.terminate()
    ended = wait(
        lambda: com.response.get("status") not in ("BUSY", "SAVE_AND_QUIT")
        and not com.busy(), 60.0)
    dh.settle_idle(timeout=20.0)
    compare("terminated")

    com.stop_server()
    stopped = wait(
        lambda: not com.is_server_running() and not com.is_server_stopping()
        and not com.busy(), 60.0)
    compare("server_stopped")

    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    stm = imp(".core.state")
    protocol = imp(".core.protocol")
    bake = imp(".ui.dynamics.bake_ops")
    static_capture = imp(".ui.dynamics.static_deform_ops")
    pin_capture = imp(".ui.dynamics.pin_capture_ops")
    engine, runner = dh.facade.engine, dh.facade.runner

    class _Stub:
        backend_type = "linux_native"
        server_port = SERVER_PORT
        current_directory = "/tmp"

        def query(self, request, project, chunk):
            return ({}, False)

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    com.disconnect()
    wait(lambda: not com.is_connected(), 20.0)
    saved_backend = runner._backend

    def staged(name, response=None, job=None, **fields):
        engine.reset()
        online = fields.pop("phase", stm.Phase.ONLINE)
        runner._backend = _Stub() if online == stm.Phase.ONLINE else None
        values = dict(
            phase=online, server=stm.Server.RUNNING, solver=stm.Solver.READY,
            activity=stm.Activity.IDLE, remote_root="/tmp/_rig_parity")
        values.update(fields)
        if online != stm.Phase.ONLINE:
            values.update(server=stm.Server.UNKNOWN, remote_root="")
        with engine._lock:
            engine._state = replace(stm.AppState(), **values)
        runner._response_cache.clear()
        if response is not None:
            runner._response_cache.record(response)
        if job is not None:
            job["active"] = True
        try:
            compare(name)
            if name == "building":
                # The button stays enabled and only redraws: the tool takes
                # the call and sends nothing.
                answer = registry["update_remote_status"]["func"]({})
                dh.record(
                    "D_update_status_during_a_build",
                    answer.get("status") != "error"
                    and engine.state.activity == A.BUILDING,
                    {"answer": str(answer)[:300]})
        finally:
            if job is not None:
                job["active"] = False

    ready = {"status": protocol.STATUS_READY, "data": "READY", "frame": 5,
             "saved_states": [3]}
    A, S, V = stm.Activity, stm.Solver, stm.Server
    staged("connecting", phase=stm.Phase.CONNECTING)
    staged("launching", server=V.LAUNCHING)
    staged("stopping", server=V.STOPPING)
    staged("uploading", activity=A.SENDING, pending_build=True)
    staged("building", activity=A.BUILDING, solver=S.BUILDING,
           response={"status": protocol.STATUS_BUILDING, "data": "READY"})
    staged("fetching", activity=A.FETCHING, response=ready)
    staged("applying", activity=A.APPLYING, response=ready)
    staged("querying", activity=A.EXECUTING, response=ready)
    staged("aborting", activity=A.ABORTING, response=ready)
    staged("resumable", solver=S.RESUMABLE, response=ready)
    staged("crashed", solver=S.FAILED, response=ready,
           server_error="the solver crashed", crash_kind="segfault")
    staged("exiting_refusal", response=ready, exiting_refusal=True,
           server_error="its solver is still exiting")
    staged("busy_elsewhere", busy_project="other", busy_with="run")
    staged("baking", response=ready, job=bake._bake_job)
    staged("capturing_static", response=ready, job=static_capture._capture_job)
    staged("capturing_pin", response=ready, job=pin_capture._capture_job)
    runner._backend = saved_backend
    runner._response_cache.clear()
    engine.reset()

    only_there = {
        "connecting": "ssh.cancel_connect", "launching": "ssh.cancel_start_server",
        "uploading": "ssh.abort", "building": "ssh.abort", "fetching": "ssh.abort",
        "resumable": "solver.resume_from", "exiting_refusal": "solver.terminate",
        "baking": "solver.bake_abort", "capturing_static": "solver.capture_abort",
        "capturing_pin": "solver.pin_capture_abort",
    }
    not_reached = {
        state: button for state, button in only_there.items()
        if button not in seen.get(state, [])
    }

    dh.record("A_every_button_is_listed", not unlisted, {"unlisted": sorted(unlisted)})
    dh.record("B_tools_refuse_where_no_button_is_offered", not disagreements,
              {"disagreements": disagreements})
    running_only = {"solver.terminate", "solver.save_quit"}
    dh.record(
        "C_buttons_offered_where_expected",
        simulating and ended and stopped and not not_reached
        and running_only <= set(seen.get("simulating", []))
        and not any(
            running_only & set(v) for k, v in seen.items()
            if k not in ("simulating", "exiting_refusal")),
        {"simulating": simulating, "ended": ended, "stopped": stopped,
         "not_reached": not_reached, "offered": seen},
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
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 240.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
