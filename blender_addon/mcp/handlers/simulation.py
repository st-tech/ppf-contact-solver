# License: GPL-3.0-or-later
"""Simulation control handlers (transfer, run, resume, fetch, etc.)."""

import bpy  # pyright: ignore

from ...core.client import communicator as com
from ...core import services
from ...core.selected_row import selected_row
from .. import deferred
from ._helpers import output_path
from ..decorators import (
    english_text,
    MCPError,
    mcp_handler,
    simulation_handler,
)


def _status_detail(advice: bool = True) -> str:
    """Return a compact status/error suffix for MCP-facing failures.

    *advice* False leaves out the two sentences that say what to do, for a
    refusal that already names its cause."""
    detail = [f"status={com.info.status.value}"]
    error = (
        com.info.error
        or com.info.server_error
        or com.error
        or com.server_error
        or com.info.response.get("error", "")
    )
    if error:
        detail.append(f"error={error}")
    refusal = com.start_refusal
    if refusal and refusal != error:
        detail.append(f"start_refused={refusal}")
    from ...core import encode_progress

    if advice and encode_progress.is_active():
        # A staged encode (Transfer, Update Params, Run) greys the solver
        # buttons before the connection is busy, which the status does not
        # show.
        detail.append(
            "the scene is being encoded by a Transfer, Update Params or Run; "
            "wait for it to finish"
        )
    if advice and com.is_connected() and not com.is_server_running():
        # The usual reason a button is greyed over an open connection: the
        # server is gone (killed, crashed, stopped), and what the status shows
        # is the last thing it said. A run it was holding goes on without it.
        detail.append(
            "the server is not running; start_remote_server starts it, and "
            "a run it held is picked up again"
        )
    return ", ".join(detail)


def _statuses(*names):
    from ...core.client import RemoteStatus

    return tuple(getattr(RemoteStatus, n) for n in names)


_RUNNABLE = ("READY", "RESUMABLE", "SIMULATION_FAILED")
_RESUMABLE = ("READY", "RESUMABLE", "SIMULATION_FAILED")
_UPLOADED = ("WAITING_FOR_BUILD", "READY", "RESUMABLE", "SIMULATION_FAILED")


def _run_is_simulating() -> bool:
    from ...ui.solver_control_ops import run_is_simulating

    return run_is_simulating()


def _has_simulated_frame() -> bool:
    frame = (com.info.response or {}).get("frame", -1)
    return (int(frame) if frame is not None else -1) > 0


_NEEDS_CHECKPOINT = [
    (lambda: len(com.saved_state_frames()) > 0,
     "no checkpoint is saved; list_checkpoint_frames shows what exists"),
]


def poll_cause(op_cls, statuses=(), needs=(), needs_server=True,
               run_ok=False, connected=True) -> str:
    """The cause of a greyed solver or debug button, in words a client can act
    on, or "" when none of the conditions the polls share names it.

    The operator's own reason comes first (``poll_message_set``, which Blender
    keeps for the tooltip alone and the poll is asked again to read). Then,
    in the order the polls test them: no connection, a server that is not
    running, a request in flight, a status that has to finish, a run going,
    a status the action does not accept (*statuses*), and last the operator's
    own conditions *needs*, each a ``(still_true, message)`` pair. *run_ok*
    leaves out the run-going cause, for the action that needs one.
    *connected* False is for a button whose poll never looks at the server
    (Clear Local Animation): only the operator's own message and *needs* are
    asked, so a disconnected add-on is not named as why it is greyed.
    """
    from ...core.derived import is_server_busy_from_response as is_running
    from ...core.client import RemoteStatus

    heard: list[str] = []
    if "poll_message_set" not in op_cls.__dict__:
        op_cls.poll_message_set = staticmethod(
            lambda message, *_rest: heard.append(str(message))
        )
        try:
            op_cls.poll(bpy.context)
        finally:
            del op_cls.poll_message_set
    if heard:
        return heard[-1]
    if not connected:
        for still_true, message in needs:
            if not still_true():
                return message
        return ""
    status = com.info.status
    if not com.is_connected():
        return (
            "not connected to a solver server; connect (the saved settings) "
            "or connect_ssh, connect_docker, connect_linux_native, "
            "connect_win_native or connect_mac_native connects"
        )
    if needs_server and not com.is_server_running():
        return (
            "the server is not running; start_remote_server starts it, and "
            "a run it held is picked up again"
        )
    if com.busy():
        from ...core.facade import engine

        activity = engine.state.activity.name.lower()
        return (
            f"a request to the server is still in flight ({activity}); poll "
            "get_remote_status until it ends"
        )
    from ...core import encode_progress

    if encode_progress.is_active():
        return (
            "the scene is being encoded by a Transfer, Update Params or Run; "
            "wait for it to finish"
        )
    if status == RemoteStatus.SERVER_BUSY_ELSEWHERE or com.busy_project:
        return (
            f"the server is busy with another project ({com.busy_project!r}); "
            "get_remote_status shows it, and the server stays on it until "
            "that run or build ends"
        )
    if not run_ok and (status.in_progress() or is_running(com.info.response)):
        ends = (
            "; save_and_quit_simulation ends a run"
            if status.value == "Simulation Running..." or is_running(com.info.response)
            else ""
        )
        return (
            f"the server is busy ({status.value}); poll get_remote_status "
            f"until it ends{ends}"
        )
    statuses = _statuses(*statuses) if statuses and isinstance(statuses[0], str) else statuses
    if statuses and status not in statuses:
        hint = {
            RemoteStatus.WAITING_FOR_DATA: "the server holds no data for this "
                "project; transfer_data uploads the scene",
            RemoteStatus.WAITING_FOR_BUILD: "the uploaded scene is not built "
                "yet; transfer_data builds it, or build_remote_scene builds "
                "what the server holds",
        }.get(status, "get_remote_status shows what it is waiting for")
        return f"the status is {status.value!r}, which does not allow it: {hint}"
    for still_true, message in needs:
        if not still_true():
            return message
    return ""


def _require_operator_poll(op_cls, action: str, also=(), statuses=(),
                           needs=(), needs_server=True, run_ok=False,
                           connected=True) -> None:
    """Validate the exact Blender operator poll used by the UI operator.

    *also* names further reasons the panel gives for the button being greyed,
    added to the refusal when the poll says no; *statuses* and *needs* are
    what :func:`poll_cause` names first."""
    try:
        allowed = bool(op_cls.poll(bpy.context))
    except Exception as exc:
        raise MCPError(
            f"Cannot {action}: operator poll failed ({type(exc).__name__}: {exc})"
        ) from exc
    if not allowed:
        cause = poll_cause(op_cls, statuses, needs, needs_server, run_ok,
                           connected)
        detail = ", ".join([_status_detail(advice=not cause), *also])
        if cause:
            raise MCPError(f"Cannot {action}: {cause} ({detail})")
        raise MCPError(
            f"Cannot {action}: the panel's button for it is greyed out in "
            f"this state ({detail})"
        )


def _refuse_other_project(action: str) -> None:
    """Name why Fetch All and Delete Remote Data are greyed: the scene names
    one project and the connection works on another, after a rename that has
    not switched the connection (or was taken back by undo)."""
    from ...models.groups import get_addon_data
    from ...ui.solver import _panel_names_connected_project

    if com.is_connected() and not _panel_names_connected_project(bpy.context):
        shown = get_addon_data(bpy.context.scene).state.project_name
        raise MCPError(
            f"Cannot {action}: the scene names project {shown!r} but the "
            f"connection is still on {com.project_name!r}. Set project_name "
            "again with set_scene_parameters, or use transfer_data or "
            "run_simulation, which switch to it."
        )


def _refuse_scene_job(action: str) -> None:
    """Name the bake or capture that keeps the scene from being encoded."""
    from ...ui.dynamics.static_deform_ops import scene_job_refusal

    reason = scene_job_refusal()
    if reason:
        raise MCPError(f"Cannot {action}: {reason}")


def _refuse_frame_delivery(action: str) -> None:
    """Name the Render Animation or capture that keeps frames off the scene:
    Run, Resume and Fetch All rewrite the caches it plays or hides."""
    from ...ui.solver import frame_delivery_refusal

    reason = frame_delivery_refusal()
    if reason:
        raise MCPError(f"Cannot {action}: {reason}")


def _refuse_frames_arriving(action: str) -> None:
    """Name the fetch or run whose frames are still being applied: the check
    a Resume makes of the scene reads the writes of the frame pump as edits."""
    from ...ui.solver import _server_work_refusal

    # A run still going or a build is named by the refusals of those states.
    if com.frames_arriving() and not _server_work_refusal():
        raise MCPError(
            f"Cannot {action}: The solver is fetching or applying frames; "
            "wait for it to finish (get_fetch_status `frames_arriving`)")


def _topology_warnings() -> list[str]:
    """What Run, Resume and Fetch All report as a WARNING in the status bar:
    the mesh topology changed since the last transfer. It does not stop the
    operation, so the tool says it in its reply too."""
    from ...ui.solver import mesh_topology_stale_message

    message = mesh_topology_stale_message(bpy.context)
    return [message] if message else []


def _press_staged(op, name: str, reply, action: str = "", drift_texts=None,
                  at_once: dict | None = None, **staged):
    """Press a staged operator (Transfer, Run, Update Params, Resume) and
    return the tool's reply, or a ``Deferred`` of it.

    The stages encode the scene. Where Blender's event loop turns between the
    calls (``deferred.allowed``), they run as the panel's do, a slice per
    tick, with *staged* passed to the operator, and the reply waits for them.
    Without one (a background Blender, a script or driver calling the tool)
    they run inside this call, with *at_once* passed.

    Either way a stage that refuses (a scene that does not encode, one changed
    since the last transfer, a request the add-on turns down) is this call's
    refusal, which *action* words as "Cannot <action>: ...", and *name* as the
    failure of the tool.
    """
    def refused(text: str) -> str:
        if action:
            return f"Cannot {action}: {text.strip()}"
        return f"{name} failed: {text}"

    def press(**kwargs) -> None:
        try:
            op("EXEC_DEFAULT", **kwargs)
        except RuntimeError as exc:
            # Without *action* the decorator words it, a poll's refusal as
            # its reason alone.
            if not action:
                raise
            raise MCPError(refused(str(exc))) from None

    if not deferred.allowed():
        press(**(at_once or {}))
        return reply()

    def failed(level, text, own) -> dict:
        if own:
            message = str(text)
        else:
            if level == "ERROR":
                text = f"Error: {text}\n"
            message = refused(text)
        return {"status": "error", "message": message}

    def press_from_window() -> None:
        # The pump runs from a timer, whose context names no window.
        window = bpy.context.window or bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=window):
            press(**staged)

    return deferred.press_staged(
        press_from_window, reply, failed, english_text, drift_texts)


@simulation_handler
def transfer_data():
    """Transfer data to the solver.

    The scene's geometry and its parameters are encoded and uploaded. The
    force fields travel in the parameters: a field that anything moves or
    animates, and every Fluid Flow, is sampled at every solve frame, so the
    encode steps the timeline through them, and a Fluid Flow's volume
    travels for every one (get_force_field_settings bounds its size).

    The scene is encoded before this call returns, while Blender's interface
    keeps running: a scene edited, saved, undone or regrouped meanwhile, or
    Cancel pressed on the panel, refuses the call with nothing sent, as it
    does for run_simulation, update_params and the resume tools. The call is
    refused with the reason when the scene does not encode or the upload
    cannot start, while a bake, a deformation capture or a Resolve
    Intersections run is going (get_modal_job_status) or Render Animation
    steps the frame (get_render_animation_status), and while the scene has no
    dynamics to simulate, which the Solver panel says. The upload and the
    build go on after it returns; poll get_remote_status, and read
    `error` and `violations` there for a refusal by the server.
    """
    from ...ui.solver import SOLVER_OT_Transfer, has_simulatable_dynamics

    _refuse_scene_job("transfer data")
    # The line the Solver panel draws, which greys Transfer out.
    also = () if has_simulatable_dynamics(bpy.context.scene) else (
        "No dynamics to simulate, as the Solver panel says: no active SOLID, "
        "SHELL, ROD, PDRD or SAND group holds an object",
    )
    _require_operator_poll(SOLVER_OT_Transfer, "transfer data", also)
    return _press_staged(
        bpy.ops.solver.transfer, "transfer_data",
        lambda: {
            "message": "Data transfer initiated",
            "current_status": com.info.status.value,
        },
        action="transfer data", at_once={"at_once": True})


@simulation_handler
def run_simulation():
    """Start simulation.

    Refused, as the Run button refuses it, while the scene holds a solved
    animation (clear_local_animation removes it), and when the geometry or the
    parameters changed since the last transfer. The run goes on after this
    returns; poll get_remote_status, where `start_refusal` and `error` report
    a start the server turned down. Refused while Render Animation
    (get_render_animation_status), a deformation capture, a bake or a
    Resolve Intersections run (get_modal_job_status) is going, whose caches
    or meshes the run's frames and its start rewrite. `warnings` holds the line the button reports in the
    status bar when the mesh topology changed since the last transfer
    (empty otherwise); it does not stop the call.
    """
    from ...ui.solver import SOLVER_OT_Run, local_animation_blocks_run

    _refuse_frame_delivery("start simulation")
    if (com.is_connected() and not SOLVER_OT_Run.poll(bpy.context)
            and local_animation_blocks_run(bpy.context)):
        raise MCPError(
            "Cannot start simulation: the scene holds a solved animation, "
            "which Run does not overwrite; clear_local_animation removes it "
            f"({_status_detail()})"
        )
    _require_operator_poll(SOLVER_OT_Run, "start simulation",
                           statuses=_RUNNABLE)
    warnings = _topology_warnings()
    return _press_staged(
        bpy.ops.solver.run, "run_simulation",
        lambda: {
            "message": "Simulation started",
            "current_status": com.info.status.value,
            "warnings": warnings,
        },
        action="start simulation", at_once={"at_once": True})


@simulation_handler
def resume_simulation():
    """Continue the run on the server from its latest saved checkpoint.

    The panel offers Resume From, with the latest checkpoint already chosen.
    Refused when no checkpoint is saved, when the geometry or the
    parameters changed since the last transfer (resume_simulation_from picks
    an earlier checkpoint, list_checkpoint_frames lists them), and while
    Render Animation, a deformation capture, a bake or a Resolve
    Intersections run is going, whose caches or meshes the resumed frames
    rewrite, and while frames of the run just ended or of a fetch are still
    being applied (get_fetch_status `frames_arriving`). `warnings` holds the line the button reports in the
    status bar when the mesh topology changed since the last transfer
    (empty otherwise); it does not stop the call.
    """
    from ...ui.solver import SOLVER_OT_Resume

    _refuse_frame_delivery("resume simulation")
    _refuse_frames_arriving("resume simulation")
    _require_operator_poll(SOLVER_OT_Resume, "resume simulation",
                           statuses=_RESUMABLE, needs=_NEEDS_CHECKPOINT)
    warnings = _topology_warnings()
    return _press_staged(
        bpy.ops.solver.resume, "resume_simulation",
        lambda: {
            "message": "Simulation resumed",
            "current_status": com.info.status.value,
            "warnings": warnings,
        },
        staged=True)


@simulation_handler
def terminate_simulation():
    """Force terminate simulation.

    Accepted where the panel draws Terminate: while a run is simulating, and
    after the server refused a build because the solver of an ended run still
    holds the session (`exiting_refusal` in get_remote_status). Refused
    otherwise, and while the server is not running; abort_operation cancels a
    Transfer or a build. Returns once the request has been sent; poll get_remote_status until the run is no longer
    simulating, and read `error` there when it did not end.
    """
    from ...ui.solver_control_ops import SOLVER_OT_Terminate

    if not com.is_connected():
        raise MCPError(
            f"Cannot terminate the simulation: not connected ({_status_detail()})"
        )
    if not com.is_server_running():
        raise MCPError(
            "Cannot terminate the simulation: the server is not running, so "
            "there is nothing to send the request to; start_remote_server "
            "starts it, force_terminate_server ends a server that does not "
            f"answer (status={com.info.status.value})"
        )
    if not SOLVER_OT_Terminate.poll(bpy.context):
        raise MCPError(
            "Cannot terminate: no run is simulating, and no refusal asks for "
            "Terminate (abort_operation cancels a Transfer or a build) "
            f"({_status_detail()})"
        )
    services.terminate()
    return {
        "message": "Simulation termination initiated",
        "current_status": com.info.status.value,
    }


@simulation_handler
def kill_other_solvers():
    """Stop the solvers on the server that are not this project's.

    A run an earlier session left going, or a solver started outside the
    server, keeps the server from starting a run of this project.
    get_remote_status reports how many there are as `other_solvers`; this
    ends them, and never this project's own run. Returns once the request has
    been sent; poll get_remote_status until `other_solvers` is 0, and read
    `error` there when some were not ended.
    """
    from ...ui.solver_control_ops import SOLVER_OT_KillOtherSolvers

    _require_operator_poll(
        SOLVER_OT_KillOtherSolvers, "stop other solvers",
        needs=[(lambda: com.other_solvers > 0,
                "the server reports no solver of another project "
                "(`other_solvers` is 0 in get_remote_status)")])
    bpy.ops.solver.kill_other_solvers()
    return {
        "message": "Stop of other solvers initiated",
        "current_status": com.info.status.value,
    }


@simulation_handler
def save_and_quit_simulation():
    """Save and quit simulation gracefully.

    Refused where the panel offers no Save and Quit: unless a run is
    simulating on the connected server, and while another operation is in
    flight, which the request would cut across. Returns once the request has
    been sent; poll get_remote_status until the run has ended, then
    list_checkpoint_frames lists the state it saved.
    """
    from ...ui.solver_control_ops import SOLVER_OT_SaveAndQuit

    _require_operator_poll(
        SOLVER_OT_SaveAndQuit, "save and quit", run_ok=True,
        needs=[(_run_is_simulating,
                "no run of this project is simulating on the server "
                "(`current_status` in get_remote_status)")])
    services.save_and_quit()
    return {
        "message": "Save and quit initiated",
        "current_status": com.info.status.value,
    }


@simulation_handler
def update_params():
    """Update the parameters of the solver.

    The parameters are encoded again and uploaded, the force fields
    included, so a Fluid Flow's volume is sent again, as at Transfer, and
    read again at every solve frame when its source changed. Refused while a
    bake, a deformation capture or a Resolve Intersections run is going
    (get_modal_job_status), or Render Animation steps the frame
    (get_render_animation_status). Returns
    once the upload has started; poll get_remote_status until it is no longer
    sending, and read `error` there for a refusal by the server.
    """
    from ...ui.solver import SOLVER_OT_UpdateParams

    _refuse_scene_job("update parameters")
    _require_operator_poll(SOLVER_OT_UpdateParams, "update parameters",
                           statuses=_UPLOADED)
    return _press_staged(
        bpy.ops.solver.update_params, "update_params",
        lambda: {
            "message": "Parameter update initiated",
            "current_status": com.info.status.value,
        },
        staged=True)


@simulation_handler
def delete_remote_data():
    """Delete data on the remote server.

    Refused when the scene's project name is not the project the connection
    works on, as the panel greys the button then. Returns once the request has
    been sent; poll get_remote_status until `current_status` is "Waiting for Data"
    (the server holds none), and read `error` there when it does not.
    """
    from ...ui.solver import SOLVER_OT_DeleteRemoteData

    _refuse_other_project("delete remote data")
    _require_operator_poll(
        SOLVER_OT_DeleteRemoteData, "delete remote data",
        needs=[(lambda: (com.info.response or {}).get("data") == "READY",
                "the server holds no data of this project to delete")])
    # Use bpy.ops for the modal timer loop
    bpy.ops.solver.delete_remote_data()
    return {
        "message": "Remote data deletion initiated",
        "current_status": com.info.status.value,
    }


@simulation_handler
def fetch_animation():
    """Fetch the simulated frames from the server onto the objects.

    As the Fetch All Animation button: returns once the fetch has started, and
    when it finishes it sets the timeline to the simulated range and starts
    playback in Blender. get_fetch_status reports how it ended (`last_fetch`)
    and the frames it brought. Refused when the scene's project name is not
    the project the connection works on, while Render Animation
    (get_render_animation_status), a deformation capture, a bake or a Resolve
    Intersections run (get_modal_job_status) is going, whose caches or meshes
    the fetched frames rewrite, and while frames of an earlier fetch or of a
    run are still being applied. `warnings` holds the line the button reports in the
    status bar when the mesh topology changed since the last transfer
    (empty otherwise); it does not stop the call.
    """
    from ...ui.solver import SOLVER_OT_FetchData

    from ...ui.solver import frames_arriving_refusal

    _refuse_other_project("fetch animation")
    _refuse_frame_delivery("fetch animation")
    reason = frames_arriving_refusal()
    if reason:
        raise MCPError(f"Cannot fetch animation: {reason}")
    _require_operator_poll(
        SOLVER_OT_FetchData, "fetch animation", statuses=_RUNNABLE,
        needs=[(_has_simulated_frame,
                "the server holds no simulated frame yet; run_simulation "
                "makes them")])
    warnings = _topology_warnings()
    # Use bpy.ops for the modal timer loop
    bpy.ops.solver.fetch_remote_data()
    return {
        "message": "Animation fetch initiated",
        "current_status": com.info.status.value,
        "warnings": warnings,
    }


@mcp_handler
def clear_local_animation():
    """Clear the solved animation from Blender, as Clear Local Animation does.

    The solver cache of every object of an active group (its ContactSolverCache
    modifier and PC2 file) and the record of fetched frames are deleted, and
    the timeline returns to the starting frame. The objects' own keyframes,
    shape keys and captured deformations stay. An object a group of another
    scene still holds (a Linked Copy shares its objects) keeps its cache,
    which that group plays.

    Refused, as the button is, while a bake, a capture, an encode, Render
    Animation or Resolve Intersections runs, each of which reads the caches
    this deletes or the frame it sets back (get_modal_job_status names the
    job), and while a fetch or a simulation is under way.
    """
    from ...ui.solver import (
        SOLVER_OT_ClearAnimation,
        local_animation_blocks_run,
        solver_cache_delete_refusal,
    )

    reason = solver_cache_delete_refusal()
    if reason:
        raise MCPError(f"Cannot clear animation: {reason}")
    _require_operator_poll(
        SOLVER_OT_ClearAnimation, "clear animation", connected=False,
        needs=[(lambda: local_animation_blocks_run(bpy.context),
                "the scene holds no solved animation to clear")])
    # Use bpy.ops since the operator contains complex clear logic
    bpy.ops.solver.clear_animation()
    return "Local animation data cleared"


@mcp_handler
def list_checkpoint_frames():
    """List resumable checkpoint frames saved on the server.

    Returns the Blender frames of the saved states a resume can continue
    from, read from the latest solver status response: a checkpoint asked for
    at frame F through set_save_checkpoint_frames is listed as F, whatever the
    starting frame. Empty until at least one checkpoint has been saved (via
    Save Checkpoints, Auto Save, or Save State on Finish). Use
    resume_simulation to continue from the latest one.
    """
    from ...models.groups import get_addon_data
    from ...ui.solver import saved_checkpoint_frames

    frames = saved_checkpoint_frames(
        get_addon_data(bpy.context.scene).state, com.saved_state_frames())
    return {"checkpoint_frames": frames, "count": len(frames)}


@mcp_handler
def resume_simulation_from(frame: int):
    """Resume the simulation from a specific saved checkpoint frame.

    Continues the run already on the server from the chosen checkpoint
    (a Blender frame, as list_checkpoint_frames lists it) without
    re-uploading or rebuilding: frames before the checkpoint are kept, the
    rest are overwritten. Refuses if the geometry
    has drifted (transfer_data + run_simulation instead) or the parameters
    have changed (update_params first), and while Render Animation, a
    deformation capture, a bake or a Resolve Intersections run is going, and
    while frames of the run just ended or of a fetch are still being applied
    (get_fetch_status `frames_arriving`). Use
    list_checkpoint_frames to see the
    available frames; resume_simulation continues from the latest one. `warnings` holds the line the button reports in the
    status bar when the mesh topology changed since the last transfer
    (empty otherwise); it does not stop the call.

    Args:
        frame: Blender frame of the saved checkpoint to resume from, at most
            1048574.
    """
    from ...models.groups import get_addon_data
    from ...core.facade import engine
    from ...core.encoder.mesh import compute_data_hash
    from ...core.encoder.params import compute_param_hash
    from ...ui.solver import (
        SOLVER_OT_ResumeFrom,
        _check_project_name_sync,
        saved_checkpoint_frames,
    )

    from ...core.limits import frame_past_timeline_refusal

    refusal = frame_past_timeline_refusal("frame", frame)
    if refusal is not None:
        raise MCPError(refusal)
    _refuse_frame_delivery("resume from a checkpoint")
    _refuse_frames_arriving("resume from a checkpoint")
    _require_operator_poll(SOLVER_OT_ResumeFrom, "resume from a checkpoint",
                           statuses=_RESUMABLE, needs=_NEEDS_CHECKPOINT)
    context = bpy.context

    # Mirror SOLVER_OT_ResumeFrom.invoke(), which EXEC_DEFAULT below skips.
    # It switches to the panel's project first, and the checkpoints are that
    # project's, so the frame is checked only after the switch.
    error = _check_project_name_sync(context)
    if error:
        raise MCPError(error)
    saved = saved_checkpoint_frames(
        get_addon_data(context.scene).state, com.saved_state_frames())
    target = int(frame)
    if target not in saved:
        raise MCPError(
            f"Frame {target} is not a saved checkpoint. Available frames: {saved}"
        )

    # Resume never re-uploads or rebuilds, so refuse when the live encoding
    # has drifted from what the server last echoed. The operator's staged
    # press asks that itself, a slice per tick.
    later = deferred.allowed()
    drifted = (
        "Geometry has changed; resume is not possible. Transfer and run "
        "for a fresh simulation.",
        "Parameters have changed since the last transfer. Call update_params "
        "before resuming.",
    )
    if not later:
        try:
            local_data = compute_data_hash(context)
            local_param = compute_param_hash(context)
        except ValueError as e:
            raise MCPError(str(e))
        if engine.state.server_data_hash and local_data != engine.state.server_data_hash:
            raise MCPError(drifted[0])
        if engine.state.server_param_hash and local_param != engine.state.server_param_hash:
            raise MCPError(drifted[1])

    # Populate the checkpoint-picker state the operator's execute() reads,
    # selecting the requested frame, then drive execute() (com.resume +
    # modal) directly, bypassing the interactive dialog.
    warnings = _topology_warnings()
    state = get_addon_data(context.scene).state
    state.checkpoint_frames.clear()
    target_index = -1
    for i, saved_frame in enumerate(saved):
        item = state.checkpoint_frames.add()
        item.frame = saved_frame
        if saved_frame == target:
            target_index = i

    def reply():
        return {
            "message": f"Resuming simulation from checkpoint frame {target}",
            "current_status": com.info.status.value,
            "warnings": warnings,
        }

    # The operator reads the row as it is pressed.
    with selected_row(state, "checkpoint_frames_index", target_index):
        # ``checked``: the press the dialog's OK makes, which runs the
        # guards before resuming.
        return _press_staged(
            bpy.ops.solver.resume_from, "resume_simulation_from", reply,
            drift_texts=drifted, **({"checked": True} if later else {}))


def _export_sim_cache(op, filepath: str, kind: str, suffixes: tuple) -> dict:
    """Shared body for the two cache exporters.

    The preconditions are checked here rather than left to the operator
    because bpy.ops returns only a status set: a CANCELLED export would
    otherwise reach the caller with no reason attached, and the reasons
    (a run still in flight, unfetched frames, nothing simulated yet) each
    call for a different next step.
    """
    import os

    from ...ui.dynamics import export_ops
    from ...ui.dynamics.export_ops import _excluded_sim_curves, preflight_error

    context = bpy.context
    error = preflight_error(context)
    if error:
        raise MCPError(f"Cannot export {kind}: {error}")

    if not filepath:
        raise MCPError("filepath is required")
    # The panel's file browser rewrites a suffix its format does not use; a
    # call that names one is refused rather than writing it under that name.
    if os.path.splitext(filepath)[1].lower() not in suffixes:
        raise MCPError(
            f"filepath for {kind} must end in {', '.join(suffixes)}, got {filepath!r}"
        )
    resolved = output_path(filepath)
    parent = os.path.dirname(resolved)
    if not os.path.isdir(parent):
        raise MCPError(f"Destination directory does not exist: {parent}")

    excluded_curves = _excluded_sim_curves(context)
    export_ops.last_export = None
    try:
        status = op("EXEC_DEFAULT", filepath=resolved)
    except RuntimeError as exc:
        # The operator reports an ERROR before returning CANCELLED, and
        # bpy.ops raises an operator's ERROR report as this RuntimeError, so
        # the reason arrives here and not in the status set below. Restating
        # it as an MCPError keeps the failure inside this module's error type
        # (ValueError through the Python API) instead of a bare RuntimeError.
        raise MCPError(f"{kind} export failed: {exc}") from exc
    if "FINISHED" not in status:
        raise MCPError(
            f"{kind} export did not complete ({', '.join(sorted(status))}). "
            f"Check the Blender console via get_console_lines."
        )

    result = {
        "message": f"Exported the simulated mesh sequence to {resolved}",
        "filepath": resolved,
        "format": kind,
    }
    done = export_ops.last_export
    if done is None:
        raise MCPError(
            f"{kind} export finished but recorded nothing of what it wrote"
        )
    result["exported"] = done["exported"]
    result["frame_start"] = done["frame_start"]
    result["frame_end"] = done["frame_end"]
    result["hidden_not_exported"] = done["hidden_not_exported"]
    result["no_cache_not_exported"] = done["no_cache_not_exported"]
    if done["hidden_not_exported"]:
        result["message"] += (
            f". {len(done['hidden_not_exported'])} object(s) hidden in the "
            "viewport (by their collection) were not exported: "
            + ", ".join(done["hidden_not_exported"])
        )
    if done["no_cache_not_exported"]:
        result["message"] += (
            f". {len(done['no_cache_not_exported'])} mesh(es) with a solver "
            "cache modifier were not exported, since the cache file is "
            "missing or holds no frame: "
            + ", ".join(done["no_cache_not_exported"])
        )
    if excluded_curves:
        result["excluded_curves"] = excluded_curves
        result["message"] += (
            f". {len(excluded_curves)} rod/curve object(s) were not exported, "
            "which this cache format does not carry"
        )
    return result


@mcp_handler
def export_usd(filepath: str):
    """Export the simulated mesh sequence as a USD cache.

    A lighter alternative to baking shape keys: the deformation is sampled per
    frame from the solver cache into a file other DCC tools can play back.
    Requires every frame to be fetched first; call fetch_animation and wait for
    it to finish. Rod and curve objects are not carried by this format. A mesh
    whose cache does not fit it or cannot be read refuses the export.

    The reply says what the export wrote, as the button's status-bar lines do:
    `exported` names the objects, `frame_start` and `frame_end` the frames
    written, `hidden_not_exported` the objects left out because their
    collection is disabled in the viewport (an object's own hide flags are
    lifted for the export, a collection's cannot be), `no_cache_not_exported`
    the meshes that carry a solver cache modifier but whose cache file is
    missing or holds no frame, and `excluded_curves` the rod and curve
    objects the format does not carry.

    Args:
        filepath: Destination path, used as given once a leading "//"
            blend-relative prefix or a "~" is resolved; any other relative
            path is refused. The suffix is what picks the
            USD flavor and it is never rewritten, so pass one of .usdc
            (crate), .usda (ASCII), .usd or .usdz (package). The parent
            directory must already exist. A file already there is replaced only
            by a whole export; a failed one leaves it as it was, and a
            read-only file or a folder there is refused.
    """
    return _export_sim_cache(
        bpy.ops.solver.export_usd, filepath, "USD",
        (".usdc", ".usda", ".usd", ".usdz"),
    )


@mcp_handler
def export_alembic(filepath: str):
    """Export the simulated mesh sequence as an Alembic (ABC) cache.

    A lighter alternative to baking shape keys: the deformation is sampled per
    frame from the solver cache into a file other DCC tools can play back.
    Requires every frame to be fetched first; call fetch_animation and wait for
    it to finish. Rod and curve objects are not carried by this format. A mesh
    whose cache does not fit it or cannot be read refuses the export.

    The reply says what the export wrote, as the button's status-bar lines do:
    `exported` names the objects, `frame_start` and `frame_end` the frames
    written, `hidden_not_exported` the objects left out because their
    collection is disabled in the viewport (an object's own hide flags are
    lifted for the export, a collection's cannot be), `no_cache_not_exported`
    the meshes that carry a solver cache modifier but whose cache file is
    missing or holds no frame, and `excluded_curves` the rod and curve
    objects the format does not carry.

    Args:
        filepath: Destination .abc path, used as given once a leading "//"
            blend-relative prefix or a "~" is resolved; any other relative
            path is refused. The parent directory must
            already exist. A file already there is replaced only by a whole
            export; a failed one leaves it as it was, and a read-only file or
            a folder there is refused.
    """
    return _export_sim_cache(
        bpy.ops.solver.export_alembic, filepath, "Alembic", (".abc",))


@mcp_handler
def get_fetch_status():
    """Report which simulated frames have been fetched back into Blender.

    Fetching is a modal operation: `fetch_animation` returns as soon as it has
    started, so a caller needs a separate way to see how far it got. The export
    tools refuse while any frame is still unfetched, and `bpy.ops` hands back
    only a canceled status without the reason, so this reports the export
    preflight verdict alongside the frame list: `export_ready` is true when
    the export tools would run, and `export_blocked_reason` is the line that
    stops them otherwise (null when ready).

    `fetched_frames` is what landed locally, as Blender frames, which is a
    different question from `list_checkpoint_frames` (frames saved on the
    remote), from `get_remote_status` (how the run itself is doing), and from
    `get_modal_job_status` (whether a bake or a deformation capture is still
    running inside Blender). `expected_frame_count` is the scene's Frame
    Count, which counts the starting frame: that frame is the objects' own
    pose and is never fetched, so a complete fetch lists the
    `expected_frame_count - 1` frames after it.

    `last_fetch` is how the latest Fetch All (this tool's or the button's)
    ended, with the `level` (INFO or ERROR) and `message` the status bar
    showed: an ERROR when it failed, was aborted or lost its connection,
    which leaves fewer frames than it asked for. Null while one is running,
    before any has run on this file, and after a new connection.
    `frames_arriving` is true while frames from the server are on their way
    onto the objects, a Fetch All's or a run's (whose last frames are fetched
    as it ends, after get_remote_status has left Simulation Running), so
    `fetched_frames` can still grow; the tools that write the caches are
    refused until it is false.

    `unfetched_count` is the count in the panel's "frames unfetched" warning
    (0 while a run is going). `modifiers_bake_removes` maps each object to
    the modifiers above its simulation cache that baking it deletes, the
    list the bake dialog shows before it runs; check it before a bake.

    `unexportable_curves` names the simulated rod and curve objects that
    export_usd and export_alembic leave out, since those formats carry no
    curve cache; bake_all_animation is the route that carries them.
    """
    from ...core.encoder import resolve_start_frame
    from ...models.groups import get_addon_data
    from ...ui.dynamics.bake_ops import (
        bake_removed_modifiers,
        unfetched_frame_count,
    )
    from ...ui.dynamics.export_ops import _excluded_sim_curves, preflight_error
    from ...ui.dynamics.job_outcomes import FETCH, outcomes_on

    scene = bpy.context.scene
    if scene is None:
        raise MCPError("No active Blender scene")

    state = get_addon_data(scene).state
    # The record holds solver frames; every frame a tool reports is a Blender
    # frame, as the Fetch button sets the timeline end from the same record.
    start_frame = resolve_start_frame(state)
    fetched = sorted(
        frame + start_frame for frame in state.convert_fetched_frames_to_list()
    )
    blocker = preflight_error(bpy.context)

    return {
        "fetched_frames": fetched,
        "fetched_count": len(fetched),
        "last_fetch": outcomes_on(com.session_id).get(FETCH),
        "frames_arriving": com.frames_arriving(),
        "expected_frame_count": state.frame_count,
        "unfetched_count": unfetched_frame_count(scene),
        "modifiers_bake_removes": bake_removed_modifiers(bpy.context),
        "export_ready": blocker is None,
        "export_blocked_reason": blocker,
        "unexportable_curves": list(_excluded_sim_curves(bpy.context)),
    }


# ---------------------------------------------------------------------------
# Long-running modal jobs: the keyframe bake, the STATIC deformation capture
# and the pin deformation capture.
#
# Each of the three keeps running on a timer after the tool that started it
# has returned, so an agent that starts one needs a way to ask whether it is
# still going and a way to stop it. An abort operator only raises its job's
# abort flag; the modal loop reads that flag on its next tick and unwinds
# there, which is why no tool below reports a job as already stopped.
#
# The job dictionaries themselves are private to the three ui.dynamics
# modules. What these adapters read is the public view of them: ``is_*_running``
# and ``*_progress_snapshot`` for the state, and the abort operator's own poll,
# which is true while the job is active and its abort flag is still clear, for
# whether that flag is already raised. An abort operator is not the only writer
# of the flag: both deformation captures raise it themselves when a per-frame
# sample fails, so a raised flag reports that the job is unwinding and not that
# a tool necessarily asked it to.
# ---------------------------------------------------------------------------

_BAKE_JOB = "bake"
_STATIC_CAPTURE_JOB = "static_deformation_capture"
_PIN_CAPTURE_JOB = "pin_deformation_capture"
_RESOLVE_JOB = "resolve_intersections"


def _job_state(key: str, abort_tool: str, is_running, snapshot, abort_cls) -> dict:
    """One modal job's state, reported through the owning module's public API.

    Progress is filled in only while the job is running: the counters are
    cleared once a job ends, so a zero read from a job that is not running
    says nothing about what that job did.
    """
    if not is_running():
        return {
            "job": key,
            "running": False,
            "abort_requested": False,
            "abort_tool": abort_tool,
            "frames_done": None,
            "frames_total": None,
            "item_count": None,
            "status_line": None,
        }
    frames_done, frames_total, status_line, item_count = snapshot()
    return {
        "job": key,
        "running": True,
        # The abort operator polls true only while the job is active and its
        # abort flag is still clear, so a running job whose poll is false is
        # one whose abort flag is raised, by an abort tool or by the job
        # itself on a frame it could not sample.
        "abort_requested": not bool(abort_cls.poll(bpy.context)),
        "abort_tool": abort_tool,
        "frames_done": int(frames_done),
        "frames_total": int(frames_total),
        "item_count": int(item_count),
        "status_line": str(status_line),
    }


def _bake_job_state() -> dict:
    """State of the keyframe bake job."""
    from ...ui.dynamics.bake_ops import (
        SOLVER_OT_BakeAbort,
        bake_progress_snapshot,
        is_bake_finalizing,
        is_bake_running,
    )

    state = _job_state(
        _BAKE_JOB,
        "abort_bake",
        is_bake_running,
        bake_progress_snapshot,
        SOLVER_OT_BakeAbort,
    )
    # Abort is not offered while the caches are being removed, which is no
    # abort in flight.
    if is_bake_finalizing():
        state["abort_requested"] = False
    return state


def _static_capture_job_state() -> dict:
    """State of the STATIC deformation capture job."""
    from ...ui.dynamics.static_deform_ops import (
        SOLVER_OT_CaptureAbort,
        capture_progress_snapshot,
        is_capture_running,
    )

    return _job_state(
        _STATIC_CAPTURE_JOB,
        "abort_static_deformation_capture",
        is_capture_running,
        capture_progress_snapshot,
        SOLVER_OT_CaptureAbort,
    )


def _pin_capture_job_state() -> dict:
    """State of the pin deformation capture job."""
    from ...ui.dynamics.pin_capture_ops import (
        SOLVER_OT_PinCaptureAbort,
        is_pin_capture_running,
        pin_capture_progress_snapshot,
    )

    return _job_state(
        _PIN_CAPTURE_JOB,
        "abort_pin_deformation_capture",
        is_pin_capture_running,
        pin_capture_progress_snapshot,
        SOLVER_OT_PinCaptureAbort,
    )


def _resolve_job_state() -> dict:
    """State of the panel's background Resolve All Intersections run.

    It counts passes over the overlaps, not frames, so the frame counters
    stay null and ``status_line`` says where it is.
    """
    from ...mesh_ops.intersection_ops import get_busy

    busy = get_busy()
    return {
        "job": _RESOLVE_JOB,
        "running": busy is not None,
        "abort_requested": bool(busy and busy["canceling"]),
        "abort_tool": "abort_resolve_intersections",
        "frames_done": None,
        "frames_total": None,
        "item_count": None,
        "status_line": None if busy is None else (
            f"{busy['stage'] or 'setting up'}: iteration {busy['iteration']}, "
            f"{busy['pairs']} pair(s) inside their margin"
        ),
    }


def _request_abort(state: dict, operator, label: str) -> dict:
    """Raise a running job's abort flag, or refuse and name the reason.

    The operator's return value is checked rather than assumed: it is the
    only thing bpy.ops hands back, and a job left running while this reported
    success would leave the caller polling for a stop that was never asked
    for.
    """
    if not state["running"]:
        raise MCPError(
            f"No {label} is running, so there is nothing to abort. "
            "Call get_modal_job_status for the jobs running now."
        )
    if state["abort_requested"]:
        raise MCPError(
            f"The {label} is already unwinding: its abort flag is raised, "
            "either by an earlier abort call or by the job itself on a frame "
            "it could not sample. The job stops on its next timer tick; poll "
            "get_modal_job_status until it reports running false; its "
            "last_outcomes then says why it ended."
        )
    result = operator("EXEC_DEFAULT")
    if "FINISHED" not in result:
        raise MCPError(
            f"The abort operator for the {label} returned "
            f"{', '.join(sorted(result))} instead of FINISHED, so the job was "
            "not asked to stop."
        )
    return {
        "message": (
            f"Requested an abort of the {label}. It takes effect on the job's "
            "next timer tick; poll get_modal_job_status until the job reports "
            "running false."
        ),
        "job": state["job"],
        "operator_result": sorted(result),
    }


@mcp_handler
def abort_bake():
    """Stop a running keyframe bake and undo what it has written so far.

    Baking an animation runs as a modal job that keeps going after
    bake_group_animation or bake_all_animation returns. This raises that job's
    abort flag. The job stops on its next timer tick and rolls back what it
    wrote: the shape keys and F-curves it added are removed and the curve
    handle types it changed are restored, leaving the PC2 caches, the
    ContactSolverCache modifiers and group membership as they were before the
    bake started.

    bake_group_single_frame and bake_all_single_frame start no such job. Each
    bakes its one frame inline and is complete when its own tool call returns,
    so a single-frame bake is never in flight, there is nothing to poll for and
    nothing here to abort.

    Refused when no bake is running, refused again while an abort of the
    same bake is already in flight, and refused once every frame is keyed and
    the job is removing the solver caches, which it then finishes. Call
    get_modal_job_status for the jobs running now, and poll it afterwards
    until the bake reports running false.

    This stops the bake inside Blender. abort_operation stops an operation on
    the solver server, which is a different job.
    """
    from ...ui.dynamics.bake_ops import is_bake_finalizing

    if is_bake_finalizing():
        raise MCPError(
            "The bake has keyed every frame and is removing the solver caches, "
            "so it can no longer be aborted. Call get_modal_job_status until it "
            "reports running false."
        )
    return _request_abort(_bake_job_state(), bpy.ops.solver.bake_abort, "bake")


@mcp_handler
def abort_static_deformation_capture():
    """Stop a running STATIC collider deformation capture.

    capture_static_deformation and recapture_all_deformations start a modal job
    that steps the timeline and samples the shape of each deforming STATIC
    collider. This raises the job's abort flag. The job stops on its next timer
    tick, restores the frame it started from, and re-enables the
    ContactSolverCache modifiers it suspended for the sampling.

    A capture writes an object's result only once every frame of that object is
    sampled, so the frames taken before the abort are discarded and each object
    keeps the deformation cache it already had. get_static_deformation_status
    reports what is on an object; run the capture again to record it.

    Inside a recapture_all_deformations run the static phase runs first and the
    pin phase is queued behind it, so aborting here cancels the whole run: the
    pin phase never starts and those pins keep the captures they already had.
    Capture them with capture_pin_deformation, or start
    recapture_all_deformations again.

    Refused when no static capture is running, and refused again while an abort
    of it is already in flight. Call get_modal_job_status for the jobs running
    now, and poll it afterwards until this job reports running false.
    """
    return _request_abort(
        _static_capture_job_state(),
        bpy.ops.solver.capture_abort,
        "STATIC deformation capture",
    )


@mcp_handler
def abort_pin_deformation_capture():
    """Stop a running pin deformation capture.

    capture_pin_deformation and recapture_all_deformations start a modal job
    that steps the timeline and samples the moving pin vertices of each
    animated pin. This raises the job's abort flag. The job stops on its next
    timer tick, restores the frame it started from, and re-enables the
    ContactSolverCache modifiers it suspended for the sampling.

    A capture writes a pin's result only once every frame of that pin is
    sampled, so the frames taken before the abort are discarded and each pin
    keeps the capture it already had. get_pin_deformation_status reports what is
    on a pin; run the capture again to record it.

    Refused when no pin capture is running, and refused again while an abort of
    it is already in flight. Call get_modal_job_status for the jobs running now,
    and poll it afterwards until this job reports running false.
    """
    return _request_abort(
        _pin_capture_job_state(),
        bpy.ops.solver.pin_capture_abort,
        "pin deformation capture",
    )


@mcp_handler
def abort_resolve_intersections():
    """Stop the Resolve All Intersections run started from the panel.

    The panel's button solves the shells in a background process while the
    interface stays usable; this is its Abort button. A run stopped while it
    sets up leaves the shells as they were, and one stopped later keeps the
    state reached so far. resolve_all_intersections and resolve_intersections
    solve in line and have finished when they return, so there is never
    anything of theirs to abort.

    Refused when no panel run is going, and refused again while an abort of it
    is already in flight. Poll get_modal_job_status until the job reports
    running false.
    """
    return _request_abort(
        _resolve_job_state(),
        bpy.ops.object.resolve_all_intersections_abort,
        "Resolve All Intersections run",
    )


@mcp_handler
def get_modal_job_status():
    """Report which long-running bake, capture or resolve job is running now.

    Four jobs run on a timer inside Blender: the keyframe bake, the STATIC
    collider deformation capture, the pin deformation capture, and the Resolve
    All Intersections run the panel's button starts. This reports all four in
    one call, each with how far it is and the tool that stops it.

    ``running_jobs`` names the jobs running now (an empty list when none) and
    ``any_running`` is true when it holds one.

    ``jobs`` carries one entry per job. ``bake`` is started by
    bake_group_animation or bake_all_animation and stopped by abort_bake.
    ``static_deformation_capture`` is started by capture_static_deformation or
    recapture_all_deformations and stopped by
    abort_static_deformation_capture. ``pin_deformation_capture`` is started by
    capture_pin_deformation or recapture_all_deformations and stopped by
    abort_pin_deformation_capture. ``resolve_intersections`` is started only
    from the panel and stopped by abort_resolve_intersections; its frame
    counters are always null, and get_resolve_intersections_report reads how
    its run ended.

    bake_group_single_frame and bake_all_single_frame start none of the three.
    Each bakes its one frame inline and is complete when its own tool call
    returns, so ``bake`` stays running false throughout and there is nothing to
    poll for after one of them.

    ``last_outcomes`` holds how the latest bake, capture, Re-capture All and
    Fetch All (``fetch_animation``, get_fetch_status's `last_fetch`)
    ended (``level`` INFO or ERROR, and the message the status bar showed),
    keyed by job name; a job that starts again drops its entry, a file load
    drops those of the file left, and a new connection drops Fetch All's. A
    job Blender canceled, as loading a file does, is held as an ERROR that
    says so. An add-on reload or disable (the reload button, the debug reload
    port) ends every running job the same way: each is held as an ERROR
    "Cut short by an add-on reload or disable", Resolve Intersections' under
    `resolve_intersections`, and the outcomes survive the reload, so a job
    that is no longer running with no outcome was never started on this file.

    A job belongs to the scene that was active when it started. Making another
    scene active stops a capture (its outcome is an ERROR naming the scene
    change, and the scene it ran on is back on its own frame); a bake goes on
    and finishes on the scene it started on.

    ``abort_requested`` is true once the job is unwinding, whether an abort tool
    asked for it or the job hit an internal failure: the two deformation
    captures raise the same flag on a frame they could not sample. Either way
    the job has not yet reached the tick that stops it. ``frames_done``,
    ``frames_total``, ``item_count`` (objects for the bake and the STATIC
    capture, pins for the pin capture) and ``status_line`` are null while a job
    is not running, because those counters are cleared when a job ends.

    This covers the jobs running inside Blender. get_fetch_status reports how
    much of a solve has been fetched back into Blender and whether an export
    would be accepted, and get_remote_status reports the run on the server.
    """
    from ...ui.dynamics.job_outcomes import outcomes_on

    jobs = [
        _bake_job_state(),
        _static_capture_job_state(),
        _pin_capture_job_state(),
        _resolve_job_state(),
    ]
    running = [job["job"] for job in jobs if job["running"]]
    return {
        "jobs": jobs,
        "running_jobs": running,
        "any_running": bool(running),
        "last_outcomes": outcomes_on(com.session_id),
    }


# ---------------------------------------------------------------------------
# Local caches: the warnings under the Solver panel's bake buttons, and
# the two buttons that act on them.
# ---------------------------------------------------------------------------


def _pc2_migration(context):
    """The folder rename Migrate PC2 Cache would undo, or None."""
    from ...ui.solver import _detect_pc2_basename_mismatch

    mismatch = _detect_pc2_basename_mismatch(context)
    if mismatch is None:
        return None
    old_name, new_name = mismatch
    return {"from": f"data/{old_name}/", "to": f"data/{new_name}/"}


@mcp_handler
def get_cache_status():
    """Report the local solver caches the Solver panel warns about.

    `missing_pc2_paths` lists every cache file an object of an active group
    plays back that is not on disk, which is what renaming or copying the
    .blend without its data folder leaves. `migration` is the folder move
    migrate_pc2_cache would make when every such object points into one
    data/<old>/ folder named after the file's previous name, or null.
    `stale_caches` names the objects that carry a ContactSolverCache
    modifier but belong to no group of any scene, which is what duplicating
    a simulated object leaves; remove_stale_caches takes those modifiers off.
    """
    from ...core.pc2 import find_orphan_solver_caches
    from ...ui.solver import _find_missing_pc2_paths

    context = bpy.context
    return {
        "missing_pc2_paths": list(_find_missing_pc2_paths(context)),
        "migration": _pc2_migration(context),
        "stale_caches": [obj.name for obj in find_orphan_solver_caches()],
    }


@mcp_handler
def remove_stale_caches():
    """Remove the ContactSolverCache modifiers left on objects in no group of
    any scene.

    Duplicating a simulated object copies its cache modifier onto a copy
    that belongs to no group, so the copy plays back a cache nothing
    simulates, usually from a path that resolves to nothing. This is the
    Remove Stale Cache button: the modifiers go and the PC2 files stay on
    disk, because a copy's modifier normally points at the original's cache.
    get_cache_status lists them first. With none, nothing changes and
    `removed` is empty. Refused while Render Animation runs, which plays every
    cache, these included (get_render_animation_status).
    """
    from ...core.pc2 import find_orphan_solver_caches
    from ...ui.dynamics.group_ops import group_removal_refusal

    refusal = group_removal_refusal()
    if refusal:
        raise MCPError(f"Cannot remove stale caches: {refusal}")
    before = [obj.name for obj in find_orphan_solver_caches()]
    if not before:
        return {"message": "No stale caches to remove", "removed": []}
    bpy.ops.solver.remove_stale_caches()
    left = {obj.name for obj in find_orphan_solver_caches()}
    removed = [name for name in before if name not in left]
    if left:
        raise MCPError(
            f"Removed the stale cache from {len(removed)} object(s), but "
            f"{', '.join(sorted(left))} still carry one"
        )
    return {
        "message": f"Removed the stale cache from {len(removed)} object(s)",
        "removed": removed,
    }


@mcp_handler
def migrate_pc2_cache(keep_copy: bool = True):
    """Move the cache folder of a renamed .blend under its new name.

    After a .blend is renamed or copied, its objects still play back from
    data/<old name>/ beside it. This is the Migrate PC2 Cache button: the
    folder is copied (or moved) to data/<new name>/ and every
    ContactSolverCache modifier path is rewritten to it in the same step.
    Refused when get_cache_status reports no `migration`, and when the new
    folder already holds something other than captured deformations. Those
    are the file's own (a Save As carries them) and stay. A rename that
    changes only the case of the name, on a file system that ignores case
    (Windows, macOS), renames the one folder in place, so keep_copy is
    refused there. Refused too while a bake, a capture, a Transfer encode,
    Render Animation or a Resolve run is in progress, all of which read the
    folder's caches across timer ticks, and while a fetch, a simulation or
    its start writes frames into them, as the button is greyed out then.

    Args:
        keep_copy: Keep data/<old name>/ as a backup and copy it; false
            renames it instead
    """
    from ...ui.solver import cache_folder_refusal

    refusal = cache_folder_refusal()
    if refusal:
        raise MCPError(refusal)
    context = bpy.context
    migration = _pc2_migration(context)
    if migration is None:
        raise MCPError(
            "Nothing to migrate: the cache folder already matches the file's "
            "name, or the objects point into more than one folder "
            "(get_cache_status lists the missing files)"
        )
    try:
        status = bpy.ops.solver.migrate_pc2_folder("EXEC_DEFAULT", keep_copy=keep_copy)
    except RuntimeError as exc:
        # The operator reports its refusal as an ERROR, which bpy.ops raises.
        raise MCPError(f"Migration failed: {exc}") from exc
    if "FINISHED" not in status:
        raise MCPError(f"Migration did not complete ({', '.join(sorted(status))})")
    return {
        "message": (
            f"{'Copied' if keep_copy else 'Moved'} {migration['from']} to "
            f"{migration['to']} and rewrote the cache paths"
        ),
        "from": migration["from"],
        "to": migration["to"],
        "kept_copy": keep_copy,
    }
