# License: GPL-3.0-or-later
"""Simulation control handlers (transfer, run, resume, fetch, etc.)."""

import bpy  # pyright: ignore

from ...core.op_reports import hearing
from ...core.client import communicator as com
from ...core import services
from ...core.selected_row import selected_row
from .. import deferred
from ..deferred import Press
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
# The statuses the Resume buttons' polls accept; Ready is not among them.
_RESUMABLE = ("RESUMABLE", "SIMULATION_FAILED")
_UPLOADED = ("WAITING_FOR_BUILD", "READY", "RESUMABLE", "SIMULATION_FAILED")


def _run_is_simulating() -> bool:
    from ...ui.solver_control_ops import run_is_simulating

    return run_is_simulating()


def _has_simulated_frame() -> bool:
    frame = (com.info.response or {}).get("frame", -1)
    return (int(frame) if frame is not None else -1) > 0


_NEEDS_CHECKPOINT = [
    (lambda: len(com.saved_state_frames()) > 0,
     "no checkpoint is saved; list_checkpoint_frames shows what exists. "
     "A run saves one only when Save State on Finish (save_state_on_finish), "
     "Auto Save (auto_save) or Save Checkpoints is set before run_simulation"),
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
    from ...ui.solver import PanelHint

    heard: list[str] = []
    if "poll_message_set" not in op_cls.__dict__:
        op_cls.poll_message_set = staticmethod(
            lambda message, *_rest: None if isinstance(message, PanelHint) else heard.append(str(message))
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
        # Ready is where a run that saved no checkpoint ends, so the missing
        # checkpoint is what to tell, not only the status.
        if needs is _NEEDS_CHECKPOINT and status == RemoteStatus.READY:
            still_true, message = needs[0]
            if not still_true():
                hint = message
        return f"the status is {status.value!r}, which does not allow it: {hint}"
    for still_true, message in needs:
        if not still_true():
            return message
    return ""


def _no_dynamics_line() -> tuple:
    """The line the Solver panel draws, which greys Transfer and Update Params
    out, as ``_require_operator_poll``'s *also*."""
    from ...ui.solver import has_simulatable_dynamics

    return () if has_simulatable_dynamics(bpy.context.scene) else (
        "No dynamics to simulate, as the Solver panel says: no active SOLID, "
        "SHELL, ROD, PDRD or SAND group holds an object",
    )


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
    operation, so the tool says it in its reply too. Asked once the operator
    has run its check, which is the one the reply tells of."""
    from ...ui.solver import topology_said

    message = topology_said()
    return [message] if message else []


def _wind_warnings() -> list[str]:
    """What the press reported in the status bar on groups the wind does not
    move, sand meshes with faces and sewn pieces inflation cannot puff. It does
    not stop the operation."""
    from ...ui.solver import inflation_said, sand_said, wind_said

    return [message for message in (wind_said(), sand_said(), inflation_said())
            if message]


def _still_air_warnings() -> list[str]:
    """The same of the scene as it is, for a run that presses no button here."""
    from ...core import inflate_fronts, sand_mesh, wind_reach

    found = []
    names = wind_reach.unmoved_in_scene(bpy.context.scene)
    if names:
        found.append(wind_reach.WARNING.format(groups=wind_reach.quoted(names)))
    names = sand_mesh.members_in_scene(bpy.context.scene)
    if names:
        found.append(sand_mesh.WARNING.format(names=sand_mesh.quoted(names)))
    pairs = inflate_fronts.unpuffed_in_scene(bpy.context.scene)
    if pairs:
        found.append(inflate_fronts.WARNING.format(pairs=pairs))
    return found


def _fluid_volume_lines() -> list[str]:
    """What Transfer and Update Params report of each Fluid Flow volume the
    encode just sent."""
    from ...core import force_field as ff

    return [ff.volume_report_line(entry) for entry in ff.volume_report()]


def _press_staged(op, name: str, reply, action: str = "", drift_texts=None,
                  at_once: dict | None = None, pressed: str = "EXEC_DEFAULT",
                  **staged):
    """Press a staged operator (Transfer, Run, Update Params, Resume, Fetch
    All) and return the tool's reply, or a ``Deferred`` of it.

    The stages encode the scene. Where Blender's event loop turns between the
    calls (``deferred.allowed``), they run as the panel's do, a slice per
    tick, with *staged* passed to the operator, and the reply waits for them.
    *pressed* is the operator context of that press: Fetch All is staged by
    its button's own ``invoke``.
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

    def press(how="EXEC_DEFAULT", **kwargs) -> set:
        try:
            return op(how, **kwargs)
        except RuntimeError as exc:
            # Without *action* the decorator words it, a poll's refusal as
            # its reason alone.
            if not action:
                raise
            raise MCPError(refused(str(exc))) from None

    if not deferred.allowed():
        # An ERROR report raised above. A CANCELLED without one is refused
        # too, or the reply would claim a run that never started.
        if "CANCELLED" in press(**(at_once or {})):
            raise MCPError(refused("the operation was canceled without saying why"))
        return reply()

    def failed(level, text, own) -> dict:
        if own:
            message = str(text)
        else:
            if level == "ERROR":
                text = f"Error: {text}\n"
            message = refused(text)
        return {"status": "error", "message": message}

    def press_from_window() -> set:
        # The pump runs from a timer, whose context names no window.
        window = bpy.context.window or bpy.context.window_manager.windows[0]
        with bpy.context.temp_override(window=window):
            return press(pressed, **staged)

    return deferred.press_staged(
        press_from_window, reply, failed, english_text, drift_texts)


# [feature] tool:check_start_pose
@mcp_handler
def check_start_pose():
    """Check the start pose for what Transfer would refuse, in Blender.

    Needs no connection and changes nothing. The timeline must be on the start
    frame (set_current_frame). It reports, per pair of objects,
    the triangles that cross. It also reports those closer than their two
    Contact Offsets. Per shell cut from a flat pattern, it reports the
    triangles with an edge under 0.5x or over 2x its pattern length. Per shell, it reports the triangles past the Strain Limit
    against its Rest Shape. `squeezed` lists each patch of cloth starting under 95% of its pattern size, with `object`, `place` and `to_percent`. It is a note, as a gather is meant, and leaves `clean` true. `refused` names what Transfer would refuse of the welds. That is cloth with an animated rest shape. It is also a seam whose stitches start too far apart, with `stitches` and `vertices`. `blocked` lists stitches that cannot close, per `source`, `target` and barring `by`, with `stitches` and `vertices`. `by` is one of their own two pieces, or is held still. `in_the_way` lists the same past a free third piece. It can move aside, so it leaves the report clean. `loose` names shells sewn to nothing while others of their group are sewn: a note. Welded vertices, collision meshes and intersection
    allowances are treated as the build treats them. Rigid (PDRD) bodies are
    checked as shells are. Rod groups are checked too: a segment through a
    triangle crosses. Segments and triangles inside their two Contact Offsets
    are too close. So is a segment no longer than its rod's offset, listed
    against the rod itself. A rod's numbers are its segments. `clean` needs nothing found
    and everything tested. `not_checked` names what was not tested, such as
    sand. It
    also names maps and invisible colliders. A Solid is tested in full with
    the TetGen tetrahedralizer, a closed mesh and no pin. With fTetWild each
    build makes a new surface, so it is named, and `remeshed_solids` lists it.
    `not_checked_names` lists the objects. `notes` faults nothing. `slides` names the top edge of each garment
    that would slide down the body, and how far; hold_edge holds it. It is no
    fault, and Transfer takes it. `moves_early` names each body that starts to
    move, and when, before the frames of Sew First are over. It reads
    keyframes, captures and operations, not drivers. Triangle numbers are Blender loop
    triangles. Also refused during a deformation capture, bake, Render
    Animation, Transfer encode, Resolve Intersections run, or pending Run.
    """
    from ...core import sew_first, start_check
    from ...mesh_ops import hold_ops
    from ...mesh_ops.snap_ops import snap_refusal

    refusal = snap_refusal()
    if refusal:
        raise MCPError(refusal)
    # The panel's operator, which runs in slices where the event loop turns.
    start_check.last_error = None
    slides = []

    def lay():
        # What slides, sliced with the check: it lays a tape round the body.
        # Ahead of the check, so that a cancel here leaves no marks.
        try:
            found = yield from hold_ops.sliding_steps(bpy.context.scene)
        except Exception as exc:
            start_check.last_error = exc
            raise
        slides.extend(
            {"runs": [{"object": name, "vertices": run} for name, run in item["runs"]], "meters": round(item["slides"], 4)}
            for item in found)

    try:
        yield Press(bpy.ops.solver.check_start_pose, before=lay)
    except Exception:
        error, start_check.last_error = start_check.last_error, None
        if error is None:
            raise
        if isinstance(error, ValueError):
            raise MCPError(str(error)) from error
        raise error
    try:
        early = sew_first.moves_early(bpy.context.scene)
    except ValueError as exc:
        raise MCPError(str(exc)) from exc
    return {**start_check.last_report, "slides": slides, "moves_early": early}


# [feature] tool:transfer_data
@simulation_handler
def transfer_data():
    """Transfer data to the solver.

    Encodes and uploads the scene's geometry and parameters, force fields
    included. Moving or animated fields, and every Fluid Flow, are sampled at
    every solve frame. The encode steps the timeline for this, and every Fluid
    Flow volume is sent (get_force_field_settings bounds its size).

    Encoding finishes before this returns, with Blender's interface still
    running. Editing, saving, undoing or regrouping the scene meanwhile,
    pressing Cancel or calling abort_operation refuses the call with nothing
    sent. Cancelling this call then also stops it with nothing sent. The same
    holds for run_simulation, update_params and the resume tools.

    Refused with the reason when the scene does not encode or the upload cannot
    start. Also refused during a bake, deformation capture or Resolve
    Intersections run (get_modal_job_status). Also refused while Render
    Animation steps the frame (get_render_animation_status), or with no
    dynamics to simulate, as the Solver panel says.

    `warnings` names rod and sand groups the wind does not move, and inflated
    sewn pieces whose normals disagree across a seam.

    Upload and build continue after return. Poll get_remote_status; `error` and
    `violations` there report a server refusal. `fluid_volumes` gives the size
    of each Fluid Flow volume sent.
    """
    from ...ui.solver import SOLVER_OT_Transfer

    _refuse_scene_job("transfer data")
    _require_operator_poll(SOLVER_OT_Transfer, "transfer data", _no_dynamics_line())
    return _press_staged(
        bpy.ops.solver.transfer, "transfer_data",
        lambda: {
            "message": "Data transfer initiated",
            "current_status": com.info.status.value,
            "fluid_volumes": _fluid_volume_lines(),
            "warnings": _wind_warnings(),
        },
        action="transfer data", at_once={"at_once": True})


# [feature] tool:run_simulation
@simulation_handler
def run_simulation(passes: int = 1, max_increase: float | None = None):
    """Start simulation.

    Refused while the scene holds a solved animation (clear_local_animation
    removes it). Refused when geometry or parameters changed since the last
    transfer. Refused during Render Animation (get_render_animation_status), a
    deformation capture, bake or Resolve Intersections run
    (get_modal_job_status).

    The run continues after return. Poll get_remote_status; `start_refusal` and
    `error` report a start the server refused. `warnings` holds the status bar
    line when mesh topology changed since the last transfer, else it is empty.
    It does not stop the run.

    With `passes` above 1 it simulates that often. Each pass transfers, runs and
    fetches by itself, and before the next one every shell gets more triangles
    where the run could not follow it. It starts from the original meshes, and
    clears the animation on refined ones. The last animation stays fetched.
    Poll `passes` in get_remote_status until its `state` leaves RUNNING.
    terminate_simulation or abort_operation ends all the passes. A refined mesh
    is temporary until a bake; restore_original_meshes goes back.

    Args:
        passes: How many times to simulate, from 1 to 10.
        max_increase: How many times the triangles of the original shells the
            last pass may have, all of them together. 2 is twice. 3 when
            omitted. Refused with passes 1, which refines nothing.
    """
    from ...nodes import passes as chain
    from ...ui.solver import SOLVER_OT_Run, local_animation_blocks_run

    if passes == 1 and max_increase is not None:
        raise MCPError(f"Cannot start simulation: max_increase {max_increase} is read only with "
                       "passes above 1; one pass refines nothing (refine_shells does)")
    if passes != 1:
        try:
            now = chain.start(bpy.context.scene, passes,
                              3.0 if max_increase is None else max_increase)
        except ValueError as exc:
            raise MCPError(f"Cannot start simulation: {exc}") from exc
        return {"message": f"Started {passes} passes", "current_status": com.info.status.value,
                "warnings": _still_air_warnings(), "passes": now}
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
    return _press_staged(
        bpy.ops.solver.run, "run_simulation",
        lambda: {
            "message": "Simulation started",
            "current_status": com.info.status.value,
            "warnings": _topology_warnings() + _wind_warnings(),
        },
        action="start simulation", at_once={"at_once": True})


# [feature] tool:resume_simulation
@simulation_handler
def resume_simulation():
    """Continue the run on the server from its latest saved checkpoint.

    Refused when no checkpoint is saved, or geometry or parameters changed
    since the last transfer. resume_simulation_from picks an earlier
    checkpoint; list_checkpoint_frames lists them. Refused during Render
    Animation, a deformation capture, bake or Resolve Intersections run. Also
    refused while frames of the last run or a fetch are being applied
    (get_fetch_status `frames_arriving`).

    `warnings` holds the status bar line when mesh topology changed since the
    last transfer. It also holds a line when the checkpoint is the last frame:
    no frame is left to simulate. Neither stops the run; else it is empty.
    """
    from ...ui.solver import SOLVER_OT_Resume

    _refuse_frame_delivery("resume simulation")
    _refuse_frames_arriving("resume simulation")
    _require_operator_poll(SOLVER_OT_Resume, "resume simulation",
                           statuses=_RESUMABLE, needs=_NEEDS_CHECKPOINT)
    from ...core.client import communicator
    from ...ui.solver import past_last_frame_warning

    ended = past_last_frame_warning(
        bpy.context, max(communicator.saved_state_frames()))
    return _press_staged(
        bpy.ops.solver.resume, "resume_simulation",
        lambda: {
            "message": "Simulation resumed",
            "current_status": com.info.status.value,
            "warnings": _topology_warnings() + _wind_warnings() + ([ended] if ended else []),
        },
        staged=True)


# [feature] tool:terminate_simulation
@simulation_handler
def terminate_simulation():
    """Force terminate simulation.

    Accepted while a run is simulating. Also accepted after the server refused
    a build because an ended run's solver still holds the session
    (`exiting_refusal` in get_remote_status). Refused otherwise, and while the
    server is not running. abort_operation cancels a Transfer or build. It also
    ends the passes of run_simulation.

    Returns once the request is sent. Poll get_remote_status until the run
    stops simulating; if it did not end, read `error` there.
    """
    from ...nodes import passes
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
    stopped = passes.abandon()
    if not SOLVER_OT_Terminate.poll(bpy.context):
        if stopped:
            return {"message": "Stopped the passes between two runs", "current_status": com.info.status.value}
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


# [feature] tool:kill_other_solvers
@simulation_handler
def kill_other_solvers():
    """Stop the solvers on the server that are not this project's.

    A run left by an earlier session, or a solver started outside the server,
    blocks this project's runs. get_remote_status counts them as
    `other_solvers`. This project's own run is never ended.

    Returns once the request is sent. Poll get_remote_status until
    `other_solvers` is 0; `error` there reports any not ended.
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


# [feature] tool:save_and_quit_simulation
@simulation_handler
def save_and_quit_simulation():
    """Save and quit simulation gracefully.

    Refused unless a run is simulating on the connected server, and while
    another operation is in flight. Returns once the request is sent. Poll
    get_remote_status until the run ends; list_checkpoint_frames then lists the
    saved state. It ends the passes of run_simulation too.
    """
    from ...nodes import passes
    from ...ui.solver_control_ops import SOLVER_OT_SaveAndQuit

    _require_operator_poll(
        SOLVER_OT_SaveAndQuit, "save and quit", run_ok=True,
        needs=[(_run_is_simulating,
                "no run of this project is simulating on the server "
                "(`current_status` in get_remote_status)")])
    passes.abandon()
    services.save_and_quit()
    return {
        "message": "Save and quit initiated",
        "current_status": com.info.status.value,
    }


# [feature] tool:update_params
@simulation_handler
def update_params():
    """Update the parameters of the solver.

    Re-encodes and uploads the parameters, force fields included. A Fluid Flow
    volume is sent again, and re-read at every solve frame when its source
    changed. `fluid_volumes` gives the size of each one sent. `warnings` names
    rod and sand groups the wind does not move.

    Refused during a bake, deformation capture or Resolve Intersections run
    (get_modal_job_status), or while Render Animation steps the frame
    (get_render_animation_status). Returns once the upload starts. Poll
    get_remote_status until sending ends; `error` there reports a server
    refusal.
    """
    from ...ui.solver import SOLVER_OT_UpdateParams

    _refuse_scene_job("update parameters")
    _require_operator_poll(SOLVER_OT_UpdateParams, "update parameters",
                           _no_dynamics_line(), statuses=_UPLOADED)
    return _press_staged(
        bpy.ops.solver.update_params, "update_params",
        lambda: {
            "message": "Parameter update initiated",
            "current_status": com.info.status.value,
            "fluid_volumes": _fluid_volume_lines(),
            "warnings": _wind_warnings(),
        },
        staged=True)


# [feature] tool:delete_remote_data
@simulation_handler
def delete_remote_data():
    """Delete data on the remote server.

    Refused when the scene's project name differs from the connection's
    project. Returns once the request is sent. Poll get_remote_status until
    `current_status` is "Waiting for Data" (no data held); otherwise read
    `error` there.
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


# [feature] tool:fetch_animation
@simulation_handler
def fetch_animation():
    """Fetch the simulated frames from the server onto the objects.

    The Fetch All Animation button. Returns once the fetch starts. When it
    finishes, the playhead goes to the scene's Start and playback starts.
    Start is left as it is. A shorter End is raised to the last fetched frame.
    End is never lowered.
    get_fetch_status reports the outcome (`last_fetch`) and fetched frames.

    Refused when the scene's project name differs from the connection's
    project. Refused during Render Animation (get_render_animation_status), a
    deformation capture, bake or Resolve Intersections run
    (get_modal_job_status). Also refused while frames of an earlier fetch or a
    run are being applied. With Starting Frame above 1, refused when an object
    the frames go to has an action linked from another .blend. A run's live
    frames are refused too, reported in `last_fetch`.

    `warnings` holds the status bar line when mesh topology changed since the
    last transfer, else it is empty. It does not stop the fetch.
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
    return _press_staged(
        bpy.ops.solver.fetch_remote_data, "fetch_animation",
        lambda: {
            "message": "Animation fetch initiated",
            "current_status": com.info.status.value,
            "warnings": _topology_warnings(),
        },
        pressed="INVOKE_DEFAULT")


# [feature] tool:clear_local_animation
@mcp_handler
def clear_local_animation():
    """Clear the solved animation from Blender, as Clear Local Animation does.

    Deletes the record of fetched frames and each active group object's solver
    cache (ContactSolverCache modifier and PC2 file). The timeline returns to
    the starting frame. Keyframes, shape keys and captured deformations stay.
    An object also held by another scene's group (Linked Copy) keeps its cache.

    Refused during a bake, capture, encode, Render Animation or Resolve
    Intersections run (get_modal_job_status names it). Also refused during a
    fetch or simulation.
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


# [feature] tool:list_checkpoint_frames
@mcp_handler
def list_checkpoint_frames():
    """List resumable checkpoint frames saved on the server.

    Returns Blender frames from the latest solver status. A checkpoint set at
    frame F through set_save_checkpoint_frames is listed as F, whatever the
    starting frame. Empty until one is saved (Save Checkpoints, Auto Save or
    Save State on Finish). resume_simulation continues from the latest.
    """
    from ...models.groups import get_addon_data
    from ...ui.solver import saved_checkpoint_frames

    frames = saved_checkpoint_frames(
        get_addon_data(bpy.context.scene).state, com.saved_state_frames())
    return {"checkpoint_frames": frames, "count": len(frames)}


# [feature] tool:resume_simulation_from
@mcp_handler
def resume_simulation_from(frame: int):
    """Resume the simulation from a specific saved checkpoint frame.

    Continues the server's run without re-uploading or rebuilding. Frames
    before the checkpoint are kept, the rest overwritten.

    Refused if geometry changed (use transfer_data and run_simulation) or
    parameters changed (use update_params first). Refused during Render
    Animation, a deformation capture, bake or Resolve Intersections run. Also
    refused while frames of the last run or a fetch are being applied
    (get_fetch_status `frames_arriving`).

    list_checkpoint_frames lists the frames; resume_simulation uses the latest.
    `warnings` holds the status bar line when mesh topology changed since the
    last transfer. It also holds a line when the checkpoint is the last frame:
    no frame is left to simulate. Neither stops the run; else it is empty.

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
        past_last_frame_warning,
        saved_checkpoint_frames,
    )
    from ...core.encoder import resolve_start_frame
    from ...ui.state import blender_frame_to_checkpoint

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
    state = get_addon_data(context.scene).state
    ended = past_last_frame_warning(
        context, blender_frame_to_checkpoint(target, resolve_start_frame(state)))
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
            "warnings": _topology_warnings() + _wind_warnings() + ([ended] if ended else []),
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
    result["shorter_caches_hold_final_pose"] = done["shorter_caches_hold_final_pose"]
    if done["shorter_caches_hold_final_pose"]:
        result["message"] += (
            ". Shorter caches hold their final pose past their length"
        )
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


# [feature] tool:export_usd
@mcp_handler
def export_usd(filepath: str):
    """Export the simulated mesh sequence as a USD cache.

    A lighter alternative to baking shape keys: per-frame deformation from the
    solver cache, playable in other DCC tools. Every frame must be fetched
    first: call fetch_animation and wait for it to finish. Rod and curve
    objects are not carried. A mesh whose cache does not fit it or cannot be
    read refuses the export, as does a mesh in a collection with selection
    disabled.

    The reply lists:

    - `exported`: the objects written.
    - `frame_start`, `frame_end`: the frames written.
    - `hidden_not_exported`: objects whose collection is disabled in the
      viewport. Object hide flags are lifted for the export; collection ones
      cannot be.
    - `no_cache_not_exported`: meshes with a solver cache modifier whose cache
      file is missing or holds no frame.
    - `excluded_curves`: rod and curve objects left out.
    - `shorter_caches_hold_final_pose`: true when the caches differ in length.

    Args:
        filepath: Destination ending in .usdc (crate), .usda (ASCII), .usd or
            .usdz (package); the suffix picks the flavor and is never rewritten.
            A leading "//" (blend-relative) or "~" is resolved; other relative
            paths are refused. The parent directory must exist. An existing file
            is replaced only by a whole export; a failed one leaves it unchanged.
            A read-only file or a folder there is refused.
    """
    with hearing() as said:
        result = _export_sim_cache(
            bpy.ops.solver.export_usd, filepath, "USD",
            (".usdc", ".usda", ".usd", ".usdz"),
        )
    for warning in said.of("WARNING"):
        result["message"] += f". {warning}"
    return result


# [feature] tool:export_alembic
@mcp_handler
def export_alembic(filepath: str):
    """Export the simulated mesh sequence as an Alembic (ABC) cache.

    A lighter alternative to baking shape keys: per-frame deformation from the
    solver cache, playable in other DCC tools. Every frame must be fetched
    first: call fetch_animation and wait for it to finish. Rod and curve
    objects are not carried. A mesh whose cache does not fit it or cannot be
    read refuses the export, as does a mesh in a collection with selection
    disabled.

    The reply lists:

    - `exported`: the objects written.
    - `frame_start`, `frame_end`: the frames written.
    - `hidden_not_exported`: objects whose collection is disabled in the
      viewport. Object hide flags are lifted for the export; collection ones
      cannot be.
    - `no_cache_not_exported`: meshes with a solver cache modifier whose cache
      file is missing or holds no frame.
    - `excluded_curves`: rod and curve objects left out.
    - `shorter_caches_hold_final_pose`: true when the caches differ in length.

    Args:
        filepath: Destination .abc path. A leading "//" (blend-relative) or "~"
            is resolved; other relative paths are refused. The parent directory
            must exist. An existing file is replaced only by a whole export; a
            failed one leaves it unchanged. A read-only file or a folder there is
            refused.
    """
    with hearing() as said:
        result = _export_sim_cache(
            bpy.ops.solver.export_alembic, filepath, "Alembic", (".abc",))
    for warning in said.of("WARNING"):
        result["message"] += f". {warning}"
    return result


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_fetch_status
@mcp_handler
def get_fetch_status():
    """Report which simulated frames have been fetched back into Blender.

    fetch_animation returns once the fetch starts, so use this to follow it.

    - `export_ready`: true when the export tools would run.
    - `export_blocked_reason`: why they would not, else null.
    - `fetched_frames`: Blender frames now local. For saved remote states use
      list_checkpoint_frames, for the run get_remote_status, for bakes and
      captures get_modal_job_status.
    - `expected_frame_count`: the scene's Frame Count. The starting frame is
      never fetched, so a complete fetch lists `expected_frame_count - 1`
      frames.
    - `last_fetch`: the latest Fetch All's ending, or a refusal of a run's live
      frames. It has `level` (INFO or ERROR) and `message`. An ERROR (failed, aborted, lost
      connection) means frames are missing. Null while one runs, before any on
      this file, and after a new connection.
    - `frames_arriving`: true while frames of a Fetch All or run are being
      applied. A run's last frames arrive after get_remote_status leaves
      Simulation Running. `fetched_frames` can still grow, and cache-writing
      tools are refused.
    - `unfetched_count`: the panel's "frames unfetched" count. It is 0 on a
      scene of another project than the connection's. It is 0 during a run,
      and while not connected, where the run's length is unknown: compare
      `fetched_count` with `expected_frame_count` there.
    - `modifiers_bake_removes`: per object, the modifiers above its simulation
      cache that baking deletes. Check it before a bake.
    - `unexportable_curves`: rod and curve objects export_usd and
      export_alembic omit; bake_all_animation carries them.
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
    # frame, as the Fetch button raises the timeline end from the same record.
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
    """State of the panel's background Resolve run, of either button.

    It counts passes over the overlaps, not frames, so the frame counters
    stay null and ``status_line`` says where it is.
    """
    from ...mesh_ops.intersection_ops import get_busy, rigid_run

    busy, rigid = get_busy(), rigid_run()
    if busy is None and rigid is not None:
        percent = int(100 * max(0.0, min(1.0, rigid["job"].progress)))
        return {
            "job": _RESOLVE_JOB,
            "running": True,
            "abort_requested": rigid["cancel"],
            "abort_tool": "abort_resolve_intersections",
            "frames_done": None,
            "frames_total": None,
            "item_count": None,
            "status_line": f"{rigid['job'].label}: {percent}%",
        }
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


# [feature] tool:abort_bake
@mcp_handler
def abort_bake():
    """Stop a running keyframe bake and undo what it has written so far.

    Raises the abort flag of the job started by bake_group_animation or
    bake_all_animation. On its next timer tick it removes the shape keys and
    F-curves it added. It puts back curve keys it wrote over. It restores curve
    handle types. PC2 caches,
    ContactSolverCache modifiers and group membership are as before the bake.

    bake_group_single_frame and bake_all_single_frame start no such job.
    They finish before returning.

    Refused when no bake is running, while an abort is already pending, and
    once all frames are keyed and caches are being removed. Poll
    get_modal_job_status until the bake reports running false.

    abort_operation instead stops an operation on the solver server.
    """
    from ...ui.dynamics.bake_ops import is_bake_finalizing

    if is_bake_finalizing():
        raise MCPError(
            "The bake has keyed every frame and is removing the solver caches, "
            "so it can no longer be aborted. Call get_modal_job_status until it "
            "reports running false."
        )
    return _request_abort(_bake_job_state(), bpy.ops.solver.bake_abort, "bake")


# [feature] tool:abort_static_deformation_capture
@mcp_handler
def abort_static_deformation_capture():
    """Stop a running STATIC collider deformation capture.

    Raises the abort flag of the job started by capture_static_deformation or
    recapture_all_deformations. On its next timer tick it restores the starting
    frame and re-enables the suspended ContactSolverCache modifiers.

    An object's result is written only when all its frames are sampled. Partial
    samples are discarded, and each object keeps its previous cache (see
    get_static_deformation_status).

    In recapture_all_deformations, this cancels the whole run: the queued pin
    phase never starts, and pins keep their captures. Use
    capture_pin_deformation, or recapture_all_deformations again.

    Refused when no static capture is running or an abort is already pending.
    Poll get_modal_job_status until it reports running false.
    """
    return _request_abort(
        _static_capture_job_state(),
        bpy.ops.solver.capture_abort,
        "STATIC deformation capture",
    )


# [feature] tool:abort_pin_deformation_capture
@mcp_handler
def abort_pin_deformation_capture():
    """Stop a running pin deformation capture.

    Raises the abort flag of the job started by capture_pin_deformation or
    recapture_all_deformations. On its next timer tick it restores the starting
    frame and re-enables the suspended ContactSolverCache modifiers.

    A pin's result is written only when all its frames are sampled. Partial
    samples are discarded, and each pin keeps its previous capture (see
    get_pin_deformation_status).

    In recapture_all_deformations, the pin captures come last: static captures
    already taken are kept, and last_outcomes says so.

    Refused when no pin capture is running or an abort is already pending. Poll
    get_modal_job_status until it reports running false.
    """
    return _request_abort(
        _pin_capture_job_state(),
        bpy.ops.solver.pin_capture_abort,
        "pin deformation capture",
    )


# [feature] tool:abort_resolve_intersections
@mcp_handler
def abort_resolve_intersections():
    """Stop the Resolve run started from the panel, by either button.

    The panel's Abort button for Resolve All Intersections: a run stopped
    during setup leaves the shells unchanged; later, they keep the state
    reached. A Resolve Intersections run is stopped as Esc stops it. The
    resolve_all_intersections and resolve_intersections tools finish before
    returning, so they cannot be aborted.

    Refused when no panel run is going or an abort is already pending. Poll
    get_modal_job_status until the job reports running false.
    """
    from ...mesh_ops.intersection_ops import get_busy, rigid_run

    rigid = rigid_run()
    operator, label = (bpy.ops.object.resolve_all_intersections_abort,
                       "Resolve All Intersections run")
    if rigid is not None and get_busy() is None:
        def operator(_context):
            rigid["cancel"] = True
            return {"FINISHED"}

        label = "Resolve Intersections run"
    return _request_abort(_resolve_job_state(), operator, label)


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_modal_job_status
@mcp_handler
def get_modal_job_status():
    """Report which long-running bake, capture or resolve job is running now.

    Covers the four timer jobs inside Blender. ``running_jobs`` names those
    running and ``any_running`` is true if any. ``jobs`` has one entry per job:

    - ``bake`` is started by bake_group_animation or bake_all_animation and
      stopped by abort_bake.
    - ``static_deformation_capture`` is started by capture_static_deformation or
      recapture_all_deformations and stopped by abort_static_deformation_capture.
    - ``pin_deformation_capture`` is started by capture_pin_deformation or
      recapture_all_deformations and stopped by abort_pin_deformation_capture.
    - ``resolve_intersections``: the panel's run; stopped by
      abort_resolve_intersections. Frame counters are always null. Its
      outcome says why a press was refused;
      get_resolve_intersections_report reads what a run did.

    bake_group_single_frame and bake_all_single_frame start none of the three.
    They finish before returning.

    ``abort_requested`` is true while a job is unwinding, after an abort tool
    or an internal failure (a capture's unsampleable frame). ``frames_done``,
    ``frames_total``, ``item_count`` (objects; pins for pin capture) and
    ``status_line`` are null when not running.

    ``last_outcomes`` maps job name to how the latest job ended. The jobs are
    bake, capture, Re-capture All, Fetch All (``fetch_animation``),
    ``start_from_frame`` and both
    Resolve Intersections buttons. Each has ``level`` (INFO, WARNING or ERROR)
    and message. get_fetch_status `last_fetch` shows Fetch All's. Restarting one
    drops its entry, loading a file drops that file's, and a new connection
    drops Fetch All's. A job canceled by Blender (file load) is an ERROR saying
    so.

    An add-on reload or disable ends every running job as an ERROR "Cut short
    by an add-on reload or disable". Outcomes survive the reload. No outcome
    and not running means never started on this file.

    A job belongs to the scene active when it started. Activating another scene
    stops a capture (ERROR naming the change; its scene returns to its frame).
    A bake continues on its own scene.

    For fetched frames and export readiness use get_fetch_status; for the
    server run use get_remote_status.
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


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_cache_status
@mcp_handler
def get_cache_status():
    """Report the local solver caches the Solver panel warns about.

    - `missing_pc2_paths`: cache files of active group objects that are not on
      disk, as after renaming or copying the .blend without its data folder.
    - `migration`: the move migrate_pc2_cache would make, when all such objects
      point into one data/<old>/ folder of the file's previous name; else null.
    - `stale_caches`: objects in no group of any scene that carry a
      ContactSolverCache modifier, as after duplication.
      It also lists curves that still play a solve after Delete Group.
      remove_stale_caches removes them.
    """
    from ...core.pc2 import find_orphan_solver_caches
    from ...ui.solver import _find_missing_pc2_paths

    context = bpy.context
    return {
        "missing_pc2_paths": list(_find_missing_pc2_paths(context)),
        "migration": _pc2_migration(context),
        "stale_caches": [obj.name for obj in find_orphan_solver_caches()],
    }


# [feature] tool:remove_stale_caches
@mcp_handler
def remove_stale_caches():
    """Remove the ContactSolverCache modifiers left on objects in no group of
    any scene, and the playback of curves whose group was deleted.

    The Remove Stale Cache button, for copies of simulated objects. Modifiers
    go; PC2 files stay, since a copy usually points at the original's cache.
    A curve's own cache file goes with its playback.
    get_cache_status lists them first. With none, `removed` is empty. Refused
    while Render Animation runs (get_render_animation_status).
    """
    from ...core.pc2 import find_orphan_solver_caches
    from ...ui.dynamics.group_ops import group_removal_refusal

    refusal = group_removal_refusal()
    if refusal:
        raise MCPError(f"Cannot remove stale caches: {refusal}")
    before = [obj.name for obj in find_orphan_solver_caches()]
    if not before:
        return {"message": "No stale caches to remove", "removed": []}
    try:
        bpy.ops.solver.remove_stale_caches()
    except Exception:
        # Earlier objects' caches are removed before the one that raised.
        if {obj.name for obj in find_orphan_solver_caches()} != set(before):
            from ..undo_steps import mark_written
            mark_written()
        raise
    left = {obj.name for obj in find_orphan_solver_caches()}
    removed = [name for name in before if name not in left]
    if left:
        if removed:
            # What was removed stays, so the call leaves the step that takes it back.
            from ..undo_steps import mark_written
            mark_written()
        raise MCPError(
            f"Removed the stale cache from {len(removed)} object(s), but "
            f"{', '.join(sorted(left))} still carry one"
        )
    return {
        "message": f"Removed the stale cache from {len(removed)} object(s)",
        "removed": removed,
    }


# [feature] tool:migrate_pc2_cache
@mcp_handler
def migrate_pc2_cache(keep_copy: bool = True):
    """Move the cache folder of a renamed .blend under its new name.

    The Migrate PC2 Cache button: copies (or moves) data/<old name>/ to
    data/<new name>/ and rewrites every ContactSolverCache modifier path.
    `notes` holds the status bar line, which counts the paths.

    Refused when get_cache_status reports no `migration`. Refused when the new
    folder holds anything besides captured deformations. Those are this file's
    own and stay. On case-insensitive file systems (Windows, macOS), a
    case-only rename renames in place, so keep_copy is refused. Also refused during a bake,
    capture, Transfer encode, Render Animation or Resolve run. Refused too
    while a fetch, a simulation or its start writes frames.

    Args:
        keep_copy: Keep data/<old name>/ as a backup and copy it; false
            renames it instead.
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
        with hearing() as said:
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
        "notes": said.of("INFO"),
    }
