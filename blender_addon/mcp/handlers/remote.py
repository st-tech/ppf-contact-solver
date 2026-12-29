# License: GPL-3.0-or-later
"""Remote management handlers (scene parameters, install, abort)."""

from typing import Optional

import bpy  # pyright: ignore

from ...core import services
from ...core.animation import sync_scene_timeline_to_sim
from ...core.client import communicator as com
from ...core.utils import find_invalid_name_char
from ...core.encoder import (
    resolve_fps, resolve_gravity_3d, resolve_start_frame, resolve_world_scaling,
)
from ...models.groups import get_addon_data
from ..decorators import (
    MCPError,
    ValidationError,
    integer_argument,
    mcp_handler,
    remote_handler,
)

# (field, switch, the value of the switch at which the panel offers the field,
# what the panel shows instead)
_SWITCHED_SCENE_FIELDS = (
    ("frame_start", "use_scene_frame_start", False, "the scene's start frame"),
    ("frame_rate", "use_scene_fps", False, "the scene's frame rate"),
    ("gravity_3d", "use_scene_gravity", False, "the scene's gravity"),
    ("air_density", "real_air", False, "the density of Real Air"),
    ("air_friction", "real_air", False, "the Air Friction of Real Air"),
    ("real_air_density", "real_air", True, "Air Drag"),
    ("real_air_drag", "real_air", True, "Air Drag"),
    ("real_air_low_speed", "real_air", True, "Air Drag"),
    ("real_air_friction", "real_air", True, "the Air Friction of Air Drag"),
    ("world_scaling", "use_scene_unit_scale", False, "the scene's Unit Scale"),
    ("auto_save_interval", "auto_save", True, "a greyed field"),
    ("keep_states", "auto_save", True, "a greyed field"),
)


def _refuse_frames_past_the_timeline(
    scene, state, frame_count, frame_start, use_scene_frame_start
) -> None:
    """Refuse a frame range whose last frame Blender's timeline cannot hold.

    The timeline follows the simulation by setting the scene's end frame to
    the last simulated frame, and Blender stores the nearest frame it has for
    one past its last, so the solve would run on frames the timeline does not
    show while the settings looked accepted. Judged on the range the call
    results in.
    """
    if frame_count is None and frame_start is None and use_scene_frame_start is None:
        return
    taken = state.use_scene_frame_start if use_scene_frame_start is None \
        else use_scene_frame_start
    start = scene.frame_start if taken else (
        state.frame_start if frame_start is None else frame_start)
    count = state.frame_count if frame_count is None else frame_count
    from ...core.limits import frame_range_refusal

    refusal = frame_range_refusal(start, count)
    if refusal is not None:
        raise MCPError(refusal + ". Nothing was written.")


def _refuse_greyed_scene_fields(
    scene, state, param_map: dict, has_shell: Optional[bool] = None
) -> None:
    """Refuse a scene parameter the Scene Configuration panel does not take.

    Judged on the state the call results in, so a switch and the field it
    gates can go in one call. The node editor's Check gives *has_shell* for
    the groups its Apply will have made.
    """
    from ...models.groups import iterate_active_object_groups

    def unchanged(field):
        # get_scene_parameters reports a field the panel greys out beside the
        # rest, so a client that writes the report back names every one of
        # them. The value a field holds is not a change to it.
        from ..rna_bindings import stored_equal

        return stored_equal(state, field, param_map[field])

    for field, switch, offered_at, shown in _SWITCHED_SCENE_FIELDS:
        if param_map.get(field) is None or unchanged(field):
            continue
        value = param_map.get(switch)
        if value is None:
            value = getattr(state, switch)
        if bool(value) != offered_at:
            argument = "gravity" if field == "gravity_3d" else field
            raise MCPError(
                f"{argument} cannot be set while {switch} is "
                f"{'off' if offered_at else 'on'}: the panel shows {shown}. "
                f"Pass {switch} {str(offered_at).lower()}, which the same call "
                "may. Nothing was written."
            )
    precond = param_map.get("precond") or state.precond
    if (
        param_map.get("schwarz_levels") is not None
        and not unchanged("schwarz_levels")
        and precond != "SCHWARZ"
    ):
        raise MCPError(
            "schwarz_levels cannot be set while precond is not SCHWARZ: the "
            "panel draws no level count. Pass precond SCHWARZ, which the same "
            "call may. Nothing was written."
        )
    if has_shell is None:
        has_shell = any(
            group.object_type == "SHELL"
            for group in iterate_active_object_groups(scene)
        )
    for field in ("inactive_momentum_frames", "sew_first_frames"):
        if param_map.get(field) is not None and not unchanged(field) and not has_shell:
            raise MCPError(
                f"{field} is greyed out while no group is a "
                "SHELL, and the solve ignores it. Create a SHELL group first. "
                "Nothing was written."
            )
    name = param_map.get("project_name")
    if name is not None and name != state.project_name:
        from ...ui.main_panel import _project_name_editable

        if not _project_name_editable():
            raise MCPError(
                "project_name is greyed out while a connection, a server "
                "command, a transfer or a run is in progress. Wait for it to "
                "finish. Nothing was written."
            )


# [feature] tool:abort_operation
@remote_handler
def abort_operation():
    """Abort the current in-progress operation.

    Accepted for a transfer, fetch or build in flight. Also accepted for scene
    encoding (Transfer, Update Params, Run or Resume), which stops with nothing
    sent. It ends the passes of run_simulation too. It does not wait for your own unanswered transfer_data,
    run_simulation, update_params or resume call: it cancels that encode.

    Refused otherwise, including commands or status queries in flight and
    aborts already pending. It does not stop a simulation: use
    terminate_simulation or save_and_quit_simulation.
    """
    from ...nodes import passes
    from ...ui.connection_ops import REMOTE_OT_Abort, work_in_flight
    from ...ui.solver import SOLVER_OT_EncodeCancel

    if SOLVER_OT_EncodeCancel.poll(bpy.context):
        if bpy.ops.solver.encode_cancel() != {"FINISHED"}:
            raise MCPError("The scene's preparation could not be cancelled")
        return "Cancel of the scene's preparation requested; nothing is sent"
    if not REMOTE_OT_Abort.poll(bpy.context):
        raise MCPError(
            "Nothing in progress to abort: no transfer, fetch, build or scene "
            "preparation is in flight (terminate_simulation ends a running "
            f"simulation; status={com.info.status.value})"
        )
    if passes.abandon() and not work_in_flight():
        return "Stopped the passes"
    services.abort()
    return "Operation abort initiated"


# [feature] tool:install_paramiko
@remote_handler
def install_paramiko():
    """Install the Paramiko library.

    Refused when already installed, or while another install runs
    (get_install_status).
    """
    from ...core.module import get_installing_status, module_exists

    if get_installing_status() is not False:
        raise MCPError("Cannot install Paramiko: another installation in progress")
    if module_exists(["paramiko"]):
        raise MCPError("Paramiko is already installed")
    # Use bpy.ops for the modal timer loop
    bpy.ops.ssh.install_paramiko()
    return "Paramiko installation initiated"


# [feature] tool:install_docker
@remote_handler
def install_docker():
    """Install the Docker library.

    Refused when already installed, or while another install runs
    (get_install_status).
    """
    from ...core.module import get_installing_status, module_exists

    if get_installing_status() is not False:
        raise MCPError("Cannot install Docker-Py: another installation in progress")
    if module_exists(["docker"]):
        raise MCPError("Docker-Py is already installed")
    # Use bpy.ops for the modal timer loop
    bpy.ops.ssh.install_docker()
    return "Docker-Py installation initiated"


def _parameter_report(state) -> dict:
    """Every argument set_scene_parameters takes, under its own name and in
    its own type, holding what the scene stores now.

    get_scene_parameters reports it whole, and set_scene_parameters reports
    the entries a call wrote, so both read what Blender stored (a float
    property keeps single precision) in the form the call takes back.
    """
    return {
        "step_size": state.step_size,
        "min_newton_steps": state.min_newton_steps,
        "frame_count": state.frame_count,
        "frame_rate": state.frame_rate,
        "gravity": list(state.gravity_3d),
        "wind_direction": list(state.wind_direction),
        "wind_strength": state.wind_strength,
        "air_density": state.air_density,
        "real_air": state.real_air,
        "real_air_density": state.real_air_density,
        "real_air_drag": state.real_air_drag,
        "real_air_low_speed": state.real_air_low_speed,
        "real_air_friction": state.real_air_friction,
        "air_friction": state.air_friction,
        "world_scaling": state.world_scaling,
        "vertex_air_damp": state.vertex_air_damp,
        "fix_xz": state.fix_xz,
        "inactive_momentum_frames": state.inactive_momentum_frames,
        "sew_first_frames": state.sew_first_frames,
        "line_search_max_t": state.line_search_max_t,
        "constraint_ghat": state.constraint_ghat,
        "cg_max_iter": state.cg_max_iter,
        "cg_tol": state.cg_tol,
        "include_face_mass": state.include_face_mass,
        "repeatable": state.repeatable,
        "friction_mode": state.friction_mode,
        "disable_contact": state.disable_contact,
        "auto_save": state.auto_save,
        "auto_save_interval": state.auto_save_interval,
        "save_state_on_finish": state.save_state_on_finish,
        "keep_states": state.keep_states,
        "precond": state.precond,
        "schwarz_levels": int(state.schwarz_levels.split("_")[1]),
        "use_scene_fps": state.use_scene_fps,
        "use_scene_gravity": state.use_scene_gravity,
        "use_scene_unit_scale": state.use_scene_unit_scale,
        "time_scale": state.time_scale,
        "frame_start": state.frame_start,
        "use_scene_frame_start": state.use_scene_frame_start,
        "post_snap_exactly": state.post_snap_exactly,
        "project_name": state.project_name,
        "jupyter_port": state.jupyter_port,
    }


# [feature] tool:set_scene_parameters
@mcp_handler
def set_scene_parameters(
    step_size: Optional[float] = None,
    min_newton_steps: Optional[int] = None,
    frame_count: Optional[int] = None,
    frame_start: Optional[int] = None,
    use_scene_frame_start: Optional[bool] = None,
    frame_rate: Optional[int] = None,
    gravity: Optional[list[float]] = None,
    wind_direction: Optional[list[float]] = None,
    wind_strength: Optional[float] = None,
    air_density: Optional[float] = None,
    real_air: Optional[bool] = None,
    real_air_density: Optional[float] = None,
    real_air_drag: Optional[float] = None,
    real_air_low_speed: Optional[float] = None,
    real_air_friction: Optional[float] = None,
    air_friction: Optional[float] = None,
    world_scaling: Optional[float] = None,
    vertex_air_damp: Optional[float] = None,
    fix_xz: Optional[float] = None,
    inactive_momentum_frames: Optional[int] = None,
    sew_first_frames: Optional[int] = None,
    line_search_max_t: Optional[float] = None,
    constraint_ghat: Optional[float] = None,
    cg_max_iter: Optional[int] = None,
    cg_tol: Optional[float] = None,
    include_face_mass: Optional[bool] = None,
    repeatable: Optional[bool] = None,
    friction_mode: Optional[str] = None,
    disable_contact: Optional[bool] = None,
    auto_save: Optional[bool] = None,
    auto_save_interval: Optional[int] = None,
    save_state_on_finish: Optional[bool] = None,
    keep_states: Optional[int] = None,
    precond: Optional[str] = None,
    schwarz_levels: Optional[int] = None,
    use_scene_fps: Optional[bool] = None,
    use_scene_gravity: Optional[bool] = None,
    use_scene_unit_scale: Optional[bool] = None,
    time_scale: Optional[float] = None,
    post_snap_exactly: Optional[bool] = None,
    project_name: Optional[str] = None,
    jupyter_port: Optional[int] = None,
):
    """Set global scene parameters for physics simulation.

    Only the parameters passed are written. `updated_parameters` reports them
    as the scene now holds them, in get_scene_parameters form. `warnings` holds
    the Project Name line when project_name has a space or special character;
    it is stored, but Connect refuses it.

    Refused:

    - A keyframed setting (list_scene_keyframes).
    - A field the panel greys out or replaces, judged on the resulting state,
      so its switch can go in the same call.
    - A number outside the schema's minimum and maximum; nothing is written.
    - A nonzero wind_strength with zero-length wind_direction, at the current
      frame and, if keyframed, at sampled frames and keys.
    - friction_mode other than "MIN", "MAX" or "MEAN".
    - precond other than "BLOCK_JACOBI", "SCHWARZ" or "MULTIGRID".

    post_snap_exactly and jupyter_port are not sent to the solver.
    post_snap_exactly applies on the next fetch, without a new run.

    Args:
        step_size: Simulation step size (seconds).
        min_newton_steps: Minimum Newton iterations per step. A step whose
            pose has settled may end sooner.
        frame_count: Number of simulation frames, 10 to 1048574. A range ending
            past frame 1048574 (starting frame + frame_count - 1) is refused,
            as is its Transfer.
        frame_start: Blender frame where the simulation starts (time zero),
            0 to 1048574. Refused while use_scene_frame_start is on.
        use_scene_frame_start: Start at the Blender scene's start frame instead
            of frame_start.
        frame_rate: Frame rate for simulation. Refused while use_scene_fps is
            on.
        gravity: Gravity acceleration vector [x, y, z] m/s^2. Refused while
            use_scene_gravity is on.
        wind_direction: Wind direction vector [x, y, z].
        wind_strength: Wind speed magnitude (m/s).
        air_density: Air Drag in the panel, not a density. The drag on a surface facing the flow is 100 x this value x relative speed, in N per m^2, at any step size. About 0.007 is like real air at 1 m/s.
        real_air: Let the air brake with the square of the speed, as real air does. air_density, air_friction and their keyframes then wait unused.
        real_air_density: Density of the air with real_air, in kg/m^3; 1.2 is the air of a room.
        real_air_drag: Drag coefficient with real_air; 1.2 is a flat sheet.
        real_air_low_speed: More drag for slow cloth with real_air, in N per m^2 for each m/s of relative speed. A hem then comes to rest; 0 leaves the square alone.
        real_air_friction: Air friction ratio with real_air, in place of air_friction; 0.03 suits cloth, from experience, with no measured source.
        air_friction: Tangential/normal air friction ratio.
        world_scaling: Uniform scale of the simulated physical size (0.1
            simulates a 15 m mesh at 1.5 m under the same gravity); results are
            scaled back. Must be within [0.001, 1000.0]; 1.0 disables it.
            Positions, contact gaps, velocities and constraint_ghat scale;
            gravity, wind, material parameters and torques do not. Refused while
            use_scene_unit_scale is on.
        vertex_air_damp: Air damping of every vertex: 100 x value x speed, in N, at any step size.
        fix_xz: Height (m) above which lateral motion (XY in Blender, XZ in the
            solver's Y-up frame) is constrained. 0 or greater; 0 disables it.
            Scaled by world_scaling.
        inactive_momentum_frames: Inactive momentum frame count. Refused while
            no group is a SHELL.
        sew_first_frames: Frames in which the seams draw together while the
            cloth keeps still. Gravity, wind and force fields wait until then;
            their keyframes stay. 0 disables it. Refused while no group is a
            SHELL. check_start_pose names a body that moves before the end.
        line_search_max_t: CCD TOI extension factor.
        constraint_ghat: Boundary constraint gap distance.
        cg_max_iter: PCG max iterations.
        cg_tol: PCG relative tolerance.
        include_face_mass: Include shell face mass for solids' surface elements.
        repeatable: Give exactly the same result on every run of the same scene
            on the same machine. Slower on CUDA; Metal and ROCm refuse it.
        friction_mode: How two contacting elements' friction coefficients
            combine: "MIN" (min(a, b), the default), "MAX" (max(a, b)) or "MEAN"
            (0.5 * (a + b)).
        disable_contact: Disable all contact detection.
        auto_save: Enable auto-save.
        auto_save_interval: Auto-save interval (frames). Refused while
            auto_save is off.
        save_state_on_finish: Save a resumable state when the simulation finishes.
        keep_states: Most recent saved states to retain (0 = keep all). Refused
            while auto_save is off.
        precond: PCG preconditioner: "BLOCK_JACOBI" (default), "SCHWARZ" or
            "MULTIGRID" (geometric multigrid; far fewer iterations, faster on
            large cloth and soft bodies, slower on small scenes). Transfer
            refuses "MULTIGRID" with a PDRD group holding an included object.
        schwarz_levels: Additive Schwarz levels, 1 (single-level smoother) or 2
            (two-level coarse correction, default). Refused unless precond is
            "SCHWARZ".
        use_scene_fps: Use the Blender scene's frame rate instead of frame_rate.
        use_scene_gravity: Use Blender's Scene > Gravity (none while its
            checkbox is off) instead of gravity.
        use_scene_unit_scale: Use the scene's Unit Scale instead of
            world_scaling.
        time_scale: Playback speed in simulated time (1.0 real time, 0.5 half);
            time mapping runs at effective_fps * time_scale.
        post_snap_exactly: On fetch, show stitched parts joined. A snapped
            pair's stitched vertices move exactly onto their targets. The two
            edges of a sewn seam meet halfway. Off keeps the simulated gap.
        project_name: Project name for the remote session directory. Renaming
            while connected switches projects without reconnecting. Refused
            while a connection, server command, transfer or run is in progress.
        jupyter_port: JupyterLab port on the solver host, used in the notebook
            URL from get_connection_info.
    """
    scene = bpy.context.scene
    state = get_addon_data(scene).state

    from ...core.utils import check_vec3
    if gravity is not None:
        gravity = check_vec3("gravity", gravity, MCPError)
    if wind_direction is not None:
        wind_direction = check_vec3("wind_direction", wind_direction, MCPError)
    if precond is not None:
        precond = precond.upper()
        # The valid identifiers are the ones the encoder has a solver name
        # for, so the message names exactly what an assignment would accept.
        from ...models.groups import PRECOND_SOLVER_NAMES
        if precond not in PRECOND_SOLVER_NAMES:
            raise MCPError(
                "precond must be one of "
                + ", ".join(f"'{name}'" for name in PRECOND_SOLVER_NAMES)
            )
    if schwarz_levels is not None and schwarz_levels not in (1, 2):
        raise MCPError(f"schwarz_levels must be 1 or 2, got {schwarz_levels!r}")
    if friction_mode is not None:
        friction_mode = friction_mode.upper()
        # The valid identifiers come from the property itself, so the message
        # names exactly what an assignment would accept.
        valid_modes = [
            item.identifier
            for item in state.bl_rna.properties["friction_mode"].enum_items
        ]
        if friction_mode not in valid_modes:
            raise MCPError(
                f"friction_mode must be one of {', '.join(valid_modes)}, "
                f"got {friction_mode!r}"
            )
    param_map = {
        "step_size": step_size,
        "min_newton_steps": min_newton_steps,
        "frame_count": frame_count,
        "frame_start": frame_start,
        "use_scene_frame_start": use_scene_frame_start,
        "frame_rate": frame_rate,
        "gravity_3d": gravity,
        "wind_direction": wind_direction,
        "wind_strength": wind_strength,
        "air_density": air_density,
        "real_air": real_air,
        "real_air_density": real_air_density,
        "real_air_drag": real_air_drag,
        "real_air_low_speed": real_air_low_speed,
        "real_air_friction": real_air_friction,
        "air_friction": air_friction,
        "world_scaling": world_scaling,
        "vertex_air_damp": vertex_air_damp,
        "fix_xz": fix_xz,
        "inactive_momentum_frames": inactive_momentum_frames,
        "sew_first_frames": sew_first_frames,
        "line_search_max_t": line_search_max_t,
        "constraint_ghat": constraint_ghat,
        "cg_max_iter": cg_max_iter,
        "cg_tol": cg_tol,
        "include_face_mass": include_face_mass,
        "repeatable": repeatable,
        "friction_mode": friction_mode,
        "disable_contact": disable_contact,
        "auto_save": auto_save,
        "auto_save_interval": auto_save_interval,
        "save_state_on_finish": save_state_on_finish,
        "keep_states": keep_states,
        "precond": precond,
        "schwarz_levels": (
            f"LEVEL_{schwarz_levels}" if schwarz_levels is not None else None
        ),
        "use_scene_fps": use_scene_fps,
        "use_scene_gravity": use_scene_gravity,
        "use_scene_unit_scale": use_scene_unit_scale,
        "time_scale": time_scale,
        "post_snap_exactly": post_snap_exactly,
        "project_name": project_name,
        "jupyter_port": jupyter_port,
    }

    if all(value is None for value in param_map.values()):
        # The sibling setters (set_visualization_settings,
        # set_viewport_preview, set_connection_settings) refuse an empty
        # call; success with nothing written reads as a change that happened.
        raise MCPError(
            "Nothing to set: pass one or more of the arguments "
            "get_scene_parameters reports under `parameters`"
        )

    from ...core.encoder.scene_anim import keyed_write_refusal

    refusal = keyed_write_refusal(
        scene, {name for name, value in param_map.items() if value is not None}
    )
    if refusal is not None:
        raise MCPError(refusal)

    if project_name is not None:
        # A line break, which the panel's one-line field cannot hold, or a
        # bidirectional control, which redraws the name as another. Any other
        # name is stored as typed, as the field does, and refused by the
        # project-name rule (letters, digits, '.', '-', '_') when it is used.
        from ...core.display_names import unshowable_character_refusal

        unshowable = unshowable_character_refusal("project_name", project_name)
        if unshowable:
            raise MCPError(unshowable + ". Nothing was written.")
    _refuse_greyed_scene_fields(scene, state, param_map)
    # The wind as Transfer would read it once the call is applied: its own
    # direction and strength, and the frames a keyframed wind is sampled at.
    wind_fields = ("wind_direction", "wind_strength", "frame_count",
                   "frame_start", "use_scene_frame_start")
    if any(param_map[name] is not None for name in wind_fields):
        from ...core.direction_pairs import Resulting
        from ...core.encoder.scene_anim import wind_sample_refusal
        from ._helpers import refuse_zero_directions

        refuse_zero_directions([wind_sample_refusal(scene, Resulting(
            state, {name: param_map[name] for name in wind_fields}))])
    _refuse_frames_past_the_timeline(
        scene, state, frame_count, frame_start, use_scene_frame_start
    )

    written = []
    for param_name, value in param_map.items():
        if value is not None:
            setattr(state, param_name, value)
            written.append("gravity" if param_name == "gravity_3d" else param_name)

    if (
        frame_count is not None
        or frame_start is not None
        or use_scene_frame_start is not None
    ):
        sync_scene_timeline_to_sim(scene, state)

    # A rename follows the connection exactly as the panel's field does:
    # writing the field already asked for the switch (or, while connecting,
    # handed the connection the name). Asking again changes nothing once it
    # is done, and returns why it cannot be done yet while the old project
    # has work in flight (the next transfer, run or resume then switches). An
    # invalid name is left for those to refuse by name.
    # Read back once every write and its update callback has run, under the
    # argument names and in the argument types, so the reply is what the
    # scene holds and can be passed straight back.
    report = _parameter_report(state)
    updated_params = {name: report[name] for name in written}
    message = f"Updated {len(updated_params)} scene parameters"
    if project_name is not None and com.is_connected():
        name = project_name.strip()
        if name and find_invalid_name_char(name) is None:
            from ...ui.state import switch_scene_project

            waiting = switch_scene_project(state, name)
            if waiting:
                message += f". {waiting}"

    # What the Project Name field draws under itself, which the write does
    # not refuse: the name is stored as typed and Connect refuses it.
    from ...ui.main_panel import name_warning

    named = name_warning(state.project_name) if project_name is not None else None
    return {
        "message": message,
        "updated_parameters": updated_params,
        "warnings": [] if named is None else [named],
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_scene_parameters
@mcp_handler
def get_scene_parameters():
    """Get current scene parameters.

    `parameters` holds exactly set_scene_parameters' arguments, so they can be
    written back, except keyframed ones. Greyed-out fields report their held value, which may be
    written back.

    `effective_fps`, `effective_gravity`, `effective_world_scaling` and
    `effective_start_frame` give the values in use. They differ from
    `frame_rate`, `gravity`, `world_scaling` and `frame_start` when the scene
    supplies them.

    `keyframed` names keyframed settings, which the solve follows instead
    (list_scene_keyframes gives keys). `notes` are Scene Configuration status
    lines: how much slower or faster than real the frames play, a
    preconditioner Transfer will refuse, scene gravity off.
    """
    from ...core.encoder.scene_anim import (
        KEYABLE_SCENE_SETTINGS,
        keyed_scene_settings,
    )

    from ...ui.dynamics import status_notes

    scene = bpy.context.scene
    state = get_addon_data(scene).state

    return {
        "notes": [
            status_notes.note_dict(note)
            for note in status_notes.scene_notes(scene, state)
        ],
        "parameters": _parameter_report(state),
        # The scene-time rate in use. `frame_rate` above keeps its last
        # value while `use_scene_fps` is on, so reporting only that would
        # name a rate the simulation is not using. Time Scale is a separate
        # knob on top: the solver's time mapping runs at
        # effective_fps * time_scale (see resolve_solver_fps).
        "effective_fps": resolve_fps(state),
        # The gravity in use: `gravity` above keeps its last value while
        # `use_scene_gravity` takes Blender's Scene > Gravity instead.
        "effective_gravity": list(resolve_gravity_3d(state)),
        # Likewise `world_scaling` keeps its last value while
        # `use_scene_unit_scale` takes the scene's Unit Scale.
        "effective_world_scaling": resolve_world_scaling(state),
        # Same reasoning for the timeline origin: `frame_start` above keeps
        # its last value while `use_scene_frame_start` is on.
        "effective_start_frame": resolve_start_frame(state),
        "keyframed": sorted(
            name for name, prop in KEYABLE_SCENE_SETTINGS.items()
            if prop in keyed_scene_settings(scene)
        ),
    }


# [node] checkpoints
# [feature] tool:set_save_checkpoint_frames
@mcp_handler
def set_save_checkpoint_frames(frames: list[int]):
    """Set the explicit frames at which to save a resumable checkpoint.

    Replaces the Save Checkpoints list, de-duplicated and sorted. These are
    offered by Resume, besides Auto Save and Save State on Finish. Frames at or
    before the starting frame, or past 1048574, are refused.

    Args:
        frames: Blender frames after the starting frame, at most 1048574, to
            save checkpoints at.
    """
    from ...core.limits import MAX_TIMELINE_FRAME

    state = get_addon_data(bpy.context.scene).state
    start = resolve_start_frame(state)
    frames = [integer_argument("frames", f) for f in frames]
    early = sorted(f for f in frames if f <= start)
    if early:
        raise ValidationError(
            f"Checkpoint frame {early[0]} is at or before the starting frame "
            f"{start}, where nothing has been simulated yet; give frames after "
            f"{start}"
        )
    late = sorted(f for f in frames if f > MAX_TIMELINE_FRAME)
    if late:
        raise ValidationError(
            f"Checkpoint frame {late[-1]} is past frame {MAX_TIMELINE_FRAME}, "
            "the last frame a Blender timeline holds, so no solve reaches it; "
            f"give frames up to {MAX_TIMELINE_FRAME}"
        )
    cleaned = sorted(set(frames))
    state.save_checkpoint_frames.clear()
    for f in cleaned:
        item = state.save_checkpoint_frames.add()
        item.frame = f
    state.save_checkpoint_frames_index = len(cleaned) - 1 if cleaned else -1
    return {"message": f"Set {len(cleaned)} checkpoint frames", "frames": cleaned}


# [node] checkpoints
# [feature] tool:clear_save_checkpoint_frames
@mcp_handler
def clear_save_checkpoint_frames():
    """Clear all explicit Save Checkpoints frames."""
    state = get_addon_data(bpy.context.scene).state
    count = len(state.save_checkpoint_frames)
    state.save_checkpoint_frames.clear()
    state.save_checkpoint_frames_index = -1
    return {"message": f"Cleared {count} checkpoint frames"}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_save_checkpoint_frames
@mcp_handler
def list_save_checkpoint_frames():
    """List the explicit Save Checkpoints frames configured for the next run."""
    state = get_addon_data(bpy.context.scene).state
    frames = [int(item.frame) for item in state.save_checkpoint_frames]
    return {"frames": frames, "count": len(frames)}


# [feature] tool:install_cbor2
@remote_handler
def install_cbor2():
    """Install the cbor2 library into the add-on's module directory.

    Transfer refuses without cbor2. It normally ships as a bundled wheel; this
    repairs a copied or migrated install. Runs pip, needing network access from
    Blender's machine. Refused when cbor2 already imports, or while another install runs. Returns once
    started; poll get_install_status until `installing` is false.
    """
    from ...core.module import cbor2_available, get_installing_status

    if get_installing_status() is not False:
        raise MCPError("Cannot install cbor2: another installation in progress")
    if cbor2_available():
        raise MCPError("cbor2 is already installed")
    # Use bpy.ops for the modal timer loop
    bpy.ops.ssh.install_cbor2()
    return "cbor2 installation initiated"


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_install_status
@mcp_handler
def get_install_status():
    """Report the optional Python libraries and the last install of one.

    `available` says whether each imports: cbor2 (every upload), paramiko (SSH)
    and docker (local Docker). `installing` is true while install_cbor2,
    install_paramiko or install_docker runs, with `last_result` null.
    Afterwards `last_result` is true or false, with `last_error` explaining
    failure.
    """
    from ...core.module import (
        cbor2_available,
        get_install_error_message,
        get_install_result,
        get_installing_status,
        module_exists,
    )

    installing = bool(get_installing_status())
    return {
        "available": {
            "cbor2": cbor2_available(),
            "paramiko": module_exists(["paramiko"]),
            "docker": module_exists(["docker"]),
        },
        "installing": installing,
        "last_result": None if installing else get_install_result(),
        "last_error": get_install_error_message() or None,
    }
