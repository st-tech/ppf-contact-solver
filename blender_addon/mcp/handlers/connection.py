# License: GPL-3.0-or-later
"""Connection management handlers (SSH, Docker, and the three natives)."""

import contextlib

from typing import Literal, Optional

import bpy  # pyright: ignore

from ...core.client import RemoteStatus, communicator as com
from ...core import services
from ...core.connection import NATIVE_BACKENDS, trim_root
from ...core.ssh_command import parse_ssh_command
from ...models.defaults import DEFAULT_SERVER_PORT
from ...models.groups import get_addon_data
from ..decorators import (
    MCPError,
    connection_handler,
    mcp_handler,
)


def _get_connection_state():
    """The scene state and SSH properties, read without writing either."""
    addon_data = get_addon_data(bpy.context.scene)
    return addon_data.state, addon_data.ssh_state


@contextlib.contextmanager
def _settings_kept_unless_started(props, names):
    """Write *props* for an action, and put *names* back if it is refused.

    Connect and Start Server judge the settings the panel holds, so a tool
    writes them before pressing; a refused press then leaves them as the
    call found them, and the standing error with them: writing the Type
    would otherwise drop it.
    """
    before = {name: getattr(props, name) for name in names}
    with com.error_kept_on_type_change():
        try:
            yield
        except Exception:
            for name, value in before.items():
                setattr(props, name, value)
            raise


def _press_connect():
    """Start the connection the panel now describes, or raise why it cannot.

    The Connect operator's poll and this refusal are one function,
    ``connect_refusal``, so the tool refuses exactly what the button refuses
    and names the reason, where calling the operator directly would fail with
    Blender's "context is incorrect". The operator runs the modal timer loop
    the connection lifecycle needs.
    """
    from ...ui.connection_ops import NATIVE_PATH_FIELDS, SERVER_TYPE_BACKENDS, connect_refusal

    reason = connect_refusal(bpy.context)
    if reason is not None:
        props = get_addon_data(bpy.context.scene).ssh_state
        kind = props.server_type
        # The panel's label is no argument of a tool or input of a node, so an
        # empty solver folder also says which setting it is.
        field = NATIVE_PATH_FIELDS.get(kind)
        if field and not getattr(props, field).strip():
            reason += (f"; set {field} with set_connection_settings or on a Connection node, "
                       f"or call connect_{SERVER_TYPE_BACKENDS[kind]}, which takes the path")
        raise MCPError(f"Cannot initiate connection: {reason}")
    bpy.ops.ssh.run_command()


def _require_offline():
    """Raise MCPError unless a connection can actually be started.

    The state machine accepts a connect request only from the offline phase,
    so one issued while a connection is up, or while an earlier attempt is
    still handshaking, is dropped and changes nothing. Reporting that as an
    initiated connection would send a caller on to a transfer or a run
    against a host it never reached, so both states refuse here and the
    message names the one the session is in. The refusal comes before the
    connection settings are written, so a refused call leaves the panel
    holding the settings of the connection that is actually in play.
    """
    if com.is_connected():
        raise MCPError("Cannot initiate connection: already connected")
    if com.is_connecting():
        raise MCPError(
            "Cannot initiate connection: an earlier attempt is still connecting"
        )


# The identifiers of the scene's two selectors, plus the empty one that keeps
# what the scene holds. bl_mcp_contract_audit holds them to the properties.
ComputeDevice = Literal["", "GPU", "CPU"]
GpuBackend = Literal["", "AUTO", "CUDA", "ROCM"]


def _checked_device(props, device: str, gpu_backend: str) -> tuple[str, str]:
    """``device`` and ``gpu_backend`` upper-cased, or a refusal naming the choices.

    Checked against the two selectors' own items, before anything is written,
    so a refused call changes no setting. An empty string keeps what the scene
    already holds, which is what every caller before these arguments did.
    """
    checked = []
    for value, prop in ((device, "native_device"), (gpu_backend, "native_gpu_backend")):
        value = (value or "").strip().upper()
        if value:
            items = [item.identifier for item in props.bl_rna.properties[prop].enum_items]
            if value not in items:
                name = "device" if prop == "native_device" else "gpu_backend"
                raise MCPError(f"{name} must be one of {', '.join(items)}, got {value!r}")
        checked.append(value)
    return checked[0], checked[1]


def _refuse_unread_backend(props, device: str, gpu_backend: str) -> None:
    """Refuse a GPU Backend pick that the CPU device would leave unread.

    The panel draws the selector only for the GPU device. The value already
    held, and "AUTO", pick nothing and pass.
    """
    if (gpu_backend not in ("", "AUTO", props.native_gpu_backend)
            and (device or props.native_device) == "CPU"):
        raise MCPError(
            f"gpu_backend {gpu_backend} picks a GPU build, which Compute Device "
            "CPU does not run; pass device GPU, or leave gpu_backend out"
        )


def _apply_device(props, device: str, gpu_backend: str) -> None:
    """Write a choice ``_checked_device`` accepted; an empty one keeps the scene's."""
    if device:
        props.native_device = device
    if gpu_backend:
        props.native_gpu_backend = gpu_backend


# [node] connection
# [feature] tool:connect_ssh
@mcp_handler
def connect_ssh(
    host: str,
    username: str,
    key_path: str,
    remote_path: str,
    port: int = 22,
    container: Optional[str] = None,
    proxy_jump: Optional[str] = None,
):
    """Establish SSH connection to remote server for contact solver.

    Returns once the attempt starts. Poll get_connection_info for
    `connection_status.connected`, or `connection_status.error` naming the
    failure.

    Args:
        host: SSH hostname or IP address.
        username: SSH username.
        key_path: Path to SSH private key.
        remote_path: Solver directory on the host, or inside `container` if given
            (the panel's Remote Path and Container Path).
        port: SSH port.
        container: Docker container name (optional).
        proxy_jump: Jump host(s) as for ssh -J, "[user@]host[:port]", comma
            separated (optional). Unset, the host's ProxyJump in ~/.ssh/config
            applies.
    """
    _require_offline()

    # Set connection parameters in scene state
    _, props = _get_connection_state()

    with _settings_kept_unless_started(props, (
        "server_type", "host", "username", "key_path", "ssh_remote_path",
        "port", "proxy_jump", "container", "docker_path",
    )):
        props.server_type = "CUSTOM"
        props.host = host
        props.username = username
        props.key_path = key_path
        props.port = port
        props.proxy_jump = proxy_jump or ""
        # Docker over SSH reads Container Path, plain SSH reads Remote Path.
        if container:
            props.container = container
            props.docker_path = remote_path
            props.server_type = "DOCKER_SSH"
        else:
            props.ssh_remote_path = remote_path
        _press_connect()

    return {
        "message": "SSH connection initiated to "
                   f"{f'{username}@' if username else ''}{host}:{port}",
        "connection_type": "ssh",
        "host": host,
        "port": port,
        "container": container,
        "proxy_jump": proxy_jump,
    }


# [node] connection
# [feature] tool:connect_docker
@mcp_handler
def connect_docker(container: str, path: str, port: int = DEFAULT_SERVER_PORT):
    """Establish Docker connection for contact solver.

    Returns once the attempt starts. Poll get_connection_info for
    `connection_status.connected`, or `connection_status.error` naming the
    failure.

    Args:
        container: Docker container name.
        path: Working directory path in container.
        port: Solver server port inside the container, within the port field's
            range.
    """
    _require_offline()

    # Set connection parameters in scene state
    _, props = _get_connection_state()

    # The port's own range is held by mcp.rna_bindings before this runs, as
    # Blender would clamp an assignment outside it without saying so.

    with _settings_kept_unless_started(
        props, ("server_type", "container", "docker_path", "docker_port")
    ):
        props.server_type = "DOCKER"
        props.container = container
        props.docker_path = path
        props.docker_port = port
        _press_connect()

    return {
        "message": f"Docker connection initiated to container '{container}'",
        "connection_type": "docker",
        "container": container,
        "path": path,
    }


# [node] connection
# [feature] tool:connect_linux_native
@mcp_handler
def connect_linux_native(
    path: str, port: int = DEFAULT_SERVER_PORT, gpu_backend: GpuBackend = "",
    device: ComputeDevice = "",
):
    """Establish Linux native connection for contact solver.

    Returns once the attempt starts. Poll get_connection_info for
    `connection_status.connected`, or `connection_status.error` naming the
    failure.

    The Compute Device picks the build. A directory holding only the other
    device's build is refused by name (see list_solver_builds).

    Args:
        path: Path to the Linux native build or distribution directory.
        port: Port for the solver server.
        gpu_backend: GPU build when the directory holds several: "AUTO", "CUDA"
            or "ROCM". Empty keeps the scene's value. A change is refused with
            Compute Device CPU.
        device: Compute Device, "GPU" or "CPU". Empty keeps the scene's value.
    """
    _require_offline()

    # Set connection parameters in scene state
    _, props = _get_connection_state()
    device, gpu_backend = _checked_device(props, device, gpu_backend)
    _refuse_unread_backend(props, device, gpu_backend)

    with _settings_kept_unless_started(props, (
        "server_type", "linux_native_path", "docker_port", "native_device",
        "native_gpu_backend",
    )):
        props.server_type = "LINUX_NATIVE"
        props.linux_native_path = path
        props.docker_port = port
        _apply_device(props, device, gpu_backend)
        _press_connect()

    return {
        "message": f"Linux native connection initiated to path '{path}'",
        "connection_type": "linux_native",
        "path": path,
        "port": port,
        "device": props.native_device,
        "gpu_backend": props.native_gpu_backend,
    }


# [node] connection
# [feature] tool:connect_win_native
@mcp_handler
def connect_win_native(
    path: str, port: int = DEFAULT_SERVER_PORT, gpu_backend: GpuBackend = "",
    device: ComputeDevice = "",
):
    """Establish Windows native connection for contact solver.

    Returns once the attempt starts. Poll get_connection_info for
    `connection_status.connected`, or `connection_status.error` naming the
    failure.

    The Compute Device picks the build. A directory holding only the other
    device's build is refused by name (see list_solver_builds).

    Args:
        path: Path to the Windows native build or distribution directory.
        port: Port for the solver server.
        gpu_backend: GPU build when the directory holds several: "AUTO", "CUDA"
            or "ROCM". Empty keeps the scene's value. A change is refused with
            Compute Device CPU.
        device: Compute Device, "GPU" or "CPU". Empty keeps the scene's value.
    """
    _require_offline()

    _, props = _get_connection_state()
    device, gpu_backend = _checked_device(props, device, gpu_backend)
    _refuse_unread_backend(props, device, gpu_backend)

    with _settings_kept_unless_started(props, (
        "server_type", "win_native_path", "docker_port", "native_device",
        "native_gpu_backend",
    )):
        props.server_type = "WIN_NATIVE"
        props.win_native_path = path
        props.docker_port = port
        _apply_device(props, device, gpu_backend)
        _press_connect()

    return {
        "message": f"Windows native connection initiated to path '{path}'",
        "connection_type": "win_native",
        "path": path,
        "port": port,
        "device": props.native_device,
        "gpu_backend": props.native_gpu_backend,
    }


# [node] connection
# [feature] tool:connect_mac_native
@mcp_handler
def connect_mac_native(path: str, port: int = DEFAULT_SERVER_PORT, device: ComputeDevice = ""):
    """Establish macOS native connection for contact solver.

    Returns once the attempt starts. Poll get_connection_info for
    `connection_status.connected`, or `connection_status.error` naming the
    failure.

    The Compute Device picks the build (GPU runs on Metal). A directory holding
    only the other device's build is refused by name (see list_solver_builds).

    Args:
        path: Path to the macOS native build or distribution directory.
        port: Port for the solver server.
        device: Compute Device, "GPU" or "CPU". Empty keeps the scene's value.
    """
    # REFUSED BEFORE THE SETTINGS ARE WRITTEN, like every sibling here, so a
    # refused call leaves the panel holding the settings of the connection that
    # is actually in play rather than of one that was never started.
    _require_offline()

    _, props = _get_connection_state()
    device, _ = _checked_device(props, device, "")

    with _settings_kept_unless_started(
        props, ("server_type", "mac_native_path", "docker_port", "native_device")
    ):
        props.server_type = "MAC_NATIVE"
        props.mac_native_path = path
        props.docker_port = port
        _apply_device(props, device, "")
        _press_connect()

    return {
        "message": f"macOS native connection initiated to path '{path}'",
        "connection_type": "mac_native",
        "path": path,
        "port": port,
        "device": props.native_device,
    }


# [feature] tool:disconnect
@mcp_handler
def disconnect():
    """Disconnect from the solver host, or cancel a connection still in progress."""
    if com.info.status.abortable():
        raise MCPError("Cannot disconnect: an abortable operation is in progress")
    services.disconnect()
    return "Disconnected from server"


# [feature] tool:connect
@mcp_handler
def connect():
    """Connect using current connection settings, like the connect button.

    Returns once the attempt starts. Poll get_connection_info for
    `connection_status.connected`, or `connection_status.error` naming the
    failure.
    """
    _require_offline()

    # Get current scene and connection state
    state, props = _get_connection_state()

    _press_connect()

    # Return current connection info
    return {
        "message": "Connection initiated using current settings",
        "connection_type": props.server_type,
        "project_name": state.project_name,
        "status": "connecting",
    }


# [feature] tool:start_remote_server
@connection_handler
def start_remote_server(device: ComputeDevice = "", gpu_backend: GpuBackend = ""):
    """Start the remote server process.

    For SSH and Docker, Compute Device and GPU Backend apply here, not at
    connect, picking the host's build (see list_solver_builds). An unservable
    selection is refused by name. Stop a running server before switching
    builds. A native connection fixes both at connect: a different value is
    refused, so disconnect and reconnect.

    Returns once the start begins. Poll get_connection_info until
    `connection_status.server_running` is true or `connection_status.error`
    says why not. get_console_lines carries the server's lines.

    Args:
        device: Compute Device, "GPU" or "CPU". Empty keeps the scene's value.
        gpu_backend: GPU build when the host holds several: "AUTO", "CUDA" or
            "ROCM". Empty keeps the scene's value. A change is refused with
            Compute Device CPU.
    """
    from ...ui.connection_ops import start_server_refusal

    reason = start_server_refusal()
    if reason is not None:
        raise MCPError(f"Cannot start remote server: {reason}")
    _, props = _get_connection_state()
    device, gpu_backend = _checked_device(props, device, gpu_backend)
    if _native_connection():
        for name, value, held in (
            ("device", device, props.native_device),
            ("gpu_backend", gpu_backend, props.native_gpu_backend),
        ):
            if value and value != held:
                raise MCPError(
                    f"Cannot start remote server: a native connection settled "
                    f"{name} ({held}) when it was made; disconnect, then "
                    f"connect with {value}"
                )
    _refuse_unread_backend(props, device, gpu_backend)
    # The button refuses a GPU the host lacks and a ping interval longer than
    # the idle stop, after the device choice is already written.
    with _settings_kept_unless_started(
        props,
        ("native_device", "native_gpu_backend", "solver_gpu_index", "solver_gpu_uuid"),
    ):
        _apply_device(props, device, gpu_backend)
        # Use bpy.ops for the modal timer loop
        bpy.ops.ssh.start_server()
    return "Remote server start initiated"


# [feature] tool:stop_remote_server
@connection_handler
def stop_remote_server():
    """Stop the remote server process, or cancel a start still in progress.

    force_terminate_server ends a server this add-on did not start, or one it
    no longer believes is running.

    On a Linux or macOS solver host, a running simulation continues. To end it,
    call terminate_simulation first. Afterwards, start_remote_server reports
    the run again (kill_other_solvers ends it from another project).
    """
    if com.is_server_launching():
        bpy.ops.ssh.cancel_start_server()
        return "Remote server start canceled"
    from ...ui.connection_ops import stop_server_refusal

    reason = stop_server_refusal()
    if reason is not None:
        raise MCPError(f"Cannot stop remote server: {reason}")
    # Use bpy.ops for the modal timer loop
    bpy.ops.ssh.stop_server()
    return "Remote server stop initiated"


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:is_remote_server_running
@connection_handler
def is_remote_server_running():
    """Report whether the solver server on the open connection is running.

    Refused while disconnected. `server_running` is the add-on's record, as in
    get_remote_status: false while launching, stopping or never started.
    Nothing is sent; update_remote_status asks the server.
    """
    running = com.is_server_running()
    return {
        "server_running": running,
        "message": f"Remote server is {'running' if running else 'not running'}",
    }


def _error_as_panel_shows() -> tuple[str, str | None]:
    """The connection error and the one the panel hides, as ``(error,
    superseded)``.

    The panel draws neither a port-in-use error nor the Force Terminate row
    once a solver server of ours answers on the port the message names (the
    attempt that failed on it has since attached to that server). The error
    stays in the add-on until the next attempt, so a tool that reported it
    would say "failed" about a port that answers. Then ``error`` is empty and
    the message moves to ``superseded``, so a client polling for a failed
    connect is not told of one, and still sees there was one.
    """
    from ...ui.main_panel import _stale_port_error

    error = com.error
    if error and _stale_port_error(error):
        return "", error
    return error, None


# The fields of a server answer that speak of one run.
_RUN_FIELDS = ("status", "frame", "run_id", "run_start_frame", "run_parent_id")


def _response_of_this_run(response: dict) -> dict:
    """The server's last answer without an earlier run's fields.

    While a Run or Resume is unanswered, `current_status` already tells of
    the new run and the cached answer still tells of the one before it: a
    client waiting for `frame` to advance would take the earlier run's last
    frame for the new run's.
    """
    if not com.start_unanswered:
        return response
    return {k: v for k, v in response.items() if k not in _RUN_FIELDS}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_remote_status
@connection_handler
def get_remote_status():
    """Get detailed remote server status.

    Refused while disconnected (see get_connection_info).

    - `violations`: what a refused Transfer found, per kind (self-intersection,
      contact closer than offsets), with count and element pairs. Moving
      geometry with resolve_intersections or resolve_all_intersections clears
      them until the next upload.
    - `exemptions`: existing intersections the latest successful build allowed.
    - `crash_kind`: cause behind `server_error` after a solver crash, else
      empty.
    - `exiting_refusal`: true when `server_error` refuses a build because an
      ended run's solver holds the session. terminate_simulation ends it if it
      does not exit. Null from older servers.
    - `session_folder`: solver logs and status record, on the server's machine,
      or null.
    - `kill_report`: result of the latest stop_remote_server or
      force_terminate_server on this connection; disconnect drops it.
    - `other_solvers`, `other_solver_projects`: solvers not of this project,
      and their projects where known. kill_other_solvers ends them.
    - `busy_project`: another project the server is building or running
      (`busy_with` says which), or null. It accepts nothing from this project
      meanwhile.
    - `start_refusal`: why the latest run_simulation, resume_simulation or
      resume_simulation_from started no run, or null. It outlasts
      `server_error`, until another start, build, run, upload or connection
      end.
    - `prepare_refusal`: why the latest Transfer, Update Params, Run or Resume
      sent nothing because preparing the scene was refused, or null. It
      outlasts `error`, until the next one or a file load.
    - `error`: the panel's error line, or empty.
    - `superseded_error`: a port-in-use failure that our server has since
      answered, else null; `error` is then empty.
    - `run_finished`: true while the latest run has solved its last frame,
      which `status` still calls Ready to Run or Resumable. The panel says
      Finished.
    - `server_response`: the server's last answer; `frame` counts solver
      frames. Until the server answers a Run or Resume it names no run
      (`status`, `frame` and `run_id` are absent).
    - `statistics`: the Realtime or Average Statistics box (title, rows), and
      `scene_info` the Scene Info box, in Blender frames. Null or empty when
      not drawn.
    - `rest_easing`: triangles Ease In has not brought onto their pattern:
      `waiting` (count) and `worst_stretch` (0.05 is 5 percent over the
      pattern). Null once all arrived, or none ease. After a run that
      solved its last frame, these never arrived; after one that failed or
      was stopped, they were still easing.
    - `passes`: the latest run_simulation of several passes. `state` is RUNNING,
      FINISHED, FAILED, STOPPED, or NONE before one. `pass` of `passes` is under
      way, `doing` its tool. `triangles` lists the count after each refinement,
      `message` why it failed.
    - `changed_since_transfer`: names of simulated objects edited, moved, added
      or removed since the last Transfer. The Run button warns of the same. Call
      transfer_data before run_simulation if any are listed. The list is empty
      while Run cannot be pressed. It misses edits to animations and modifiers.
    - `open_seam`: the widest seam still open, as the Tailor panel shows it:
      `object` (the piece at it, or null) and `mm`. Null without stitches,
      while Sew First still draws the seams together, and when none is open
      by more than 5 mm.
    - `weld_when_closed`: the seams that weld once closed. `stitches` counts
      their points and `joined` those that have become one. `seams` lists each
      seam with points left (`objects`, `name`, `index`, `stitches`). Its `left`
      counts them: `open` (not closed), `unsound` (cannot become one cloth
      there) and `blocked` (something in between). The solver tries until the
      run ends. Null before the end of Sew First, and without such a seam.
    - `encode_progress`: scene preparation bar during Transfer or Run, or null.
    - `traffic`: data transfer rate such as "1.2 MB/s", or null.
    - `frames_arriving`: true while frames are being downloaded or applied,
      even after `current_status` leaves Simulation Running. Bake, capture,
      Render Animation, Fetch All and Resolve are refused meanwhile.
    """
    from ...core import encode_progress, sew_first
    from ...nodes import passes
    from ...ui.main_panel import (displayed_scene_info, displayed_statistics, rest_easing,
                                  run_finished)
    from ...ui.solver_control_ops import SOLVER_OT_OpenSessionFolder

    response = com.response
    info = com.info
    error, superseded_error = _error_as_panel_shows()
    state = get_addon_data(bpy.context.scene).state
    statistics = displayed_statistics(response, state)
    encoding = None
    if encode_progress.is_active():
        done, total, label = encode_progress.snapshot()
        encoding = {"done": done, "total": total, "label": label}
    return {
        "passes": passes.status(),
        "changed_since_transfer": _changed_since_transfer(),
        "server_running": com.is_server_running(),
        "server_response": _response_of_this_run(response),
        "current_status": info.status.value,
        "progress": info.progress,
        "message": info.message,
        "error": error,
        "superseded_error": superseded_error,
        "server_error": info.server_error,
        "crash_kind": com.crash_kind,
        "exiting_refusal": com.exiting_refusal,
        "other_solvers": com.other_solvers,
        "other_solver_projects": list(com.other_solver_projects),
        "busy_project": com.busy_project or None,
        "busy_with": com.busy_with or None,
        "start_refusal": com.start_refusal or None,
        "prepare_refusal": encode_progress.last_refusal() or None,
        "violations": list(info.violations),
        "exemptions": list(info.exemptions),
        "session_folder": SOLVER_OT_OpenSessionFolder.session_path() or None,
        "kill_report": _kill_report(com.last_kill_report),
        "statistics": (
            None if statistics is None
            else {"title": statistics[0], "rows": statistics[1]}
        ),
        "scene_info": displayed_scene_info(response, state),
        "run_finished": run_finished(com),
        "rest_easing": rest_easing(_response_of_this_run(response)),
        "open_seam": sew_first.open_seam(state, _response_of_this_run(response)),
        "weld_when_closed": _welding(_response_of_this_run(response)),
        "encode_progress": encoding,
        "traffic": info.traffic or None,
        "frames_arriving": com.frames_arriving(),
    }


def _changed_since_transfer() -> list:
    """What the Run button warns of, which it does only while it can be pressed."""
    from ...ui.solver import SOLVER_OT_Run, changed_objects

    return changed_objects(bpy.context.scene) if SOLVER_OT_Run.poll(bpy.context) else []


def _welding(response) -> dict | None:
    from ...core import seam_joins

    found = seam_joins.report(bpy.context.scene, response)
    if found is not None:
        found["seams"] = [{k: v for k, v in row.items() if k != "pair"} for row in found["seams"]]
    return found


# [feature] tool:update_remote_status
@connection_handler
def update_remote_status():
    """Update remote server status.

    Refused while no server runs or another operation is in flight. During a
    build status refreshes by itself, so nothing is sent; use
    get_remote_status.
    """
    if not com.is_server_running():
        raise MCPError(
            "Cannot update the status: the server is not running "
            "(start_remote_server first)"
        )
    if com.info.status == RemoteStatus.BUILDING:
        return "A build is going on, which refreshes the status by itself"
    services.update_status()
    return "Status update initiated"


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_connection_info
@mcp_handler
def get_connection_info():
    """Get detailed connection information.

    `project_info` holds `project_name` (panel) and `connected_project_name`
    (connection, null while disconnected).

    `jupyter` is the JupyterLab section: Port, `last_export` notebook and Open
    URL target `url` (both null before export). `last_export_server` names the
    server holding that notebook, or null. delete_jupyter_notebook is refused
    over other connections. Reading this writes no notebook.

    `connection_status.type` is "ssh", "docker_over_ssh", "docker_local",
    "linux_native", "win_native", "mac_native", or "unknown" when none.
    Connected, `ssh_config` and `docker_config` describe that connection only
    (empty for native; get_connection_settings reports all fields).
    Disconnected, they show the scene's values.

    For SSH Command types, `ssh_config.host`, `port`, `username`, `key_path`
    and `proxy_jump` come from the command; unnamed ones are omitted. An
    unparsable command is reported as `ssh_config.ssh_command_error`.

    The connect tools and start_remote_server return once started. Poll until
    `connection_status.connected` (and `server_running` after a start) is true,
    or `connection_status.error` is set. That error is the panel's line for a
    failed or lost connection, kept until the next attempt. get_remote_status
    cannot report it while disconnected.

    `connection_status.warning` is set (else null) when an SSH or Docker
    server is used although its build is outside the connection's solver path,
    which holds none. Runs use that other build.

    A port-in-use failure that our server has since answered moves to
    `superseded_error` (else null), leaving `error` empty. That failure no
    longer stands: connect again to attach. Wait on `error`.

    `force_terminate` is the Force Terminate Process row shown for failures
    force_terminate_server fixes. `offered` says whether it is drawn. Then
    `port_status` says what holds the port (solver server, another program,
    unanswered, nothing, or uncheckable). `listener` is "ours", "foreign",
    "silent" (no answer yet: a busy server or another program, so ask again) or
    "free" for local types, null for remote. Both are null when not drawn.

    `mcp_server` gives this server's `port` and `listening` addresses
    (127.0.0.1, plus [::1] with IPv6). `ipv6_note` is null when IPv6 is served,
    else why not; clients resolving localhost to ::1 then fail.
    """
    from ..mcp_server import get_mcp_server

    scene = bpy.context.scene
    ssh_state = get_addon_data(scene).ssh_state
    state = get_addon_data(scene).state
    connection = com.connection
    info = com.info
    error, superseded_error = _error_as_panel_shows()

    # Determine connection type in snake_case
    connection_type = "unknown"
    if connection.type == "ssh":
        connection_type = "docker_over_ssh" if connection.container else "ssh"
    elif connection.type == "docker":
        connection_type = "docker_local"
    elif connection.type:
        connection_type = connection.type  # a native backend's own tag
    # A connection in play is described by itself, not by whatever other
    # kinds' fields the scene also holds.
    in_play = connection.type

    # Build SSH configuration info - show if there's any SSH config set
    ssh_config = {}
    show_ssh = in_play == "ssh" or (
        not in_play
        and (
            ssh_state.server_type in ["CUSTOM", "DOCKER_SSH", "DOCKER_SSH_COMMAND"]
            or bool(ssh_state.host)
        )
    )
    if show_ssh:
        # The command types connect with what the command names. The host,
        # port, user, key and jump fields are not drawn for them, and hold
        # whatever another type last left there.
        command_type = ssh_state.server_type in ["COMMAND", "DOCKER_SSH_COMMAND"]
        target = ssh_state
        if command_type:
            target = None
            if ssh_state.command:
                ssh_config["ssh_command"] = ssh_state.command
                try:
                    target = parse_ssh_command(ssh_state.command)
                except ValueError as exc:
                    ssh_config["ssh_command_error"] = str(exc)
        # Only include non-empty values
        if target is not None:
            for key in ("host", "port", "username", "key_path", "proxy_jump"):
                value = getattr(target, key)
                if value:
                    ssh_config[key] = value

        # Use the correct remote path based on server type
        if ssh_state.server_type in ["CUSTOM", "COMMAND"]:
            # Pure SSH connections use ssh_remote_path
            if ssh_state.ssh_remote_path:
                ssh_config["remote_path"] = ssh_state.ssh_remote_path
        else:
            # Docker over SSH connections use docker_path
            if ssh_state.docker_path:
                ssh_config["remote_path"] = ssh_state.docker_path

    # Build Docker configuration info - show if there's any Docker config set
    docker_config = {}
    show_docker = (
        in_play == "docker" or bool(connection.container)
        if in_play
        else ssh_state.server_type in ["DOCKER", "DOCKER_SSH", "DOCKER_SSH_COMMAND"]
        or bool(ssh_state.container)
    )
    if show_docker:
        container_name = connection.container or ssh_state.container
        if container_name:
            docker_config["container"] = container_name
        if ssh_state.docker_path:
            docker_config["docker_path"] = ssh_state.docker_path

    # Build project info. The connection can still be on another project than
    # the panel's name while that one has work in flight.
    project_info = {
        "project_name": state.project_name,
        "connected_project_name": com.project_name if com.is_connected() else None,
    }

    # Build connection status
    from ...core import remote_builds

    connection_status = {
        "connected": com.is_connected(),
        "server_running": connection.server_running,
        "type": connection_type,
        "current_directory": connection.current_directory,
        "status": info.status.value,
        "error": error,
        "superseded_error": superseded_error,
        "warning": remote_builds.server_warning() or None,
    }

    from ...ui.connection_ops import force_terminate_note
    from ...ui.jupyter_ops import notebook_url
    from ...ui.main_panel import force_terminate_row_drawn

    force_terminate = {"offered": False, "port_status": None, "listener": None}
    if force_terminate_row_drawn(ssh_state):
        _icon, line, values, listener = force_terminate_note(ssh_state)
        force_terminate = {
            "offered": True,
            "port_status": line.format(**values),
            "listener": listener,
        }

    return {
        "ssh_config": ssh_config,
        "docker_config": docker_config,
        "project_info": project_info,
        "connection_status": connection_status,
        "jupyter": {
            "port": state.jupyter_port,
            "last_export": state.jupyter_last_export.strip() or None,
            "last_export_server": state.jupyter_last_export_server or None,
            "url": notebook_url(bpy.context) or None,
        },
        "force_terminate": force_terminate,
        "mcp_server": {
            "port": get_mcp_server().port,
            "listening": get_mcp_server().listening_on(),
            "ipv6_note": get_mcp_server().ipv6_note,
        },
    }


# ---------------------------------------------------------------------------
# Solver GPU selection
# ---------------------------------------------------------------------------


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_solver_gpus
@mcp_handler
def list_solver_gpus():
    """List the GPUs on the solver host, and which one is selected.

    The list is a cache filled by `refresh_solver_gpus`. Before the first
    refresh it is empty, with `probed: false`; that does not mean no GPUs.

    The selection has an index and a stable UUID; the UUID wins across hosts.
    Automatic gives `selected_index` -1 and null `selected_uuid` and
    `selected_name`. `selected_name` is also null when the device is not
    listed. `probe_error` is the last refresh's error, or null.

    `confirmation` is the panel's note about the server reached, as `level`
    ("error" or "info") and `text`. It covers a different GPU than selected, no
    CUDA device resolved, or no GPU report. It is empty when the server uses
    the selected GPU (or Automatic), is not on CUDA, or no GPU picker is drawn.
    """
    from ...core import gpu_devices
    from ...ui.dynamics.status_notes import note_dict
    from ...ui.main_panel import gpu_confirmation_lines, gpu_section_drawn

    props = get_addon_data(bpy.context.scene).ssh_state
    devices = gpu_devices.cached_gpu_devices()
    selected = gpu_devices.selected_device(
        props.solver_gpu_index, props.solver_gpu_uuid, devices
    )
    return {
        "probed": gpu_devices.has_probed(),
        "probe_error": gpu_devices.gpu_probe_error() or None,
        "devices": [
            {"index": device.index, "uuid": device.uuid, "name": device.name}
            for device in devices
        ],
        "selected_index": props.solver_gpu_index,
        "selected_uuid": props.solver_gpu_uuid or None,
        "selected_name": selected.name if selected else None,
        "confirmation": (
            [note_dict(line) for line in gpu_confirmation_lines(props)]
            if gpu_section_drawn(props) else []
        ),
    }


# [feature] tool:refresh_solver_gpus
@connection_handler
def refresh_solver_gpus():
    """Re-read the GPU list from the solver host.

    Requires an active connection. Read the result with `list_solver_gpus`.
    """
    com.refresh_solver_host_gpus()
    return "Solver GPU list refresh requested"


# [feature] tool:set_solver_gpu
@mcp_handler
def set_solver_gpu(uuid: Optional[str] = None, index: Optional[int] = None):
    """Choose which GPU on the solver host runs the simulation.

    Prefer `uuid`; `index` alone is reliable only while the host's devices do
    not change. Passing neither, or only index -1, selects automatic: no
    CUDA_VISIBLE_DEVICES is set, and selected_index is -1. A uuid with index -1
    is refused. Spaces around a uuid are ignored.

    The choice is read at Start Server, so it is refused while a server is
    running or starting. Picking a device is refused with Compute Device CPU or
    the macOS Native type (system Metal device); clearing to automatic is
    allowed. The selection is validated against the probed list, or accepted as
    given without one.

    Args:
        uuid: Stable device UUID, from list_solver_gpus.
        index: CUDA device index, used when no uuid is given; -1 is automatic.
    """
    from ...core import gpu_devices
    from ...core.connection import DEVICE_CPU

    _, props = _get_connection_state()

    if index is not None and index > gpu_devices.MAX_DEVICE_INDEX:
        raise MCPError(
            f"index {index} is past {gpu_devices.MAX_DEVICE_INDEX}, the last "
            "device index a selection holds"
        )
    # The panel disables the picker while a server is up: the choice is read
    # at Start Server, so a change now would reach no run until the server is
    # stopped and started again.
    if com.is_server_running() or com.is_server_launching():
        raise MCPError(
            "Cannot change the solver GPU while the server is running: it is "
            "read at Start Server. Stop the server, choose, then start it."
        )

    if uuid is not None and not uuid.strip():
        raise MCPError(
            "uuid is empty; leave both uuid and index out to select automatically"
        )
    if uuid is not None:
        # A UUID is matched exactly, at the pick below and at Start Server, so
        # one stored with the spaces it was typed with would match no device
        # for ever and be reported as a selection the host cannot satisfy.
        uuid = uuid.strip()
        if index == gpu_devices.AUTOMATIC:
            raise MCPError(
                "index -1 is automatic and uuid names one device: pass one of "
                "them (the uuid wins when both are given, so -1 beside it "
                "would be stored as a device that has no index)"
            )
    # index -1 is automatic itself, the stored value of a cleared selection,
    # so it is the clear and not a device to pick: refused where a pick is.
    if uuid is None and (index is None or index == gpu_devices.AUTOMATIC):
        # AUTOMATIC (-1) sets no CUDA_VISIBLE_DEVICES. Index 0 is the first
        # GPU, a choice of one device rather than no choice.
        props.solver_gpu_index = gpu_devices.AUTOMATIC
        props.solver_gpu_uuid = ""
        return {"message": "Solver GPU selection cleared to automatic"}

    if props.server_type == "MAC_NATIVE" or props.native_device == DEVICE_CPU:
        raise MCPError(
            "No run would use a chosen GPU: "
            + ("the macOS Native solver runs on the system's Metal device"
               if props.server_type == "MAC_NATIVE" else
               "Compute Device is CPU (set_connection_settings native_device "
               "GPU first)")
        )

    if uuid is not None:
        device = gpu_devices.find_device_by_uuid(uuid)
        if device is None and gpu_devices.has_probed():
            raise MCPError(
                f"No GPU with uuid {uuid!r} on the solver host. "
                "Call refresh_solver_gpus, then list_solver_gpus."
            )
        resolved_index = device.index if device else (index if index is not None else 0)
        props.solver_gpu_index = resolved_index
        props.solver_gpu_uuid = uuid
    else:
        try:
            gpu_devices.validate_selection(index)
        except Exception as exc:
            raise MCPError(str(exc)) from exc
        device = gpu_devices.find_device(index)
        props.solver_gpu_index = index
        props.solver_gpu_uuid = device.uuid if device else ""

    return {
        "message": "Solver GPU selected",
        "selected_index": props.solver_gpu_index,
        "selected_uuid": props.solver_gpu_uuid or None,
    }


# ---------------------------------------------------------------------------
# Connection settings
# ---------------------------------------------------------------------------

# The connection's settings are every property of the scene's SSHState, read
# off its registration, except these, which another tool owns.
_CONNECTION_SETTINGS_ELSEWHERE = {
    # Every PropertyGroup carries one; it names nothing the connection uses.
    "name": None,
    # A connection profile file and its selected entry: list_profiles,
    # load_profile, save_profile and clear_profile_path with kind CONNECTION.
    "profile_path": "load_profile",
    "profile_selection": "load_profile",
    # The GPU on the solver host: list_solver_gpus and set_solver_gpu, which
    # validate the choice against the host's device list.
    "solver_gpu": "set_solver_gpu",
    "solver_gpu_index": "set_solver_gpu",
    "solver_gpu_uuid": "set_solver_gpu",
}

# The panel keeps these two editable while connected, outside the column a
# connection disables: the idle stop is applied at Start Server and the ping
# interval at once, by the property's own update.
_LIVE_CONNECTION_SETTINGS = ("server_idle_timeout", "ping_interval")

# Read when the server is spawned: editable offline, and on an SSH or Docker
# connection until a server is running. A native connection settles them when
# it is made, and its Start Server does not read them again.
_SERVER_START_SETTINGS = ("native_device", "native_gpu_backend")


def _native_connection() -> bool:
    """Whether the connection up is one of the natives."""
    return com.is_connected() and com.connection.type in NATIVE_BACKENDS


def _connection_settings(props) -> dict:
    """``{name: RNA property}`` of every connection setting this surface owns."""
    return {
        prop.identifier: prop
        for prop in props.bl_rna.properties
        if prop.identifier not in _CONNECTION_SETTINGS_ELSEWHERE
        and prop.identifier != "rna_type"
        and not prop.is_readonly
    }


def _connection_setting_lock(name: str) -> str | None:
    """Why the panel would not let *name* be changed right now, or None."""
    if name in _LIVE_CONNECTION_SETTINGS:
        return None
    if name in _SERVER_START_SETTINGS:
        if com.is_server_running() or com.is_server_launching():
            return (
                "it is read when the server starts, and a server is running; "
                "stop it first"
            )
        if com.is_connected() and not _native_connection():
            return None
    if com.is_connected():
        return "the connection is up; disconnect first"
    if com.is_connecting():
        return "a connection is being established"
    return None


def _setting_warnings(props) -> list[str]:
    """What the panel warns about the connection settings as they stand."""
    from ...core.connection import idle_stop_in_force, ping_outlasts_idle_stop
    from ...core import utils

    from ...ui.connection_ops import path_warnings
    from ...ui.main_panel import name_warning

    # The lines under the path fields and the Project Name field.
    warnings = path_warnings(props)
    name = get_addon_data(bpy.context.scene).state.project_name
    named = name_warning(name)
    if named is not None:
        warnings.append(named)
    response = com.response
    running = com.is_server_running()
    try:
        idle = idle_stop_in_force(props.server_idle_timeout, response,
                                  server_running=running)
    except ValueError as exc:
        warnings.append(str(exc))
        idle = None
    if idle is not None and ping_outlasts_idle_stop(idle, props.ping_interval):
        source = ("the connected server's idle stop"
                  if running and "idle_timeout_s" in response else "server_idle_timeout")
        warnings.append(
            f"ping_interval ({props.ping_interval} s) is not shorter than "
            f"{source} ({idle} s): a server "
            "would stop while Blender is connected, and Start Server refuses "
            "this pair"
        )
    if props.server_type == "WIN_NATIVE" and not utils.windows_long_paths_enabled():
        reached = utils.windows_path_too_long(
            utils.resolve_local_path(props.win_native_path), name)
        if reached is not None:
            warnings.append(
                f"win_native_path is too long: cache files reach {reached} "
                f"characters (Windows limit {utils.WINDOWS_MAX_PATH}). Use a "
                "shorter solver path, or enable Windows long paths"
            )
    return warnings


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_connection_settings
@mcp_handler
def get_connection_settings():
    """Report every connection setting the panel holds, with its value.

    Covers the Backend Communicator panel: server type, each type's host, user,
    key, ports, paths and container, and the jump host. Also Compute Device,
    GPU Backend, idle stop and ping interval.

    Each entry has the value, default, description, limits (number min and max,
    enum identifiers) and "editable". set_connection_settings enforces those
    limits. Uneditable ones carry "locked_because" (most settings while
    connected; Compute Device and GPU Backend while a server runs or a native
    connection is up).

    `warnings` are the panel's warning lines:

    - A path of the active server type with a character a path cannot hold
      (Connect refuses it).
    - A Project Name with a space or special character.
    - A Ping Interval not shorter than the idle stop.
    - On Windows, a Windows Native solver path too long for this project's
      cache files.

    Use set_solver_gpu for the GPU and the profile tools for profiles; neither
    is listed here.
    """
    _, props = _get_connection_state()
    from ..rna_bindings import property_report

    settings = {}
    for name, prop in sorted(_connection_settings(props).items()):
        report = property_report(props, prop)
        if report is None:
            continue
        reason = _connection_setting_lock(name)
        report["editable"] = reason is None
        if reason is not None:
            report["locked_because"] = reason
        settings[name] = report
    return {
        "settings": settings,
        "setting_count": len(settings),
        "warnings": _setting_warnings(props),
    }


# [node] connection
# [feature] tool:set_connection_settings
@mcp_handler
def set_connection_settings(settings: dict):
    """Set connection settings, as the Backend Communicator panel does.

    Writes any settings get_connection_settings reports, by name, without
    connecting. This includes native_device ("GPU" or "CPU") and GPU Backend,
    also set by `device` and `gpu_backend` on native connect tools and
    start_remote_server. This tool and load_profile set the SSH Command types'
    command. Only this tool sets the ping interval and server_idle_timeout.
    The latter is in seconds, 0 for never, applied at Start Server.

    The call writes nothing if it names an unknown setting, a wrong type, an
    out-of-limit number or unknown enum identifier. Changing a locked setting
    also writes nothing. Connection fields lock while connected or connecting.
    Compute Device and GPU Backend lock while a server runs or native
    connection is up.

    A value the panel warns about is written and returned under "warnings". A
    ping interval not shorter than the idle stop is one; Start Server refuses
    it.

    Enum values ignore case and surrounding spaces.

    Args:
        settings: Dict of setting name -> value.
    """
    from ..rna_bindings import (
        canonical_property_value,
        offered_enum_identifiers,
        stored_equal,
        value_refusal,
    )

    if not settings:
        raise MCPError("settings cannot be empty")
    _, props = _get_connection_state()
    known = _connection_settings(props)
    settings = {
        name: canonical_property_value(known[name], value) if name in known else value
        for name, value in settings.items()
    }
    # JSON does not tell 22.0 from 22, so a whole number sent as a float is
    # that integer, as it is for every integer argument of every tool.
    settings = {
        name: int(value)
        if name in known and known[name].type == "INT"
        and type(value) is float and value.is_integer() else value
        for name, value in settings.items()
    }
    unknown = sorted(name for name in settings if name not in known)
    if unknown:
        owned = sorted(
            name for name in unknown if _CONNECTION_SETTINGS_ELSEWHERE.get(name)
        )
        hint = "".join(
            f" {name} is set with {_CONNECTION_SETTINGS_ELSEWHERE[name]}."
            for name in owned
        )
        raise MCPError(
            f"No connection setting {', '.join(unknown)}.{hint} The settings "
            f"are: {', '.join(sorted(known))}."
        )

    expected = {"BOOLEAN": (bool,), "INT": (int,), "FLOAT": (int, float),
                "STRING": (str,), "ENUM": (str,)}
    unchanged = set()
    for name, value in settings.items():
        prop = known[name]
        kinds = expected.get(prop.type, ())
        if isinstance(value, bool) and prop.type != "BOOLEAN":
            kinds = ()
        if not isinstance(value, kinds):
            raise MCPError(
                f"{name} takes a {prop.type.lower()}, got {value!r}"
            )
        refusal = value_refusal(prop, name, value)
        if refusal is not None:
            raise MCPError(refusal)
        if prop.type == "ENUM":
            offered = offered_enum_identifiers(prop)
            if value not in offered:
                raise MCPError(
                    f"{name} accepts {', '.join(offered)}, got {value!r}"
                )
        # A value the setting already holds changes nothing, so no lock
        # refuses it, and it is not written again.
        if stored_equal(props, name, value):
            unchanged.add(name)
        elif reason := _connection_setting_lock(name):
            raise MCPError(f"Cannot change {name}: {reason}")

    # The type first, so a path or port written beside it lands on the type
    # it belongs to whatever order the caller gave.
    for name in sorted(set(settings) - unchanged, key=lambda n: n != "server_type"):
        setattr(props, name, settings[name])

    warnings = _setting_warnings(props)
    return {
        "message": f"Updated {len(settings) - len(unchanged)} connection settings",
        "settings": {name: getattr(props, name) for name in sorted(settings)},
        "warnings": warnings,
    }


# ---------------------------------------------------------------------------
# Solver builds and the server process
# ---------------------------------------------------------------------------


def _kill_report(report) -> dict | None:
    """A ``KillReport`` as JSON, or None when there is none."""
    if report is None:
        return None
    return {
        "where": report.where,
        "port": report.port,
        "killed": list(report.killed),
        "survivors": list(report.survivors),
        "error": report.error or None,
        "checked": report.checked,
        "nothing_found": report.nothing_found,
        "description": report.describe(),
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:list_solver_builds
@mcp_handler
def list_solver_builds():
    """List the solver builds the connection can run, per Compute Device.

    Compute Device and, with several GPU builds, GPU Backend pick the build
    directory. Answers as the connection panel does, for the scene's server
    type.

    Native types (LINUX_NATIVE, WIN_NATIVE, MAC_NATIVE) read this machine's
    Solver Path, resolved to its root as Connect does. SSH and Docker use the
    listing from connect time, so they need a connection; refresh_solver_gpus
    re-asks the host.

    - `builds`: GPU and CPU to the server each would run, or null when none.
    - `gpu_backends`: GPU build backend (cuda, rocm, metal; "" if unmarked) to
      server.
    - `device`, `gpu_backend`: the scene's selection.
    - `selection_refused`: the Connect or Start Server refusal for it, or null.
    """
    from ...core import remote_builds
    from ...core.connection import (
        DEVICE_CPU,
        DEVICE_GPU,
        native_path_check,
        native_resolvers,
        remote_gpu_builds,
        remote_not_found_message,
        remote_server_binary,
    )
    from ...core.utils import resolve_local_path
    from ...ui.connection_ops import (
        NATIVE_PATH_FIELDS,
        REMOTE_SERVER_TYPES,
        SERVER_TYPE_BACKENDS,
    )

    props = get_addon_data(bpy.context.scene).ssh_state
    server_type = props.server_type
    device, gpu_backend = props.native_device, props.native_gpu_backend
    answer = {
        "server_type": server_type,
        "device": device,
        "gpu_backend": gpu_backend,
    }
    if server_type in NATIVE_PATH_FIELDS:
        backend_type = SERVER_TYPE_BACKENDS[server_type]
        resolver, _, builds, resolve_root = native_resolvers(backend_type)
        path = resolve_local_path(getattr(props, NATIVE_PATH_FIELDS[server_type]) or "")
        path = trim_root(path)
        root = (resolve_root(path) or path) if path else ""
        if not root:
            raise MCPError(
                f"The {server_type} Solver Path is empty; set it with "
                f"connect_{backend_type}, which takes the path"
            )
        answer.update({
            "location": "local",
            "root": root,
            "probed": True,
            "probe_error": None,
            "builds": {d: resolver(root, d) for d in (DEVICE_GPU, DEVICE_CPU)},
            "gpu_backends": dict(builds(root)),
            "selection_refused": native_path_check(backend_type, root, device, gpu_backend),
        })
        return answer
    if server_type not in REMOTE_SERVER_TYPES:
        raise MCPError(f"Server type {server_type} has no solver builds to list")
    if not com.is_connected():
        raise MCPError(
            "A remote solver host is asked which builds it holds when the "
            "connection is made; connect first"
        )
    error = remote_builds.probe_error() or None
    probed = remote_builds.has_probed()
    root = remote_builds.probed_root() if probed else None
    listing = remote_builds.cached_builds() if probed else None
    answer.update({
        "location": "remote",
        "root": root,
        "probed": probed,
        "probe_error": error,
        "builds": (
            {d: remote_server_binary(root, listing, d) for d in (DEVICE_GPU, DEVICE_CPU)}
            if probed and error is None else None
        ),
        "gpu_backends": (dict(remote_gpu_builds(root, listing))
                         if probed and error is None else None),
        # A failed listing is the refusal Start Server gives (it names the
        # probe's failure), not "no solver under ''" judged on an empty one.
        "selection_refused": (
            error if error is not None
            else remote_not_found_message(
                root, listing, device, gpu_backend,
                "Container Path" if server_type.startswith("DOCKER") else "Remote Path")
            if probed else None
        ),
    })
    return answer


# [feature] tool:force_terminate_server
@mcp_handler
def force_terminate_server():
    """End the ppf-cts-server process on the configured port, whether or not
    this add-on started it.

    The Force Terminate Process button.

    - Disconnected, native type: kills the loopback listener at once, resets
      the connection state and returns `kill_report`. This clears a Connect
      refused because an earlier session's server holds the port. A kill that
      cannot tell or leaves the server running fails the call.
    - Connected, any type: kills through the connection, which stays up, and
      returns once started. Read `server_running`, `kill_report` and any
      `error` from get_remote_status.

    Only the server ends: a simulation on a Linux or macOS host continues, and
    the next server reports it.

    Refused during a transfer, connection attempt, server start or stop, or
    other abortable operation. Refused for a remote type with no connection.
    """
    from ...ui.connection_ops import force_terminate_refusal, terminate_local_server

    reason = force_terminate_refusal(bpy.context)
    if reason is not None:
        raise MCPError(f"Cannot force terminate the server: {reason}")
    if com.is_connected():
        # The button's own path: the kill runs on the worker thread, and the
        # operator's modal reports the outcome in the panel when it lands.
        status = bpy.ops.solver.force_terminate_port()
        if "CANCELLED" in status:
            raise MCPError(
                "Cannot force terminate the server: the connection is busy, "
                "try again"
            )
        return {
            "message": "Server kill initiated through the connection",
            "connected": True,
        }
    report = terminate_local_server(bpy.context)
    # What the connected kill reports as an error: the port could not be
    # inspected, or the server is still there.
    if not report.checked or report.survivors or report.error:
        raise MCPError(
            f"The server was not ended: {report.describe()} (the connection "
            "state was reset, as disconnect resets it)"
        )
    return {
        "message": report.describe(),
        "connected": False,
        "kill_report": _kill_report(report),
    }
