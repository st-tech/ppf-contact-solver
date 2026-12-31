# License: GPL-3.0-or-later
"""Debug and testing handlers (commands, data transfer tests, git, compile)."""

import os

import bpy  # pyright: ignore

from ...core.client import communicator as com
from ...core import services
from ...models.groups import get_addon_data
from ._helpers import same_path
from ..decorators import (
    MCPError,
    debug_handler,
    mcp_handler,
)


# [feature] tool:debug_data_send
@mcp_handler
def debug_data_send(data_size_mb: int = 1):
    """Send test data to remote server for debugging data transfer.

    Returns once the upload starts. Poll get_remote_status until
    `current_status` stops sending; `error` there reports failure. Then check
    with debug_data_receive.

    Args:
        data_size_mb: Size of test data in megabytes (default: 1MB).
    """
    from ...ui.debug_ops import DEBUG_OT_DataSend

    _require_poll(DEBUG_OT_DataSend, "send test data")
    # The button sends the size the field holds.
    get_addon_data(bpy.context.scene).state.data_size = data_size_mb
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.data_send()
    return {
        "message": f"Test data send initiated ({data_size_mb}MB)",
        "data_size_mb": data_size_mb,
    }


# [feature] tool:debug_data_receive
@mcp_handler
def debug_data_receive():
    """Receive test data from remote server and verify integrity.

    Refused until debug_data_send ran on this connection. Returns once the
    download starts; get_debug_operation_results reports whether the data
    matches.
    """
    from ...ui.debug_ops import DEBUG_OT_DataReceive, sent_test_data

    if com.is_server_running() and sent_test_data() is None:
        raise MCPError(
            "Cannot receive test data: none was sent on this connection; "
            "call debug_data_send first"
        )
    _require_poll(DEBUG_OT_DataReceive, "receive test data")
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.data_receive()
    return {"message": "Test data receive initiated"}


# [feature] tool:execute_server_command
@debug_handler
def execute_server_command(server_script: str):
    """Execute a server command/script.

    Returns once the query is sent. The answer is written to the console
    (get_console_lines) between two "------" lines.

    Args:
        server_script: The query as "--key value" pairs, for example
            "--request list". A word that is no key's value, or a key with no
            value, is refused. Empty sends a query with no keys.
    """
    from ...ui.debug_ops import DEBUG_OT_ExecuteServer, parse_server_script

    # The button sends the words that form "--key value" pairs and says
    # nothing of the others; a call that reports the command sent refuses
    # what would not be.
    _query, dropped = parse_server_script(server_script)
    if dropped:
        raise MCPError(
            "server_script is --key value pairs; these words would not be "
            f"sent: {', '.join(dropped)}"
        )
    _require_poll(DEBUG_OT_ExecuteServer, "execute server command")
    # The button runs the script the field holds.
    get_addon_data(bpy.context.scene).state.server_script = server_script
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.execute_server()
    return {
        "message": "Server command execution initiated",
        "server_script": server_script,
    }


# [feature] tool:execute_shell_command
@debug_handler(
    annotations={
        "readOnlyHint": False,
        "destructiveHint": True,
        "idempotentHint": False,
        "openWorldHint": True,
    }
)
def execute_shell_command(shell_command: str, use_shell: bool = True):
    """Execute a shell command on remote server.

    Returns once sent. get_shell_command_result reports exit code and output,
    which also go to the console. No other request runs until it ends.
    abort_operation does not end it; disconnect stops waiting and leaves it
    running.

    Args:
        shell_command: Shell command to execute.
        use_shell: Run through a shell, so pipes, redirects and variables work.
            Off, the words run as one program and its arguments. An SSH login
            shell reads the line either way. Over Docker over SSH with this
            off, a command starting with "docker" runs on the SSH host, not
            in the container.
    """
    # What the panel's button refuses: an empty command, no connection, or a
    # command or transfer already running. A refused call writes nothing.
    command = shell_command.strip()
    if not command:
        raise MCPError("Cannot execute: the shell command is empty")
    services.execute_shell(command, shell=use_shell)
    state = get_addon_data(bpy.context.scene).state
    state.shell_command = shell_command
    state.use_shell = use_shell
    return {
        "message": "Shell command execution initiated",
        "shell_command": shell_command,
        "use_shell": use_shell,
    }


# [feature] tool:git_pull_remote
@debug_handler
def git_pull_remote():
    """Pull the latest changes from the Git repository on remote server.

    Returns once sent; get_shell_command_result reports exit code and output.
    """
    services.git_pull()
    return {
        "message": "Git pull on remote server initiated",
    }


# [feature] tool:compile_project
@debug_handler
def compile_project():
    """Compile the project on remote server.

    Returns once sent; get_shell_command_result reports exit code and output.
    """
    services.compile_project()
    return {
        "message": "Project compilation initiated",
    }


# [feature] tool:delete_log_file
@debug_handler
def delete_log_file(log_file_path: str):
    """Delete the console log file, as the Debug panel's Delete Log does.

    Refuses any path other than the Console Log Export field's
    (set_console_log_path), and an empty field. The field is left as is, and
    the next message recreates an active log.

    Args:
        log_file_path: The path the Console Log Export field holds, as
            set_console_log_path set it.
    """
    held = get_addon_data(bpy.context.scene).state.log_file_path
    if not held:
        raise MCPError(
            "No console log file is set, so there is nothing to delete; "
            "set_console_log_path sets one"
        )
    if not same_path(log_file_path, held):
        raise MCPError(
            f"log_file_path is not the console log file, which is {held!r}; "
            "Delete Log deletes that file only"
        )
    services.delete_log(held)
    return {
        "message": f"Log file deleted: {log_file_path}",
        "log_file_path": log_file_path,
    }


# [feature] tool:git_pull_local
@debug_handler
def git_pull_local():
    """Pull the latest changes from the local Git repository.

    Returns once started; get_debug_operation_results reports the result.
    Refused while an earlier pull runs.
    """
    from ...ui.debug_ops import DEBUG_OT_GitPullLocal

    if not DEBUG_OT_GitPullLocal.poll(bpy.context):
        raise MCPError(
            "A local git pull is still running; get_debug_operation_results "
            "reports when it ends"
        )
    # Use bpy.ops for the modal subprocess loop
    bpy.ops.debug.git_pull_local()
    return {
        "message": "Local git pull initiated",
    }


def _require_poll(op_cls, action: str, statuses=(), needs=()) -> None:
    """Refuse unless the debug operator's own poll would let its button run,
    naming the cause the way the Solver tools do."""
    from .simulation import _status_detail, poll_cause

    if not op_cls.poll(bpy.context):
        cause = poll_cause(op_cls, statuses, needs)
        detail = _status_detail(advice=not cause)
        if cause:
            raise MCPError(f"Cannot {action}: {cause} ({detail})")
        raise MCPError(
            f"Cannot {action}: the panel's button for it is greyed out in "
            f"this state ({detail})"
        )


# [feature] tool:debug_transfer_without_build
@debug_handler
def debug_transfer_without_build():
    """Upload the scene's data and parameters without starting a build.

    Uploads what transfer_data does; build_remote_scene can build later. Data
    of an already built project, simulated frames included, is deleted first,
    after the scene encodes. What transfer_data refuses is refused here with
    nothing deleted.

    Needs an idle running server, a scene with something to simulate, and no
    bake or deformation capture. Returns once the delete or upload starts; poll
    get_remote_status.
    """
    from ...ui.debug_ops import DEBUG_OT_TransferWithoutBuild
    from ...ui.dynamics.static_deform_ops import scene_job_refusal

    reason = scene_job_refusal()
    if reason:
        raise MCPError(f"Cannot transfer without a build: {reason}")
    _require_poll(DEBUG_OT_TransferWithoutBuild, "transfer without a build")
    from .simulation import _press_staged

    return _press_staged(
        bpy.ops.debug.transfer_without_build, "debug_transfer_without_build",
        lambda: {
            "message": "Transfer without build initiated",
            "current_status": com.info.status.value,
        },
        pressed="INVOKE_DEFAULT")


# [feature] tool:build_remote_scene
@debug_handler
def build_remote_scene():
    """Build the scene the server already holds, without uploading it again.

    Needs a running server with uploaded data awaiting a build, or already
    built (rebuilds). Returns once started. Poll get_remote_status until
    building ends; `error` and `violations` there report a refusal.
    """
    from ...ui.debug_ops import DEBUG_OT_Build

    _require_poll(DEBUG_OT_Build, "build",
                  statuses=("WAITING_FOR_BUILD", "READY", "RESUMABLE"))
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.build()
    return {
        "message": "Build initiated",
        "current_status": com.info.status.value,
    }


# [feature] tool:run_uuid_migration
@debug_handler
def run_uuid_migration():
    """Move legacy name-based add-on data to UUID-based identification.

    Rewrites old name-based groups, pins and merge pairs to object UUIDs, so
    renames no longer break them. Loading such a file already does this.
    Returns the migration's summary.
    """
    status = bpy.ops.debug.run_uuid_migration()
    state = get_addon_data(bpy.context.scene).state
    if "FINISHED" not in status:
        raise MCPError(f"UUID migration did not complete ({', '.join(sorted(status))})")
    return {"message": state.uuid_migration_result or "UUID migration ran"}


# [feature] tool:render_animation
@debug_handler
def render_animation(overwrite: bool = False):
    """Render the scene's frame range one frame at a time, as Debug Render does.

    Each frame is set before rendering, so rod curve playback applies, unlike
    Blender's Render Animation. Frames go to the scene's output path. It runs
    on a timer after return: poll get_render_animation_status, stop with
    stop_render_animation.

    Existing frame files are deleted once the first frame renders (none if no
    frame is written). Refused while any exist unless `overwrite` is true; the
    refusal says how many. `existing_frame_files` reports the count, and
    get_render_animation_status what was deleted.

    Refused for a video output format, and during a bake, deformation capture,
    scene encode, Resolve Intersections run, fetch or simulation. While
    rendering, objects cannot leave groups, and Run, Resume and Fetch All are
    refused. The render fails if another scene becomes active.

    Args:
        overwrite: Render over existing frame files at the output paths and
            delete the rest of them.
    """
    from ...ui.debug_ops import (
        _expected_frame_paths,
        is_render_anim_running,
        render_anim_refusal,
    )

    from ...ui.debug_ops import render_start_refusal

    if is_render_anim_running():
        raise MCPError(
            "A Debug Render is already running; poll get_render_animation_status, "
            "or stop it with stop_render_animation"
        )
    # The button's own refusal: a bake, a capture or an encode steps the frame
    # as well, and the one that ends last would leave the frame it found; a
    # fetch or a running simulation rewrites the caches it would play.
    busy = render_start_refusal()
    if busy:
        raise MCPError(busy)
    reason = render_anim_refusal(bpy.context.scene)
    if reason:
        raise MCPError(reason)
    existing = [p for p in _expected_frame_paths(bpy.context) if os.path.exists(p)]
    if existing and not overwrite:
        raise MCPError(
            f"{len(existing)} frame file(s) already exist at the output paths "
            f"(the first is {existing[0]}); pass overwrite true to delete them "
            "and render"
        )
    from ...ui.debug_ops import get_render_anim_progress

    bpy.ops.debug.render_animation("EXEC_DEFAULT")
    return {
        "message": "Debug Render started",
        "frames_total": int(get_render_anim_progress()[1]),
        "existing_frame_files": len(existing),
    }


# [feature] tool:stop_render_animation
@debug_handler
def stop_render_animation():
    """Stop a running Debug Render after the frame in flight.

    The scene returns to its previous frame and output path. Refused when no
    Debug Render runs.
    """
    from ...ui.debug_ops import DEBUG_OT_StopRender

    if not DEBUG_OT_StopRender.poll(bpy.context):
        raise MCPError("No Debug Render is running, so there is nothing to stop")
    bpy.ops.debug.stop_render_animation()
    return {"message": "Debug Render stop requested; the frame in flight finishes first"}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_render_animation_status
@debug_handler
def get_render_animation_status():
    """Report whether a Debug Render is running and how far it has got.

    `frames_done`, `frames_total` and `current_frame` (scene frame) are zero
    when idle. `last_run` is null until a render ends, and again after a file load.
    Otherwise:

    - `outcome`: "finished", "stopped" or "failed".
    - `frames_done`, `frames_total`.
    - `error`: what Blender refused, on failure (such as no camera).
    - `deleted_frame_files`: count of earlier files deleted.
    - `undeleted_frame_files`: those it could not delete.
    """
    from ...ui.debug_ops import (
        get_render_anim_progress,
        is_render_anim_running,
        last_render_run,
    )

    done, total, current = get_render_anim_progress()
    return {
        "running": bool(is_render_anim_running()),
        "frames_done": int(done),
        "frames_total": int(total),
        "current_frame": int(current),
        "last_run": last_render_run(),
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_debug_operation_results
@debug_handler
def get_debug_operation_results():
    """Report the outcomes the Debug panel shows only in Blender's status bar.

    `data_receive` is the last debug_data_receive or Data Receive on this
    connection, null until one finishes (disconnect drops it). It has `matches`
    (data equals what was sent) and `error` (why nothing arrived, or "").

    `local_git_pull` is the last git_pull_local or local Git Pull, null until
    started. It has `running`, `exit_code` (null while running or after timeout
    kill) and `error`.
    """
    from ...ui.debug_ops import data_receive_result, local_git_pull_result

    return {
        "data_receive": data_receive_result(),
        "local_git_pull": local_git_pull_result(),
    }


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_shell_command_result
@debug_handler
def get_shell_command_result():
    """Report the last shell command's exit code and output.

    For execute_shell_command, git_pull_remote and compile_project:
    `exit_code`, and `stdout` and `stderr` as line lists. Fields are null until
    a command finishes on this connection (disconnect drops it). `busy` is true
    while one may still run.
    """
    output = com.exec_output
    return {
        "exit_code": None if output is None else output.get("exit_code"),
        "stdout": None if output is None else list(output.get("stdout") or []),
        "stderr": None if output is None else list(output.get("stderr") or []),
        "busy": bool(com.busy()),
    }
