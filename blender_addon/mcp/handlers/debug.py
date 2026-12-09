# License: GPL-3.0-or-later
"""Debug and testing handlers (commands, data transfer tests, git, compile)."""

import os

import bpy  # pyright: ignore

from ...core.client import communicator as com
from ...core import services
from ...models.groups import get_addon_data
from ..decorators import (
    MCPError,
    debug_handler,
    mcp_handler,
)


@mcp_handler
def debug_data_send(data_size_mb: int = 1):
    """Send test data to remote server for debugging data transfer.

    Args:
        data_size_mb: Size of test data in megabytes (default: 1MB)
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


@mcp_handler
def debug_data_receive():
    """Receive test data from remote server and verify integrity.

    Call after debug_data_send, to test the round trip. Returns once the
    download has started; get_debug_operation_results reports whether the
    data received matches what was sent.
    """
    from ...ui.debug_ops import DEBUG_OT_DataReceive

    _require_poll(DEBUG_OT_DataReceive, "receive test data")
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.data_receive()
    return {"message": "Test data receive initiated"}


@debug_handler
def execute_server_command(server_script: str):
    """Execute a server command/script.

    Args:
        server_script: Server script command to execute
    """
    from ...ui.debug_ops import DEBUG_OT_ExecuteServer

    _require_poll(DEBUG_OT_ExecuteServer, "execute server command")
    # The button runs the script the field holds.
    get_addon_data(bpy.context.scene).state.server_script = server_script
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.execute_server()
    return {
        "message": "Server command execution initiated",
        "server_script": server_script,
    }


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

    Returns once the command has been sent; get_shell_command_result reports
    its exit code and output once it has run, which also go to the console.
    No other request runs until the command ends, and abort_operation does not
    end it; disconnect stops waiting for it and leaves it running on the host.

    Args:
        shell_command: Shell command to execute
        use_shell: Run the command through a shell, so pipes, redirects and
            variables work. Off, its words are run as one program and its
            arguments. An SSH connection's login shell reads the line either
            way, and over Docker over SSH a command that starts with "docker"
            then runs on the SSH host rather than in the container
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


@debug_handler
def git_pull_remote():
    """Pull the latest changes from the Git repository on remote server."""
    services.git_pull()
    return {
        "message": "Git pull on remote server initiated",
    }


@debug_handler
def compile_project():
    """Compile the project on remote server."""
    services.compile_project()
    return {
        "message": "Project compilation initiated",
    }


@debug_handler
def delete_log_file(log_file_path: str):
    """Delete the specified log file.

    The console log destination is left as it is: set_console_log_path sets
    it. A log still being written to is created again by the next message.

    Args:
        log_file_path: Path to the log file to delete
    """
    services.delete_log(log_file_path)
    return {
        "message": f"Log file deleted: {log_file_path}",
        "log_file_path": log_file_path,
    }


@debug_handler
def git_pull_local():
    """Pull the latest changes from the local Git repository.

    Returns once the pull has started; get_debug_operation_results reports
    how it ended. Refused while an earlier pull is still running.
    """
    # Use bpy.ops for the modal subprocess loop
    bpy.ops.debug.git_pull_local()
    return {
        "message": "Local git pull initiated",
    }


def _require_poll(op_cls, action: str) -> None:
    """Refuse unless the debug operator's own poll would let its button run."""
    if not op_cls.poll(bpy.context):
        raise MCPError(f"Cannot {action}: operator conditions not met")


@debug_handler
def debug_transfer_without_build():
    """Upload the scene's data and parameters without starting a build.

    The debug panel's Transfer without Build: what transfer_data uploads,
    with no scene build on the server afterwards, so build_remote_scene can
    build it later. Data already on the server is deleted first. Needs a
    running server, idle, and a scene with something to simulate, with no
    bake or deformation capture running. Returns
    once the upload has started; poll get_remote_status.
    """
    from ...ui.debug_ops import DEBUG_OT_TransferWithoutBuild
    from ...ui.dynamics.static_deform_ops import scene_job_refusal

    reason = scene_job_refusal()
    if reason:
        raise MCPError(f"Cannot transfer without a build: {reason}")
    _require_poll(DEBUG_OT_TransferWithoutBuild, "transfer without a build")
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.transfer_without_build()
    return {
        "message": "Transfer without build initiated",
        "current_status": com.info.status.value,
    }


@debug_handler
def build_remote_scene():
    """Build the scene the server already holds, without uploading it again.

    The debug panel's Build. Needs a running server holding uploaded data
    and waiting for a build, or one already built (which builds again).
    Returns once the build has started; poll get_remote_status until it is no
    longer building, and read `error` and `violations` there for a refusal.
    """
    from ...ui.debug_ops import DEBUG_OT_Build

    _require_poll(DEBUG_OT_Build, "build")
    # Use bpy.ops for the modal timer loop
    bpy.ops.debug.build()
    return {
        "message": "Build initiated",
        "current_status": com.info.status.value,
    }


@debug_handler
def run_uuid_migration():
    """Move legacy name-based add-on data to UUID-based identification.

    The debug panel's Run UUID Migration: data saved by an add-on old enough
    to identify objects by name (groups, pins, merge pairs) is rewritten to
    name them by the UUID each object carries, so a rename no longer breaks
    them. Loading such a file runs this on its own; this runs it again on
    demand. Returns the migration's own summary.
    """
    status = bpy.ops.debug.run_uuid_migration()
    state = get_addon_data(bpy.context.scene).state
    if "FINISHED" not in status:
        raise MCPError(f"UUID migration did not complete ({', '.join(sorted(status))})")
    return {"message": state.uuid_migration_result or "UUID migration ran"}


@debug_handler
def render_animation(overwrite: bool = False):
    """Render the scene's frame range one frame at a time, as Debug Render does.

    Each frame is set first and rendered after, so a rod's curve playback is
    applied before the render reads the scene, which Blender's own Render
    Animation does not guarantee. Frames go where Render Animation would
    write them (the scene's output path, per frame). The render continues on
    a timer after this returns; poll get_render_animation_status, and stop it
    with stop_render_animation.

    Frame files already at those paths are deleted before rendering starts,
    which the panel asks before doing; this is refused while any exist unless
    `overwrite` is true, and the refusal says how many. A video output
    format is refused: each frame is written as an image of its own.

    Args:
        overwrite: Delete existing frame files at the output paths and render
    """
    from ...ui.debug_ops import (
        DEBUG_OT_RenderAnimation,
        _expected_frame_paths,
        render_anim_refusal,
    )

    if not DEBUG_OT_RenderAnimation.poll(bpy.context):
        raise MCPError(
            "A Debug Render is already running; poll get_render_animation_status, "
            "or stop it with stop_render_animation"
        )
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
    # A path the operator could not delete (it says so in the console) is
    # still there; the first frame is rendered only on a later timer tick.
    kept = [p for p in existing if os.path.exists(p)]
    return {
        "message": "Debug Render started",
        "frames_total": int(get_render_anim_progress()[1]),
        "deleted_frame_files": len(existing) - len(kept),
        "undeleted_frame_files": kept,
    }


@debug_handler
def stop_render_animation():
    """Stop a running Debug Render after the frame in flight.

    The frame being rendered finishes, then the render halts and the scene
    returns to the frame and output path it had. Refused when no Debug Render
    is running.
    """
    from ...ui.debug_ops import DEBUG_OT_StopRender

    if not DEBUG_OT_StopRender.poll(bpy.context):
        raise MCPError("No Debug Render is running, so there is nothing to stop")
    bpy.ops.debug.stop_render_animation()
    return {"message": "Debug Render stop requested; the frame in flight finishes first"}


@debug_handler
def get_render_animation_status():
    """Report whether a Debug Render is running and how far it has got.

    `frames_done` and `frames_total` count frames; `current_frame` is the
    scene frame being rendered. All three are zero when no render runs.
    `last_run` is how the last render of this Blender session ended, null
    before one has: `outcome` ("finished", "stopped" or "failed"), its
    `frames_done` of `frames_total`, and for a failed one `error`, what
    Blender refused (a scene with no camera, for one).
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


@debug_handler
def get_debug_operation_results():
    """Report the outcomes the Debug panel shows only in Blender's status bar.

    `data_receive` is the last debug_data_receive or Data Receive: null until
    one finished, else `matches` (the data equals what was sent) and `error`
    (why nothing arrived, or "").
    `local_git_pull` is the last git_pull_local or local Git Pull button:
    null until one started, else `running`, `exit_code` (null while running,
    and when it was killed at the timeout) and `error`.
    """
    from ...ui.debug_ops import debug_results

    return {
        "data_receive": debug_results["data_receive"],
        "local_git_pull": debug_results["local_git_pull"],
    }


@debug_handler
def get_shell_command_result():
    """Report the last shell command's exit code and output.

    The command execute_shell_command, git_pull_remote or compile_project
    last ran on the solver host, as the backend returned it: `exit_code`,
    and `stdout` and `stderr` as lists of lines. Null fields until a command
    has finished on the open connection (disconnect drops the last one);
    `busy` is true while one may still be running.
    """
    output = com.exec_output
    return {
        "exit_code": None if output is None else output.get("exit_code"),
        "stdout": None if output is None else list(output.get("stdout") or []),
        "stderr": None if output is None else list(output.get("stderr") or []),
        "busy": bool(com.busy()),
    }
