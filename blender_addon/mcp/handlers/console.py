# License: GPL-3.0-or-later
"""Console and status handlers."""

from ...core.client import communicator as com
from ...core import services
from ...models.console import console
from ..decorators import (
    MCPError,
    mcp_handler,
)


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_console_lines
@mcp_handler
def get_console_lines():
    """Get current console text lines."""
    import bpy  # pyright: ignore

    # What earlier calls of this tick wrote is still queued: the console's
    # timer flushes before it runs the tool calls, not between them.
    console.process_messages()
    # Read, never created: a console nothing has written to has no lines, and
    # making its text block would write the file.
    console_text = bpy.data.texts.get(console.console_name)
    lines = [] if console_text is None else [line.body for line in console_text.lines]
    # Every message ends with a newline, so the text's last line is the empty
    # one the cursor is on, not a line of the console.
    if lines and not lines[-1]:
        lines.pop()
    return {"console_lines": lines, "line_count": len(lines)}


# [node] none: a query; it changes nothing, so a step of it would do nothing
# [feature] tool:get_latest_error
@mcp_handler
def get_latest_error():
    """Get latest error from both local and remote.

    `local_error` is the add-on's error (such as a failed connection).
    `remote_error` is the server's (such as a refused Transfer or solver
    crash). `prepare_refusal` is why the latest Transfer, Update Params, Run
    or Resume sent nothing because preparing the scene was refused; it stays
    until the next one. Each is null when none; `has_errors` is true if any
    is set. get_remote_status adds `violations` and crash kind.
    """
    from ...core import encode_progress

    local_error = com.error
    remote_error = com.server_error
    refusal = encode_progress.last_refusal()

    return {
        "local_error": local_error if local_error else None,
        "remote_error": remote_error if remote_error else None,
        "prepare_refusal": refusal or None,
        "has_errors": bool(local_error or remote_error or refusal),
    }


# [feature] tool:show_console
@mcp_handler
def show_console():
    """Show the add-on console in a Blender window, as the panel's Show Console
    does.

    Shows the console in a Text Editor, scrolled to its end. Creates the text
    block if missing, and opens a window if none shows it. Refused under
    --background. get_console_lines reads the lines.
    """
    services.show_console()
    return "Console window shown"


# [feature] tool:set_console_log_path
@mcp_handler
def set_console_log_path(log_file_path: str):
    """Set the file the add-on console is also written to, as Console Log
    Export does in the Debug panel.

    Later console lines are appended, creating the folder if missing. An empty
    string stops file logging. Refused if the path is a folder, lies under a
    file, is unwritable or relative. A leading "~" or "//" is not expanded,
    so such a path is refused. Later write failures are reported in the
    console.

    Args:
        log_file_path: Path of the log file, or "" to stop logging to a file.
    """
    import bpy  # pyright: ignore

    from ...models.console import log_path_refusal
    from ...models.groups import get_addon_data

    reason = log_path_refusal(log_file_path)
    if reason:
        raise MCPError(reason)

    state = get_addon_data(bpy.context.scene).state
    state.log_file_path = log_file_path
    return {
        "message": (
            f"The console is also written to {state.log_file_path}"
            if state.log_file_path else "Console file logging is off"
        ),
        "log_file_path": state.log_file_path,
    }


# [feature] tool:set_console_max_lines
@mcp_handler
def set_console_max_lines(max_console_lines: int):
    """Set how many lines the add-on console keeps, as Max Console Lines does.

    Older lines are dropped, which bounds get_console_lines. Out-of-limit
    counts are refused, not clamped.

    Args:
        max_console_lines: Lines to keep, 8 to 10000.
    """
    import bpy  # pyright: ignore

    from ...models.groups import get_addon_data

    state = get_addon_data(bpy.context.scene).state
    state.max_console_lines = max_console_lines
    return {
        "message": f"The console keeps {state.max_console_lines} lines",
        "max_console_lines": int(state.max_console_lines),
    }
