# License: GPL-3.0-or-later
"""Console and status handlers."""

from ...core.client import communicator as com
from ...core import services
from ...models.console import console
from ..decorators import (
    MCPError,
    mcp_handler,
)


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
    return {"console_lines": lines, "line_count": len(lines)}


@mcp_handler
def get_latest_error():
    """Get latest error from both local and remote.

    `local_error` is the add-on's own error text, such as a failed connection
    attempt, and `remote_error` the server's error text, such as a refused
    Transfer or a solver crash; each is null when there is none, and
    `has_errors` is true when either is set. get_remote_status carries the
    server's side with its `violations` and crash kind.
    """
    local_error = com.error
    remote_error = com.server_error

    return {
        "local_error": local_error if local_error else None,
        "remote_error": remote_error if remote_error else None,
        "has_errors": bool(local_error or remote_error),
    }


@mcp_handler
def show_console():
    """Show the add-on console in a Blender window, as the panel's Show Console
    does.

    The console is a Text Editor window showing the console's text block,
    scrolled to its last lines; a window already showing it is only scrolled.
    The text block is created if the console never wrote anything, and a new
    window opens where none shows it. Refused when Blender runs with
    --background, which has no window. Read the lines themselves with
    get_console_lines.
    """
    services.show_console()
    return "Console window shown"


@mcp_handler
def set_console_log_path(log_file_path: str):
    """Set the file the add-on console is also written to, as Console Log
    Export does in the Debug panel.

    Every later console line is appended to the file, whose folder is created
    if it is missing. An empty string stops the file logging, as the panel's
    clear button does. Refused when no line could be appended there, for the
    reason the panel shows under the field: the path is a folder, lies under a
    file, cannot be written, is not absolute (a leading "~" is not expanded),
    or starts with Blender's "//", which this setting does not expand. A write
    that fails later is reported in the console.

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


@mcp_handler
def set_console_max_lines(max_console_lines: int):
    """Set how many lines the add-on console keeps, as Max Console Lines does.

    The console drops its oldest lines past this count, so it bounds what
    get_console_lines returns. A count outside the setting's own limits is
    refused rather than clamped.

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
