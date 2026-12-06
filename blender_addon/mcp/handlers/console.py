# License: GPL-3.0-or-later
"""Console and status handlers."""

from ...core.client import communicator as com
from ...core import services
from ...models.console import console
from ..decorators import (
    mcp_handler,
)


@mcp_handler
def get_console_lines():
    """Get current console text lines."""
    console_text = console.get_or_create()
    lines = [line.body for line in console_text.lines]
    return {"console_lines": lines, "line_count": len(lines)}


@mcp_handler
def get_latest_error():
    """Get latest error from both local and remote."""
    local_error = com.error
    remote_error = com.server_error

    return {
        "local_error": local_error if local_error else None,
        "remote_error": remote_error if remote_error else None,
        "has_errors": bool(local_error or remote_error),
    }


@mcp_handler
def show_console():
    """Show console window."""
    services.show_console()
    return "Console window shown"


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
