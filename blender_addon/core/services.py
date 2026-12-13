# File: services.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Service layer providing canonical entry points for operations.
# Called by both MCP handlers and UI operators.  These functions
# contain the real logic and validation so that neither layer
# depends on the other.

import os

from .facade import communicator as com


def _require_connected_and_idle():
    """Raise if not connected or if the communicator is busy."""
    if not com.is_connected():
        raise RuntimeError("Not connected")
    if com.busy():
        raise RuntimeError("Communicator is busy")


def _require_taken_up(accepted):
    """Raise if the add-on turned the request down: an event queued ahead of
    it (a lost server) changed the state the caller's own check saw."""
    if not accepted:
        raise RuntimeError(
            f"The request was not taken up (status={com.info.status.value})")


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------


def disconnect():
    """Tear down the connection, or the attempt that has not landed yet.

    The panel splits this across two buttons, Disconnect once a connection is
    up and Cancel while one is still handshaking, and both dispatch the same
    teardown. Callers that have a single entry point (the MCP tool) reach
    both phases through here, so an attempt against a host that never answers
    can be called off instead of holding the session until it times out. With
    neither in play there is nothing to tear down, which is a refusal rather
    than a report of a successful teardown of nothing.
    """
    if not com.is_connected() and not com.is_connecting():
        raise RuntimeError("Not connected")
    com.disconnect()


# ---------------------------------------------------------------------------
# Solver control (simple, non-modal)
# ---------------------------------------------------------------------------


def terminate():
    """Terminate solver."""
    _require_taken_up(com.terminate())


def save_and_quit():
    """Save and quit solver."""
    if not com.save_and_quit():
        raise ValueError("No simulation is running to save")


def update_status():
    """Query server status."""
    _require_connected_and_idle()
    _require_taken_up(com.query(message="Updating Status..."))


def abort():
    """Abort current operation."""
    _require_taken_up(com.abort())


# ---------------------------------------------------------------------------
# Console
# ---------------------------------------------------------------------------


def show_console():
    """Show the console window."""
    from ..models.console import console

    console.show()


# ---------------------------------------------------------------------------
# Remote shell / maintenance
# ---------------------------------------------------------------------------


def execute_shell(command, shell=True):
    """Execute shell command on remote."""
    _require_connected_and_idle()
    _require_taken_up(com.exec(command, shell=shell))


def git_pull():
    """Pull latest changes on remote."""
    _require_connected_and_idle()
    _require_taken_up(com.exec("git pull"))


def compile_project():
    """Compile project on remote."""
    _require_connected_and_idle()
    _require_taken_up(com.exec("/root/.cargo/bin/cargo build --release"))


def delete_log(log_path):
    """Delete a local log file."""
    if not log_path or not os.path.exists(log_path):
        raise RuntimeError("Log file does not exist")
    os.remove(log_path)
