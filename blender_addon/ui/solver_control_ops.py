# File: solver_control_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Solver console/terminate/status operators.

import bpy  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ..i18n.text import iface_

from ..core.client import RemoteStatus, communicator as com
from ..core.derived import is_sim_running_from_response as is_simulating
from ..models.console import console
from ..core.availability import not_taken_up, refuse_when_unavailable
from ..core.utils import redraw_all_windows


# [node] action.show_console
# [feature] op:solver.show_console
class SOLVER_OT_ShowConsole(Operator):
    """Show a console window with read-only text."""

    bl_idname = "solver.show_console"
    bl_label = "Show Console"

    def execute(self, _):
        console.show()
        return {"FINISHED"}


# [node] none: opens the desktop's file browser
# [feature] op:solver.open_session_folder
@refuse_when_unavailable
class SOLVER_OT_OpenSessionFolder(Operator):
    """Open the folder holding the solver logs and status record for this run."""

    bl_idname = "solver.open_session_folder"
    bl_label = "Open Session Folder"

    @classmethod
    def session_path(cls) -> str:
        """Filesystem path this operator opens, or ``""`` when unavailable.

        The remote root names a path on the machine the SERVER runs on, so
        this reaches real files only when that machine is this one. The
        operator opens what it is given and lets the OS report a path it
        cannot open, rather than deciding for the user which roots are local.
        """
        root = com.normalized_remote_root()
        return f"{root}/session" if root else ""

    @classmethod
    def poll(cls, _):
        return (
            com.info.status == RemoteStatus.SIMULATION_FAILED
            and bool(cls.session_path())
        )

    def execute(self, _):
        path = self.session_path()
        if not path:
            # [feature] msg:SOLVER_OT_OpenSessionFolder.no_session_folder_to_open
            self.report({"WARNING"}, iface_("No session folder to open."))
            return {"CANCELLED"}
        bpy.ops.wm.path_open(filepath=path)
        return {"FINISHED"}


def run_is_simulating() -> bool:
    """Whether the server last reported a run of this project advancing,
    which is when the panel draws Save and Quit and Terminate."""
    return com.is_connected() and is_simulating(com.response)


def names_exiting_solver(server_error: str, exiting_refusal: bool | None) -> bool:
    """True when the server refused a build because the solver of a run that
    has ended still holds the project's session.

    That refusal (``EXITING_RUN_REFUSAL`` in ``ppf_cts_formats::status``)
    names Terminate as the way out when the solver does not exit by itself.
    The server says so in its ``exiting_refusal`` field, which decides alone
    when present; only a server that predates the field is read by the
    refusal's text. A crash the server has reported leaves no process behind
    once the solver exits, and there is then nothing for Terminate to end.
    """
    if exiting_refusal is not None:
        return exiting_refusal
    return "its solver is still exiting" in server_error


def refusal_asks_for_terminate() -> bool:
    """Whether the standing server error is the one whose way out is
    Terminate: a run that has ended, its solver still holding the session."""
    server_error = com.server_error
    return (
        com.is_connected()
        and bool(server_error)
        and not com.crash_kind
        and names_exiting_solver(server_error.partition("\n")[0], com.exiting_refusal)
    )


# [node] action.terminate_simulation
# [feature] op:solver.terminate
@refuse_when_unavailable
class SOLVER_OT_Terminate(Operator):
    """Terminate the solver."""

    bl_idname = "solver.terminate"
    bl_label = "Terminate"

    @classmethod
    def poll(cls, _):
        # The two places the panel draws the button.
        # Over a server that answers: the request goes to it, and one sent to
        # a server that is gone ends nothing while clearing the animation.
        return com.is_server_running() and (
            run_is_simulating() or refusal_asks_for_terminate())

    def execute(self, _):
        from ..nodes import passes

        passes.abandon()
        if not com.terminate():
            return not_taken_up(self)
        return {"FINISHED"}


# [node] action.save_and_quit_simulation
# [feature] op:solver.save_quit
@refuse_when_unavailable
class SOLVER_OT_SaveAndQuit(Operator):
    """Save the current state and quit the solver."""

    bl_idname = "solver.save_quit"
    bl_label = "Save and Quit"

    @classmethod
    def poll(cls, _):
        # Gate on connected + not busy so clicking this mid-Transfer doesn't
        # inject a quit request while a modal is still waiting on the same
        # state transition.
        return (
            run_is_simulating()
            and com.is_server_running()
            and not com.busy()
        )

    def execute(self, _):
        from ..nodes import passes

        passes.abandon()
        if not com.save_and_quit():
            # [feature] msg:SOLVER_OT_SaveAndQuit.no_simulation_is_running_to_save
            self.report({"ERROR"}, iface_("No simulation is running to save"))
            return {"CANCELLED"}
        # [feature] msg:SOLVER_OT_SaveAndQuit.save_and_quit_requested
        self.report({"INFO"}, iface_("Save and Quit requested."))
        return {"FINISHED"}


# [node] action.update_remote_status
# [feature] op:solver.update_status
@refuse_when_unavailable
class SOLVER_OT_UpdateStatus(Operator):
    """Update server status."""

    bl_idname = "solver.update_status"
    bl_label = "Update Stat"

    @classmethod
    def poll(cls, _):
        return com.is_connected() and com.is_server_running() and (
            not com.busy() or com.info.status == RemoteStatus.BUILDING
        )

    def execute(self, context):
        if com.info.status == RemoteStatus.BUILDING:
            # During build, the polling loop already refreshes data every 0.25s.
            # Just force a UI redraw instead of queuing a blocked query.
            redraw_all_windows("VIEW_3D")
        else:
            if not com.query(message="Updating Status..."):
                return not_taken_up(self)
        return {"FINISHED"}


# [node] action.kill_other_solvers
# [feature] op:solver.kill_other_solvers
@refuse_when_unavailable
class SOLVER_OT_KillOtherSolvers(Operator):
    """Stop the solvers on the server that are not this project's, such as a run left behind by an earlier session."""

    bl_idname = "solver.kill_other_solvers"
    bl_label = "Stop Other Solvers"

    QUERY = {"request": "kill_other_solvers"}

    @classmethod
    def count(cls) -> int:
        """How many solvers the server last reported that are not this
        project's (its ``other_solvers`` field), 0 when it reported none or
        nothing is connected.

        The server counts them for the project the request names, so a run
        of this project is never among them. One is there when an earlier
        session quit and left its run going, or when a solver was started
        outside the server: the server then refuses to start a run beside
        it, and to act for this project while it tracks the other's run.
        """
        if not (com.is_connected() and com.is_server_running()):
            return 0
        return com.other_solvers

    @classmethod
    def poll(cls, _):
        return cls.count() > 0 and not com.busy()

    def invoke(self, context, event):
        return context.window_manager.invoke_confirm(self, event)

    def execute(self, _):
        if not com.query(self.QUERY, "Stopping Other Solvers..."):
            return not_taken_up(self)
        return {"FINISHED"}


classes = [
    SOLVER_OT_KillOtherSolvers,
    SOLVER_OT_ShowConsole,
    SOLVER_OT_OpenSessionFolder,
    SOLVER_OT_Terminate,
    SOLVER_OT_SaveAndQuit,
    SOLVER_OT_UpdateStatus,
]
