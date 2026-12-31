# File: debug_ops.py
# Code: Claude Code and Codex
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# All DEBUG_OT_* operators and WM_OT_OpenGitHubLink.

import os
import webbrowser

import bpy  # pyright: ignore

from ..core.client import RemoteStatus
from ..core.client import communicator as com
from ..core.derived import is_server_busy_from_response as is_running
from ..core.child_process import NO_WINDOW
from ..core.module import Cbor2NotInstalledError
from ..core.image_check import incomplete_image
from ..core.replace_file import replacing
from bpy.app.handlers import persistent  # pyright: ignore
from bpy.props import StringProperty  # pyright: ignore
from bpy.types import Operator  # pyright: ignore
from ..i18n.text import iface_

from ..core.async_op import AsyncOperator, StageAbort
from ..core.encoder.mesh import encode_obj_steps
from ..core.encoder.params import encode_param_steps
from ..core.force_field import upload_refusal
from ..core.utils import redraw_all_areas
from ..models.console import console
from ..models.groups import (
    get_addon_data,
    has_simulatable_dynamics,
)
from ..ui.solver import (
    _PARAM_UNITS,
    TransferRequestMixin,
    _check_merge_pairs_stitch,
    _check_project_name_sync,
    _check_uuid_consistency,
    _geometry_units,
    _stage_project_answer,
    _staged_encode_active,
    report_build_outcome,
)
from .dynamics.static_deform_ops import scene_job_refusal
from ..core.availability import not_taken_up, refuse_when_unavailable

# The data Data Send last sent, and the connection it was sent on.
test_data = None
test_session = ""

# The last outcomes the buttons report only in the status bar, kept for
# get_debug_operation_results.
debug_results = {"data_receive": None, "local_git_pull": None}
# The connection the data_receive outcome is of.
_receive_session = ""


def sent_test_data():
    """The test data sent on the open connection, or None."""
    return test_data if com.session_id and test_session == com.session_id else None


def local_git_pull_result():
    """How the last local Git Pull went, or None before one started."""
    _apply_carried_render_run()
    return debug_results["local_git_pull"]


def data_receive_result():
    """How the last Data Receive of the open connection ended, or None."""
    if not com.session_id or _receive_session != com.session_id:
        return None
    return debug_results["data_receive"]


def parse_server_script(script: str) -> tuple[dict, list]:
    """``(query, dropped)`` for the text of the Server Script field.

    The text is ``--key value`` words: the word after a ``--key`` is that key's
    value (a repeated key keeps the last), and ``dropped`` lists the words the
    query does not carry: a word before any key, a second word after a value,
    and a key with no value. The
    button sends the query as it is; the MCP tool refuses a script that drops
    a word, as nothing it sent would say so.
    """
    key_values: dict = {}
    dropped: list = []
    key = None
    waiting = False  # a --key still without its value
    for word in script.strip().split():
        if word.startswith("--"):
            if waiting:
                dropped.append("--" + key)
            key, waiting = word[2:], True
        elif waiting:
            key_values[key] = word
            waiting = False
        else:
            # Before any key, or a second word for a key that has its value.
            dropped.append(word)
    if waiting:
        dropped.append("--" + key)
    return key_values, dropped


# [node] action.execute_server_command
# [feature] op:debug.execute_server
@refuse_when_unavailable
class DEBUG_OT_ExecuteServer(AsyncOperator):
    """Send a query through the solver server."""

    bl_idname = "debug.execute_server"
    bl_label = "Exec Command via Server"

    timeout: float = 60.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return com.is_connected() and com.is_server_running() and not com.busy()

    def execute(self, context):
        state = get_addon_data(context.scene).state
        key_values, _dropped = parse_server_script(state.server_script)
        if not com.query(key_values, "Communicating with Server..."):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        # A response is always at hand (the last poll's), so the query's own
        # answer is there once the query is no longer in flight.
        return not com.busy()

    def on_complete(self, context):
        result = com.response
        console.write("------")
        for key, value in result.items():
            console.write(f"{key}: {value}\n")
        console.write("------")
        # [feature] msg:DEBUG_OT_ExecuteServer.python_script_result_ready
        self.report({"INFO"}, iface_("Python script result ready."))


# [node] action.execute_shell_command
# [feature] op:debug.execute_shell
@refuse_when_unavailable
class DEBUG_OT_ExecuteShell(Operator):
    """Execute a shell command."""

    bl_idname = "debug.execute_shell"
    bl_label = "Execute Shell Command on Remote"

    @classmethod
    def poll(cls, context):
        state = get_addon_data(context.scene).state
        return (
            com.is_connected() and not com.busy() and state.shell_command.strip() != ""
        )

    def execute(self, context):
        state = get_addon_data(context.scene).state
        command = state.shell_command.strip()
        if command:
            if not com.exec(command, shell=state.use_shell):
                return not_taken_up(self)
        else:
            # [feature] msg:DEBUG_OT_ExecuteShell.shell_command_is_empty
            self.report({"ERROR"}, iface_("Shell command is empty."))
        return {"FINISHED"}


# [node] action.debug_data_send
# [feature] op:debug.data_send
@refuse_when_unavailable
class DEBUG_OT_DataSend(AsyncOperator):
    """Send data to the remote server."""

    bl_idname = "debug.data_send"
    bl_label = "Data Send"

    timeout: float = 300.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return com.is_server_running() and not com.busy()

    def execute(self, context):
        global test_data, test_session
        state = get_addon_data(context.scene).state
        test_data = os.urandom(state.data_size * 1024 * 1024)
        test_session = com.session_id
        # Remote is always Linux; build a POSIX path regardless of local OS.
        remote_root = com.normalized_remote_root()
        if not remote_root:
            # [feature] msg:DEBUG_OT_DataSend.not_connected_cannot_send_test_data
            self.report({"ERROR"}, iface_("Not connected; cannot send test data"))
            return {"CANCELLED"}
        if not com.data_send(
            f"{remote_root}/transfer/dummy_data.pickle",
            test_data,
            "Uploading Test Data...",
        ):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        # The send's report resets the progress to 0, so the end of the send
        # is the end of its activity, not a full bar.
        return not com.is_server_running() or not com.busy()

    def on_complete(self, context):
        if not com.is_server_running():
            # [feature] msg:DEBUG_OT_DataSend.connection_lost_during_data_transfer
            self.report({"ERROR"}, iface_("Connection lost during data transfer"))
        redraw_all_areas(context)


# [node] action.debug_data_receive
# [feature] op:debug.data_receive
@refuse_when_unavailable
class DEBUG_OT_DataReceive(AsyncOperator):
    """Receive data from the remote server."""

    bl_idname = "debug.data_receive"
    bl_label = "Data Receive"

    timeout: float = 300.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return (
            not com.busy()
            and sent_test_data() is not None
            and com.is_server_running()
        )

    def execute(self, context):
        global _receive_session
        debug_results["data_receive"] = None
        _receive_session = com.session_id
        # Held to tell this download from an earlier one's, which stays until
        # another arrives.
        self._previous = com.data
        if not com.data_receive(
            f"{com.normalized_remote_root()}/transfer/dummy_data.pickle",
            "Downloading Test Data...",
        ):
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return not com.busy()

    def on_complete(self, context):
        received_data = com.data
        arrived = received_data is not self._previous
        matches = arrived and received_data == test_data
        debug_results["data_receive"] = {
            "matches": matches,
            "error": "" if arrived else (com.error or iface_("aborted or disconnected"))}
        if not arrived:
            # [feature] msg:DEBUG_OT_DataReceive.data_was_not_received
            self.report({"ERROR"}, iface_("Data was not received: {reason}").format(
                reason=debug_results["data_receive"]["error"]))
        elif matches:
            # [feature] msg:DEBUG_OT_DataReceive.data_received_matches_test_data
            self.report({"INFO"}, iface_("Data received matches test data."))
        else:
            # [feature] msg:DEBUG_OT_DataReceive.data_received_does_not_match_test
            self.report({"ERROR"}, iface_("Data received does not match test data."))


# [node] action.debug_transfer_without_build
# [feature] op:debug.transfer_without_build
@refuse_when_unavailable
class DEBUG_OT_TransferWithoutBuild(TransferRequestMixin, AsyncOperator):
    """Transfer data and parameters without triggering a remote build."""

    bl_idname = "debug.transfer_without_build"
    bl_label = "Transfer without Build"

    _mode = None
    _staged = False
    timeout: float = 300.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, context):
        refusal = scene_job_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        response = com.info.response
        has_dynamic = has_simulatable_dynamics(context.scene)
        return (
            has_dynamic
            and not com.busy()
            and not _staged_encode_active()
            and com.connection.remote_root
            and com.is_connected()
            and com.is_server_running()
            # Not while the server is busy with another project: the upload
            # would be refused after its whole scene was encoded, as
            # Transfer's poll says.
            and not com.busy_project
            and com.info.status.ready()
            # A run or a resume asked for and not yet answered leaves the
            # last answer (``is_running``) as it was before: the status says
            # it, as Transfer's poll reads it. The delete this upload starts
            # with would take the project from under the starting run.
            and not com.info.status.in_progress()
            and not is_running(response)
        )

    def invoke(self, context, _event):
        # The button prepares the scene over ticks of the event loop. A script
        # has it prepared, and refused, inside its call.
        self._staged = True
        return self.execute(context)

    def execute(self, context):
        error = (_check_project_name_sync(context, wait=not self._staged)
                 or _check_uuid_consistency(context)
                 or _check_merge_pairs_stitch(context))
        if error:
            self.report({"ERROR"}, error)
            return {"CANCELLED"}
        # What the requests below belong to. The operator ends with them, so
        # no later delete or connection receives the scene encoded here.
        self._session = com.session_id
        self._payload = {}
        waits = [("Waiting for the server...", _stage_project_answer)] if self._staged else []
        return self.start_stages(context, waits + [
            ("Encoding scene geometry...", self._stage_encode_geometry,
             _geometry_units(context)),
            ("Encoding parameters...", self._stage_encode_params, _PARAM_UNITS),
            ("Uploading scene (no build)...", self._stage_send),
        ], at_once=not self._staged)

    # Encoded before anything is deleted: the delete takes the server's copy of
    # the scene and every frame solved from it, and a scene that then did not
    # encode would have lost them for nothing.
    def _stage_encode_geometry(self, context):
        try:
            data, data_hash = yield from encode_obj_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            com.set_error(str(e))
            raise StageAbort(str(e))
        self._payload.update(data=data, data_hash=data_hash)

    def _stage_encode_params(self, context):
        try:
            param, param_hash = yield from encode_param_steps(context)
        except (Cbor2NotInstalledError, ValueError) as e:
            com.set_error(str(e))
            raise StageAbort(str(e))
        why = upload_refusal(len(self._payload["data"]), len(param))
        if why is not None:
            com.set_error(why)
            raise StageAbort(why)
        self._payload.update(param=param, param_hash=param_hash)

    def _stage_send(self, context):
        """Ask for the delete, or for the upload where there is nothing to
        delete. What the poll asked is asked again: over the ticks of the
        encode a run can have started, whose project the delete would take, and
        another connection can have been made."""
        if com.session_id != self._session:
            raise StageAbort(iface_("aborted or disconnected"))
        if (not com.is_server_running()
                or com.info.status.in_progress() or is_running(com.info.response)):
            raise StageAbort(iface_(com.info.status.value))
        # The scene as encoded, recorded once the upload has landed, as
        # Transfer records it: a fetch places its frames by the matrices the
        # objects were sent with.
        scene = context.scene
        stamp = get_addon_data(scene).state.pending_transfer_stamp()
        # A list, not a field of this operator: an upload that lands after an
        # Abort reports once the operator is gone.
        landed = []

        project = com.project_name
        _data, _param, data_hash, param_hash = self._payload

        def record_landed_upload():
            landed.append(True)
            state = get_addon_data(scene).state
            state.commit_transfer(stamp)
            state.record_sent_upload(project, data_hash, param_hash)
            com.animation.clear()

        self._on_landed = record_landed_upload
        self._landed = landed
        self._error_before = com.error
        self._server_error_before = com.server_error
        if com.info.status in (RemoteStatus.READY, RemoteStatus.RESUMABLE):
            # [feature] msg:DEBUG_OT_TransferWithoutBuild.remote_data_already_exists_deleting_first
            self.report(
                {"INFO"},
                iface_("Remote data already exists. Deleting first."),
            )
            taken = self.request_delete()
        else:
            taken = self._upload()
        if not taken:
            raise StageAbort(iface_(com.info.status.value))

    def _upload(self) -> bool:
        if not com.upload_only(
            **self._payload,
            message="Uploading scene (no build)...",
            on_landed=self._on_landed,
        ):
            return False
        self._mode = "uploading"
        return True

    def is_complete(self) -> bool:
        return self._mode == "uploading" and not com.busy()

    def is_cancelled(self) -> bool:
        return com.is_aborting()

    def on_complete(self, context):
        redraw_all_areas(context)
        if not self._landed:
            self._report_unfinished()
            return
        # [feature] msg:DEBUG_OT_TransferWithoutBuild.transfer_completed_successfully
        self.report({"INFO"}, iface_("Transfer completed successfully."))

    def _report_unfinished(self):
        # [feature] msg:DEBUG_OT_TransferWithoutBuild.transfer_did_not_finish
        self.report({"ERROR"}, iface_("Transfer did not finish: {reason}").format(
            reason=com.error or com.server_error
            or iface_("aborted or disconnected")))

    def _request_lost(self) -> bool:
        """Whether the delete or upload this operator waits on cannot
        complete: aborted, on a connection or server that is gone, or, for
        the delete, answered with an error."""
        if com.is_aborting() or com.session_id != self._session \
                or not com.is_server_running():
            return True
        # A refusal of the delete comes back as the server's error on an answer
        # that is a success (the status is still READY), so the reducer keeps it
        # in server_error and clears error: reading error alone never saw it,
        # and the modal waited out its whole timeout.
        return (self._mode == "delete" and not com.busy()
                and ((bool(com.error) and com.error != self._error_before)
                     or (bool(com.server_error)
                         and com.server_error != self._server_error_before)))

    def modal(self, context, event):
        if self._stages is not None:
            # Named, not super(): bl_mcp_connected_actions drives a stand-in.
            return AsyncOperator.modal(self, context, event)
        if event.type != "TIMER":
            return {"PASS_THROUGH"}
        if self.timeout and self._start_time is not None:
            import time

            if time.time() - self._start_time > self.timeout:
                self.cleanup_modal(context)
                self.on_timeout(context)
                redraw_all_areas(context)
                return {"CANCELLED"}

        redraw_all_areas(context)
        if self._request_lost():
            self.cleanup_modal(context)
            self._report_unfinished()
            return {"CANCELLED"}
        if self._mode == "delete":
            # Wait for the delete query to finish so com.upload_only
            # isn't silently dropped by the can_operate guard.
            if com.busy():
                return {"PASS_THROUGH"}
            data_stat = com.info.response.get("data", None)
            if data_stat == "NO_DATA":
                if not self._upload():
                    self.cleanup_modal(context)
                    redraw_all_areas(context)
                    return not_taken_up(self)
                # [feature] msg:DEBUG_OT_TransferWithoutBuild.remote_data_deleted_successfully
                self.report({"INFO"}, iface_("Remote data deleted successfully."))

        if self.is_complete():
            self.cleanup_modal(context)
            self.on_complete(context)
            return {"FINISHED"}
        return {"PASS_THROUGH"}


# [node] action.build_remote_scene
# [feature] op:debug.build
@refuse_when_unavailable
class DEBUG_OT_Build(AsyncOperator):
    """Trigger a remote build without retransferring data."""

    bl_idname = "debug.build"
    bl_label = "Build"

    timeout: float = 300.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        status = com.info.status
        response = com.info.response
        return (
            status in (
                RemoteStatus.WAITING_FOR_BUILD,
                RemoteStatus.READY,
                RemoteStatus.RESUMABLE,
            )
            and not com.busy()
            and not _staged_encode_active()
            and com.connection.remote_root
            and com.is_connected()
            and com.is_server_running()
            and com.info.status.ready()
            and not is_running(response)
        )

    def execute(self, context):
        if not com.build():
            return not_taken_up(self)
        self.setup_modal(context)
        return {"RUNNING_MODAL"}

    def is_complete(self) -> bool:
        return com.info.status != RemoteStatus.BUILDING

    def on_complete(self, context):
        redraw_all_areas(context)
        report_build_outcome(self)


# [node] action.git_pull_remote
# [feature] op:debug.git_pull
@refuse_when_unavailable
class DEBUG_OT_GitPull(Operator):
    """Pull the latest changes from the Git repository."""

    bl_idname = "debug.git_pull"
    bl_label = "Git Pull"

    @classmethod
    def poll(cls, _):
        return com.is_connected() and not com.busy()

    def execute(self, _):
        if not com.exec("git pull"):
            return not_taken_up(self)
        # [feature] msg:DEBUG_OT_GitPull.git_pull_executed
        self.report({"INFO"}, iface_("Git pull executed."))
        return {"FINISHED"}


# [node] action.compile_project
# [feature] op:debug.compile
@refuse_when_unavailable
class DEBUG_OT_Compile(Operator):
    """Compile the project."""

    bl_idname = "debug.compile"
    bl_label = "Compile"

    @classmethod
    def poll(cls, _):
        return com.is_connected() and not com.busy()

    def execute(self, _):
        if not com.exec("/root/.cargo/bin/cargo build --release"):
            return not_taken_up(self)
        self.report({"INFO"}, iface_("Project compiled."))
        return {"FINISHED"}


# [node] action.set_console_log_path
# [feature] op:debug.browse_log_path
class DEBUG_OT_BrowseLogPath(Operator):
    """Pick a destination for the console log file (enables file logging)."""

    bl_idname = "debug.browse_log_path"
    bl_label = "Browse Log Path"
    bl_options = {"UNDO"}

    # [feature] prop:DEBUG_OT_BrowseLogPath.filepath
    filepath: StringProperty(subtype="FILE_PATH")  # pyright: ignore
    # [feature] prop:DEBUG_OT_BrowseLogPath.filter_glob
    filter_glob: StringProperty(default="*.txt;*.log", options={"HIDDEN"})  # pyright: ignore

    def invoke(self, context, event):
        state = get_addon_data(context.scene).state
        # Pre-fill with the current selection if any, else suggest log.txt
        # in the user's home dir so the dialog opens somewhere sensible
        # without writing into a per-bundle path the addon shouldn't touch.
        if state.log_file_path:
            self.filepath = state.log_file_path
        else:
            self.filepath = os.path.join(os.path.expanduser("~"), "log.txt")
        context.window_manager.fileselect_add(self)
        return {"RUNNING_MODAL"}

    def execute(self, context):
        state = get_addon_data(context.scene).state
        state.log_file_path = self.filepath
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.set_console_log_path
# [feature] op:debug.clear_log_path
@refuse_when_unavailable
class DEBUG_OT_ClearLogPath(Operator):
    """Clear the log path (disables file logging)."""

    bl_idname = "debug.clear_log_path"
    bl_label = "Clear Log Path"
    bl_options = {"UNDO"}

    @classmethod
    def poll(cls, context):
        return bool(get_addon_data(context.scene).state.log_file_path)

    def execute(self, context):
        get_addon_data(context.scene).state.log_file_path = ""
        redraw_all_areas(context)
        return {"FINISHED"}


# [node] action.delete_log_file
# [feature] op:debug.delete_log
@refuse_when_unavailable
class DEBUG_OT_DeleteLog(Operator):
    """Delete the log file specified in the export log path."""

    bl_idname = "debug.delete_log"
    bl_label = "Delete Log"

    @classmethod
    def poll(cls, context):
        state = get_addon_data(context.scene).state
        log_path = state.log_file_path
        return bool(log_path) and os.path.exists(log_path)

    def execute(self, context):
        state = get_addon_data(context.scene).state
        log_path = state.log_file_path
        if log_path and os.path.exists(log_path):
            try:
                os.remove(log_path)
                # [feature] msg:DEBUG_OT_DeleteLog.deleted_log_file
                self.report(
                    {"INFO"},
                    iface_("Deleted log file: {path}").format(path=log_path),
                )
            except Exception as e:
                # [feature] msg:DEBUG_OT_DeleteLog.failed_to_delete_log
                self.report(
                    {"ERROR"},
                    iface_("Failed to delete log: {error}").format(error=e),
                )
        else:
            # [feature] msg:DEBUG_OT_DeleteLog.log_file_does_not_exist
            self.report({"WARNING"}, iface_("Log file does not exist."))
        return {"FINISHED"}


# [node] action.git_pull_local
# [feature] op:debug.git_pull_local
@refuse_when_unavailable
class DEBUG_OT_GitPullLocal(AsyncOperator):
    """Pull the latest changes from the local Git repository."""

    bl_idname = "debug.git_pull_local"
    bl_label = "Git Pull (Local)"

    timeout: float = 60.0
    auto_redraw: bool = True

    @classmethod
    def poll(cls, _):
        return (
            not hasattr(cls, "_process")
            or cls._process is None
            or cls._process.poll() is not None
        )

    def execute(self, context):
        import subprocess
        import tempfile

        try:
            # Nothing reads from git until it has exited, so it writes to no
            # pipe: one would stall a pull whose report outgrew its buffer,
            # and the list of updated refs is part of what goes to stderr.
            type(self)._stderr = tempfile.TemporaryFile()
            type(self)._process = subprocess.Popen(
                ["git", "pull"],
                stdout=subprocess.DEVNULL,
                stderr=type(self)._stderr,
                cwd=os.path.dirname(os.path.abspath(__file__)),
                creationflags=NO_WINDOW,
            )
            debug_results["local_git_pull"] = {
                "running": True, "exit_code": None, "error": ""}
            self.setup_modal(context)
            # [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_started
            self.report({"INFO"}, iface_("Local git pull started..."))
            return {"RUNNING_MODAL"}
        except Exception as e:
            debug_results["local_git_pull"] = {
                "running": False, "exit_code": None, "error": str(e)}
            self.report({"ERROR"}, iface_("Exception: {error}").format(error=e))
            type(self)._process = None
            return {"FINISHED"}

    def is_complete(self) -> bool:
        proc = type(self)._process
        if proc is None:
            return True
        return proc.poll() is not None

    def on_complete(self, context):
        proc = type(self)._process
        if proc is None:
            return
        retcode = proc.poll()
        with type(self)._stderr as log:
            log.seek(0)
            stderr = log.read().decode(errors="replace")
        debug_results["local_git_pull"] = {
            "running": False, "exit_code": retcode,
            "error": "" if retcode == 0 else stderr.strip()}
        if retcode == 0:
            # [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_succeeded
            self.report({"INFO"}, iface_("Local git pull succeeded."))
        else:
            # [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_failed
            self.report(
                {"ERROR"},
                iface_("Local git pull failed: {error}").format(
                    error=stderr.strip()
                ),
            )
        type(self)._process = None
        redraw_all_areas(context)

    def on_timeout(self, context):
        proc = type(self)._process
        if proc is not None:
            proc.kill()
            proc.wait()
            type(self)._stderr.close()
            type(self)._process = None
            debug_results["local_git_pull"] = {
                "running": False, "exit_code": None,
                "error": "Local git pull timed out"}
        # [feature] msg:DEBUG_OT_GitPullLocal.local_git_pull_timed_out
        self.report({"ERROR"}, iface_("Local git pull timed out"))

    def on_failure(self, context, message):
        # The modal raised: the outcome get_debug_operation_results reports
        # says "running" until something ends it, and git is still running.
        proc = type(self)._process
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            stderr = getattr(type(self), "_stderr", None)
            if stderr is not None:
                stderr.close()
            type(self)._process = None
        debug_results["local_git_pull"] = {
            "running": False, "exit_code": None, "error": message}
        AsyncOperator.on_failure(self, context, message)


# [node] none: opens a web page
# [feature] op:wm.open_github_link
class WM_OT_OpenGitHubLink(Operator):
    """Open the GitHub repository link."""

    bl_idname = "wm.open_github_link"
    bl_label = "Open GitHub Link"

    def execute(self, _):
        webbrowser.open("https://github.com/st-tech/ppf-contact-solver/")
        return {"FINISHED"}


# [node] action.run_uuid_migration
# [feature] op:debug.run_uuid_migration
class DEBUG_OT_RunUUIDMigration(Operator):
    """Migrate legacy name-based data to UUID-based identification"""

    bl_idname = "debug.run_uuid_migration"
    bl_label = "Run UUID Migration"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        from ..core.compat.scene_identifiers import migrate_legacy_data
        result = migrate_legacy_data()
        from ..models.groups import get_addon_data
        get_addon_data(context.scene).state.uuid_migration_result = result
        self.report({"INFO"}, result)
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# Debug Render: per-frame manual animation render.
#
# Blender's built-in Render Animation has been observed to capture the
# depsgraph eval between ``render_pre`` and ``frame_change_pre``, which
# leaves the curve PC2 cache half-applied — about half the splines render
# at their rest pose because their bevel mesh wasn't re-evaluated yet.
# This manual loop drives ``scene.frame_set(frame)`` first, which fires
# our curve playback handler synchronously and finishes mutating every
# bezier_point before we ever call ``bpy.ops.render.render(write_still=
# True)``. Output goes to the same paths Blender's animation render
# would write (``scene.render.frame_path(frame=N)`` per frame).
# ---------------------------------------------------------------------------

# Module-level handoff between the operator, the render_complete /
# render_cancel handlers that chain frames, the Stop button, and the
# panel that draws the progress bar. Reset between runs.
_render_anim_state = {
    "running": False,
    "cancel": False,
    "current": 0,         # 1-based count of frames completed
    "total": 0,           # total frames in this run
    "current_frame": 0,   # the scene-frame number being rendered
    "next_frame": 0,      # the next scene-frame to render
    "step": 1,
    "end": 0,
    "saved_filepath": "",
    "saved_frame": 0,
    "saved_subframe": 0.0,
    "scene_uid": 0,       # session_uid of the scene being rendered
    "stale": [],          # earlier frame files, deleted after the first frame
    "deleted": 0,
    "undeleted": [],
}

# How the last render ended, for MCP's get_render_animation_status: None
# until one has.
_render_anim_last: dict = {"run": None}


def render_anim_refusal(scene) -> str:
    """Why Debug Render cannot render *scene*, or ""."""
    if scene.render.is_movie_format:
        return iface_(
            "Debug Render writes one image per frame, and the output format "
            "is a video; choose an image format"
        )
    return ""


def render_start_refusal() -> str:
    """Why Render Animation cannot start because of a running job, or "".

    A bake, a capture, an encode or a Resolve run steps the frame or moves
    the objects as well, and each restores the frame it found, so two of
    them would leave the other's (``capture_refusal("OTHER")``). A fetch or a
    running simulation writes the caches the render would play, part way
    through it (:func:`frames_arriving_refusal`). The button's poll and the
    MCP tool render_animation read this.
    """
    from .dynamics.static_deform_ops import capture_refusal
    from .solver import frames_arriving_refusal

    return capture_refusal("OTHER") or frames_arriving_refusal()


def last_render_row() -> dict | None:
    """The row of the last Debug Render's ending, to tell one ending from the
    next: another ending is another row, even where it reads the same."""
    _apply_carried_render_run()
    return _render_anim_last["run"]


def last_render_run() -> dict | None:
    """How the last Debug Render ended: its ``outcome`` ("finished",
    "stopped" or "failed"), the frames it wrote of how many, the failure's
    ``error``, and the earlier frame files it deleted and could not delete."""
    run = last_render_row()
    return None if run is None else dict(run)


def _render_anim_tick():
    """One step of the render (:func:`_render_anim_step`). A step that raises
    ends the render as failed, with the error: Blender drops a timer that
    raises, and the render would stay "running" with nothing left to end it,
    refusing every bake and capture until a file load."""
    try:
        return _render_anim_step()
    except Exception as e:
        console.write(f"[render anim] step failed: {type(e).__name__}: {e}")
        if _render_anim_state["running"]:
            _cleanup_render_anim("failed", f"{type(e).__name__}: {e}")
        return None


def _render_anim_step():
    """One frame per timer fire.

    Driven by ``bpy.app.timers.register``: returning a float from this
    function re-arms it for the next event-loop iteration.  The actual
    render is synchronous so the current frame blocks the event loop,
    but the timer yields *between* frames -- enough for the Stop button
    click to be processed before the next frame is submitted.
    """
    s = _render_anim_state
    if not s["running"]:
        return None
    if s["cancel"]:
        _cleanup_render_anim("stopped")
        return None
    fr = s["next_frame"]
    if fr > s["end"]:
        _cleanup_render_anim("finished")
        return None

    scene = bpy.context.scene
    # The range, the output path and the frame to return to are of the scene
    # the render was started on; another one made active in between would be
    # rendered into them, and be left with that output path.
    if scene.session_uid != s["scene_uid"]:
        reason = "the active scene changed during the render"
        console.write(f"[render anim] {reason}")
        _cleanup_render_anim("failed", reason)
        return None
    # Drive the curve playback handler synchronously before any
    # render-related work touches the scene.
    scene.frame_set(fr)
    s["current_frame"] = fr
    # Compose the per-frame output path against the *original*
    # render.filepath so frame_path() doesn't accumulate frame
    # numbers ("0001", "00010002", ...). frame_path() is the whole name
    # Render Animation writes, with the format's extension only when File
    # Extensions is on. Disable use_file_extension while we render so
    # Blender does not append it again.
    scene.render.filepath = s["saved_filepath"]
    target = scene.render.frame_path(frame=fr)
    saved_use_ext = scene.render.use_file_extension
    scene.render.use_file_extension = False
    redraw_all_areas(bpy.context)
    # Rendered beside the frame's file and put in its place only once whole:
    # Blender writes the image into the file it is given, so a frame that
    # failed part way left a truncated image where the previous render's
    # frame was. Blender makes the output folder a render needs, and so is
    # it made here.
    written = bpy.path.abspath(target)
    try:
        os.makedirs(os.path.dirname(written), exist_ok=True)
        with replacing(written) as staged:
            scene.render.filepath = staged
            bpy.ops.render.render(write_still=True)
            if not os.path.isfile(staged):
                raise RuntimeError(f"Blender wrote no image at {written}")
            # Blender answers FINISHED for an image it could not write to
            # the end, so the staged file is read for its end.
            cut_short = incomplete_image(staged)
            if cut_short is not None:
                raise RuntimeError(f"{cut_short}; {written} is as it was")
    except Exception as e:
        console.write(f"[render anim] frame {fr} failed: {e}")
        scene.render.use_file_extension = saved_use_ext
        _cleanup_render_anim("failed", f"frame {fr}: {str(e).strip()}")
        return None
    scene.render.use_file_extension = saved_use_ext
    # The event loop runs between frames, so a save (or an auto-save) can
    # land here: it must record the scene's own output path, not this
    # frame's file.
    scene.render.filepath = s["saved_filepath"]

    if s["current"] == 0:
        _delete_stale_frames(bpy.path.abspath(target))
    s["current"] += 1
    s["next_frame"] += s["step"]
    redraw_all_areas(bpy.context)
    # Returning a small interval (instead of 0.0) yields the event
    # loop a tick of breathing room so the Stop button click can be
    # dispatched and the panel can repaint before the next frame.
    return 0.05


def _delete_stale_frames(written):
    """Delete the earlier frame files, all but *written*, which the first
    frame has just replaced.

    Only once a frame has rendered: a render Blender refuses (no camera, an
    output that cannot be written) then loses none of them.
    """
    s = _render_anim_state
    for path in s["stale"]:
        if path == written or not os.path.exists(path):
            continue
        try:
            os.remove(path)
            s["deleted"] += 1
        except OSError as e:
            console.write(f"[render anim] could not delete {path}: {e}")
            s["undeleted"].append(path)
    s["stale"] = []


def _cleanup_render_anim(outcome, error=""):
    for scene in bpy.data.scenes:
        if scene.session_uid != _render_anim_state["scene_uid"]:
            continue
        scene.render.filepath = _render_anim_state["saved_filepath"]
        try:
            scene.frame_set(
                _render_anim_state["saved_frame"],
                subframe=_render_anim_state["saved_subframe"])
        except Exception:
            pass
    _end_render_anim(outcome, error)


def _end_render_anim(outcome, error=""):
    """Reset the render's state, which ends it for the panel and MCP."""
    _apply_carried_render_run()
    n_done = _render_anim_state["current"]
    n_total = _render_anim_state["total"]
    _render_anim_state["running"] = False
    _render_anim_state["cancel"] = False
    _render_anim_state["current"] = 0
    _render_anim_state["total"] = 0
    _render_anim_state["current_frame"] = 0
    _render_anim_state["next_frame"] = 0
    _render_anim_last["run"] = {
        "outcome": outcome, "frames_done": n_done, "frames_total": n_total,
        "error": error,
        "deleted_frame_files": _render_anim_state["deleted"],
        "undeleted_frame_files": list(_render_anim_state["undeleted"]),
    }
    _render_anim_state["stale"] = []
    verb = "finished" if outcome == "finished" else "cancelled"
    console.write(f"[render anim] {verb}: {n_done}/{n_total} frames written")
    redraw_all_areas(bpy.context)


@persistent
def forget_render_run_on_load(*_args):
    """load_pre hook: drop how the last Debug Render of the file being left
    ended, as a bake's and a capture's outcomes are dropped. A render the load
    cuts short is still told, by ``end_render_anim_on_load`` after it."""
    _apply_carried_render_run()
    _render_anim_last["run"] = None


@persistent
def end_render_anim_on_load(*_args):
    """load_post hook: end a Debug Render the file load cut short.

    The render's frame timer is not persistent, so a file load removes it,
    and nothing else ends the render: it would stay running for the rest of
    the session, refusing a new render from the panel and MCP alike. The
    scene whose output path and frame it would restore went with the old
    file, so only its state is reset.
    """
    if _render_anim_state["running"]:
        _end_render_anim("stopped")


_RENDER_CARRY_KEY = "_ppf_render_run"


def end_render_anim_on_unregister() -> None:
    """Called as the add-on is unregistered (a reload or a disable): end a
    Debug Render that runs, put its scene's output path and frame back, take
    its frame timer away, and keep how the last render ended for the next
    generation of this module.

    The frame timer is not tied to the add-on's classes, so it would go on
    rendering frames from this generation's state while the next one shows no
    render running, and a second render could start beside it.
    """
    _apply_carried_render_run()
    if _render_anim_state["running"]:
        if bpy.app.timers.is_registered(_render_anim_tick):
            bpy.app.timers.unregister(_render_anim_tick)
        _cleanup_render_anim(
            "failed", "the add-on was reloaded or disabled during the render"
        )
    pull = debug_results["local_git_pull"]
    if pull is not None and pull["running"]:
        # Its modal operator goes with the add-on; git itself is not stopped.
        pull = {"running": False, "exit_code": None,
                "error": "Cut short by an add-on reload or disable; the git "
                "pull was left running and its exit code is not known"}
    bpy.app.driver_namespace[_RENDER_CARRY_KEY] = {
        "file": bpy.data.filepath,
        "run": _render_anim_last["run"],
        "git_pull": pull,
    }


# What the last generation carried, held until first used: register() runs
# with Blender's data restricted, so the file it ran on is compared then.
_carried_render_run: dict | None = None


def restore_render_run_after_reload() -> None:
    """Take what ``end_render_anim_on_unregister`` kept, to be applied when the
    last run is first read."""
    global _carried_render_run
    _carried_render_run = bpy.app.driver_namespace.pop(_RENDER_CARRY_KEY, None)


def _apply_carried_render_run() -> None:
    global _carried_render_run
    carried, _carried_render_run = _carried_render_run, None
    if carried is not None and carried["file"] == bpy.data.filepath:
        _render_anim_last["run"] = carried["run"]
    if carried is not None and debug_results["local_git_pull"] is None:
        # Not of a file: the pull runs in the add-on's own folder.
        debug_results["local_git_pull"] = carried["git_pull"]


def _expected_frame_paths(context):
    """Return the absolute file paths this render would write."""
    scene = context.scene
    start = scene.frame_start
    end = scene.frame_end
    step = max(1, scene.frame_step)
    return [
        bpy.path.abspath(scene.render.frame_path(frame=fr))
        for fr in range(start, end + 1, step)
    ]


# [node] action.render_animation
# [feature] op:debug.render_animation
@refuse_when_unavailable
# Drives scene.frame_set(N) and a synchronous single-frame render through a
# bpy.app.timers chain. Output paths match the built-in Render Animation
# (scene.render.frame_path(frame=N) per frame). Between frames the event loop
# runs, so the Stop button click is processed before the next frame.
class DEBUG_OT_RenderAnimation(Operator):
    """Render the active frame range one frame at a time. Stop takes effect between frames"""

    bl_idname = "debug.render_animation"
    bl_label = "Render Animation"
    bl_options = {"REGISTER"}

    # Filled in on invoke when previous files are detected.
    _existing_count: int = 0

    @classmethod
    def poll(cls, _):
        refusal = render_start_refusal()
        if refusal:
            cls.poll_message_set(refusal)
            return False
        return True

    def invoke(self, context, _event):
        reason = render_anim_refusal(context.scene)
        if reason:
            self.report({"ERROR"}, reason)
            return {"CANCELLED"}
        # Skip the dialog when no prior frames would be overwritten.
        existing = [p for p in _expected_frame_paths(context) if os.path.exists(p)]
        if not existing:
            return self.execute(context)
        self._existing_count = len(existing)
        return context.window_manager.invoke_props_dialog(self, width=420)

    def draw(self, context):
        layout = self.layout
        layout.label(
            text=iface_(
                "Output directory already contains {count} "
                "matching frame file(s)."
            ).format(count=self._existing_count),
            icon="ERROR",
        )
        # [feature] hint:DEBUG_OT_RenderAnimation.they_will_be_deleted_once_the
        layout.label(text="They will be deleted once the first frame has rendered.")
        # [feature] hint:DEBUG_OT_RenderAnimation.click_ok_to_proceed_or_cancel
        layout.label(text="Click OK to proceed, or Cancel to abort.")

    def execute(self, context):
        scene = context.scene
        reason = render_anim_refusal(scene)
        if reason:
            self.report({"ERROR"}, reason)
            return {"CANCELLED"}
        # The previous frame files that would be overwritten, which go once
        # the first frame has rendered.
        stale = [p for p in _expected_frame_paths(context) if os.path.exists(p)]

        start = scene.frame_start
        end = scene.frame_end
        step = max(1, scene.frame_step)
        n_total = max(1, (end - start) // step + 1)

        _render_anim_state["running"] = True
        _render_anim_state["cancel"] = False
        _render_anim_state["current"] = 0
        _render_anim_state["total"] = n_total
        _render_anim_state["current_frame"] = start
        _render_anim_state["next_frame"] = start
        _render_anim_state["step"] = step
        _render_anim_state["end"] = end
        _render_anim_state["saved_filepath"] = scene.render.filepath
        _render_anim_state["saved_frame"] = scene.frame_current
        _render_anim_state["saved_subframe"] = scene.frame_subframe
        _render_anim_state["scene_uid"] = scene.session_uid
        _render_anim_state["stale"] = stale
        _render_anim_state["deleted"] = 0
        _render_anim_state["undeleted"] = []

        # [feature] msg:DEBUG_OT_RenderAnimation.render_animation_frames_step_frames
        self.report(
            {"INFO"},
            iface_(
                "Render Animation: frames {start}..{end} step {step} "
                "-> {total} frames"
            ).format(start=start, end=end, step=step, total=n_total),
        )
        bpy.app.timers.register(_render_anim_tick, first_interval=0.05)
        return {"FINISHED"}


# [node] action.stop_render_animation
# [feature] op:debug.stop_render_animation
@refuse_when_unavailable
class DEBUG_OT_StopRender(Operator):
    """Cancel the in-progress manual Render Animation.

    Flips the cancel flag; the timer-driven chain halts before the
    next frame is submitted. The in-progress frame (if any) keeps
    rendering to completion because Blender does not expose a clean
    mid-frame cancel from Python.
    """

    bl_idname = "debug.stop_render_animation"
    bl_label = "Stop"

    @classmethod
    def poll(cls, _):
        return _render_anim_state["running"]

    def execute(self, _):
        _render_anim_state["cancel"] = True
        # [feature] msg:DEBUG_OT_StopRender.stop_requested_in_flight_frame_will
        self.report(
            {"INFO"},
            iface_("Stop requested; in-flight frame will finish, then halt"),
        )
        return {"FINISHED"}


def is_render_anim_running() -> bool:
    """Helper for UI code to know whether to show the progress bar."""
    return _render_anim_state["running"]


def get_render_anim_progress() -> tuple[int, int, int]:
    """Return ``(current, total, current_frame)`` for the panel.

    ``current`` and ``total`` are frame *counts*; ``current_frame`` is the
    scene-frame number being rendered.  All zero when no render is in
    progress.
    """
    s = _render_anim_state
    return s["current"], s["total"], s["current_frame"]


classes = [
    WM_OT_OpenGitHubLink,
    DEBUG_OT_RunUUIDMigration,
    DEBUG_OT_ExecuteServer,
    DEBUG_OT_ExecuteShell,
    DEBUG_OT_DataSend,
    DEBUG_OT_DataReceive,
    DEBUG_OT_TransferWithoutBuild,
    DEBUG_OT_Build,
    DEBUG_OT_GitPull,
    DEBUG_OT_Compile,
    DEBUG_OT_BrowseLogPath,
    DEBUG_OT_ClearLogPath,
    DEBUG_OT_DeleteLog,
    DEBUG_OT_GitPullLocal,
    DEBUG_OT_RenderAnimation,
    DEBUG_OT_StopRender,
]
