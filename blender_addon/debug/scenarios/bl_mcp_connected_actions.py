# File: scenarios/bl_mcp_connected_actions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The MCP tools for panel functions that act through a live connection,
# round-tripped against the rig's own server.
#
# ``bl_mcp_panel_actions`` covers these tools disconnected, where each one
# refuses or answers from state alone. Here they run for real: the scene is
# uploaded without a build and then built through the debug panel's two
# buttons, a shell command runs on the solver host (this machine, for the
# native connection the rig uses) and its result is read back, and the status
# and build tools report what the connection holds. One pinned unit plane
# keeps the build small. Nothing is simulated.
#
# The tools are called through the handler registry, so each call runs the
# validation and the connection gate an MCP call runs; the transport is
# covered by the other MCP scenarios.
#
# Assertions:
#   A. ``solver_builds_while_connected`` -- list_solver_builds reports this
#      tree's builds, with no refusal for the device the connection runs.
#   B. ``transfer_without_build_then_build`` -- debug_transfer_without_build
#      uploads the scene and leaves it waiting for a build, and
#      build_remote_scene then builds it to Ready to Run.
#   C. ``shell_command_result_reads_back`` -- execute_shell_command runs an
#      echo, and get_shell_command_result reports its exit code 0 and its
#      line of output.
#   D. ``remote_status_reports_the_connection`` -- get_remote_status, connected
#      and built, reports the session folder under the connection's root, no
#      crash kind, and no violations for a scene that built.
#   E. ``refused_upload_deletes_nothing`` -- with a scene that does not encode
#      (a deforming collider with no capture), with a project name the server
#      cannot hold, and while a Transfer or Run is encoding the scene (when
#      build_remote_scene is refused too), debug_transfer_without_build is
#      refused and the server keeps the built scene.
#   F. ``upload_without_build_records_the_scene`` -- after the sheet is moved,
#      Transfer without Build deletes the server's data and uploads the new
#      scene, and the scene records the world matrix it sent, which a fetch
#      places frames by. The operator is driven by hand, since its modal,
#      which uploads once the delete has answered, does not run while the
#      driver holds the main thread.
#   G. ``aborted_upload_is_not_reported_as_done`` -- a Transfer without Build
#      stopped by abort_operation ends with an error, not "Transfer completed".
#   H. ``a_later_connection_receives_nothing`` -- when the connection goes
#      while Transfer without Build waits for its delete, the operator ends,
#      and the next connection's server gets no upload from it.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# RUNS ON THE REAL BACKEND: it builds a scene on the rig's server, which the
# frontend does for real, and never steps the solver.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_connected_actions"


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        # What a tools/call runs: argument validation, the connection gate,
        # the handler, and the error mapping.
        return registry[name]["func"](arguments or {})

    def wait(predicate, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if predicate():
                return True
            time.sleep(0.05)
        return False

    plane = dh.reset_scene_to_pinned_plane(name="ConnectedSheet")
    root = dh.configure_state(project_name=PROJECT, frame_count=4)
    cloth = dh.api.solver.create_group("Cloth", "SHELL")
    cloth.add(plane.name)
    cloth.create_pin(plane.name, "AllPin")
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.log("connected")

    # ----- A. the builds, connected ---------------------------------------
    builds = tool("list_solver_builds")
    found = builds.get("builds") or {}
    device = root.ssh_state.native_device
    dh.record("A_solver_builds_while_connected",
              builds.get("status") == "success" and builds.get("location") == "local"
              and bool(found.get(device)) and builds.get("selection_refused") is None,
              {"builds": builds, "device": device})

    # ----- B. upload without a build, then build ----------------------------
    uploaded = tool("debug_transfer_without_build")
    waiting = wait(lambda: not dh.com.busy()
                   and dh.facade.engine.state.solver.name == "NO_BUILD", 60.0)
    after_upload = tool("get_remote_status")
    built = tool("build_remote_scene")
    ready = wait(lambda: not dh.com.busy()
                 and dh.facade.engine.state.solver.name in ("READY", "FAILED"), 120.0)
    after_build = tool("get_remote_status")
    dh.record("B_transfer_without_build_then_build",
              uploaded.get("status") == "success" and waiting
              and built.get("status") == "success" and ready
              and dh.facade.engine.state.solver.name == "READY",
              {"uploaded": uploaded, "after_upload": after_upload.get("current_status"),
               "built": built, "after_build": after_build.get("current_status"),
               "solver": dh.facade.engine.state.solver.name,
               "error": after_build.get("error")})

    # ----- C. a shell command and its result ----------------------------------
    sent = tool("execute_shell_command", {"shell_command": "echo mcp-shell-ok"})
    ran = wait(lambda: dh.com.exec_output is not None and not dh.com.busy(), 30.0)
    shell = tool("get_shell_command_result")
    dh.record("C_shell_command_result_reads_back",
              sent.get("status") == "success" and ran
              and shell.get("exit_code") == 0
              and any("mcp-shell-ok" in line for line in shell.get("stdout") or []),
              {"sent": sent, "result": shell})

    # ----- D. the status, connected and built ----------------------------------
    status = tool("get_remote_status")
    folder = status.get("session_folder") or ""
    dh.record("D_remote_status_reports_the_connection",
              status.get("status") == "success" and folder.endswith("/session")
              and folder.startswith(dh.com.normalized_remote_root())
              and status.get("crash_kind") == "" and status.get("violations") == []
              and isinstance(status.get("exemptions"), list),
              {"session_folder": folder, "crash_kind": status.get("crash_kind"),
               "violations": status.get("violations"),
               "remote_root": dh.com.normalized_remote_root()})

    # ----- E. a refused upload leaves the server's data ------------------------
    state = dh.groups.get_addon_data(bpy.context.scene).state

    def answered():
        # A status request is answered after every command queued before it
        # (commands go first, the poll after), so a delete or upload the
        # refused call left behind would have run by now: a wait for the
        # answer, in place of a fixed few seconds that proved less on a
        # loaded host and cost more on an idle one.
        asked = dh.com.query({}, "settling")
        return asked and wait(lambda: not dh.com.busy(), 30.0)

    def kept():
        answered()
        return (dh.facade.engine.state.solver.name,
                dh.com.info.response.get("data"))

    encoding = __import__(pkg + ".core.encode_progress", fromlist=["begin"])
    encoding.begin(2, "Encoding scene geometry...")
    try:
        during = [tool("debug_transfer_without_build"), tool("build_remote_scene")]
    finally:
        encoding.end()
    after_during = kept()
    mesh = bpy.data.meshes.new("Wall")
    mesh.from_pydata([(0, 0, -3), (1, 0, -3), (0, 1, -3)], [], [(0, 1, 2)])
    wall = bpy.data.objects.new("Wall", mesh)
    bpy.context.collection.objects.link(wall)
    walls = dh.api.solver.create_group("Walls", "STATIC")
    walls.add(wall.name)
    wall.shape_key_add(name="Basis")
    key = wall.shape_key_add(name="Moved")
    key.data[0].co.z = -2.0
    key.value = 0.0
    key.keyframe_insert("value", frame=1)
    key.value = 1.0
    key.keyframe_insert("value", frame=4)
    unencoded = tool("debug_transfer_without_build")
    after_unencoded = kept()
    wall.shape_key_clear()
    state.project_name = "bad name"
    misnamed = tool("debug_transfer_without_build")
    after_misnamed = kept()
    state.project_name = PROJECT
    dh.record("E_refused_upload_deletes_nothing",
              all(a.get("status") == "error" for a in during)
              and after_during == ("READY", "READY")
              and unencoded.get("status") == "error" and misnamed.get("status") == "error"
              and after_unencoded == ("READY", "READY")
              and after_misnamed == ("READY", "READY"),
              {"during": during, "after_during": after_during,
               "unencoded": unencoded, "after_unencoded": after_unencoded,
               "misnamed": misnamed, "after_misnamed": after_misnamed})

    # ----- F. an upload without a build records what it sent ------------------
    before = dict(state.get_transfer_world())
    plane.location.x += 1.0
    bpy.context.view_layer.update()
    debug_ui = __import__(pkg + ".ui.debug_ops",
                          fromlist=["DEBUG_OT_TransferWithoutBuild"])
    operator = debug_ui.DEBUG_OT_TransferWithoutBuild

    class _WindowManager:
        def event_timer_add(self, *a, **kw):
            return object()

        def event_timer_remove(self, timer):
            pass

        def modal_handler_add(self, op):
            pass

    class _Context:
        window_manager = _WindowManager()

        def __getattr__(self, name):
            return getattr(bpy.context, name)

    class _Timer:
        type = "TIMER"

    class _Operator:
        reports = []

        def __getattr__(self, name):
            for klass in operator.__mro__:
                if name in klass.__dict__:
                    attr = klass.__dict__[name]
                    return (attr.__get__(self, type(self))
                            if hasattr(attr, "__get__") else attr)
            raise AttributeError(name)

        def report(self, kind, message):
            self.reports.append((sorted(kind), message))

    press = _Operator()
    answers = [press.execute(_Context())]

    def step():
        if answers[-1] in ({"RUNNING_MODAL"}, {"PASS_THROUGH"}):
            answers.append(press.modal(_Context(), _Timer()))
        return answers[-1] in ({"FINISHED"}, {"CANCELLED"})

    ended = wait(step, 60.0)
    landed = ended and wait(lambda: not dh.com.busy()
                            and dh.facade.engine.state.solver.name == "NO_BUILD", 60.0)
    record = state.get_transfer_world()
    shifted = [uuid for uuid, matrix in record.items()
               if uuid in before and matrix != before[uuid]]
    dh.record("F_upload_without_build_records_the_scene",
              answers[-1] == {"FINISHED"} and landed and bool(shifted),
              {"answer": sorted(answers[-1]), "reports": press.reports,
               "landed": landed, "before": before, "after": record,
               "engine": repr(dh.facade.engine.state)})

    # ----- G. an upload aborted ----------------------------------------------
    press = _Operator()
    press.reports = []
    answers = [press.execute(_Context())]
    aborted = tool("abort_operation")
    ended = wait(step, 60.0)
    dh.record("G_aborted_upload_is_not_reported_as_done",
              aborted.get("status") == "success" and ended
              and press.reports[-1][0] == ["ERROR"],
              {"aborted": aborted, "answer": sorted(answers[-1]),
               "reports": press.reports})

    # ----- H. the connection goes during the delete ----------------------------
    wait(lambda: not dh.com.busy(), 60.0)
    tool("build_remote_scene")
    built_again = wait(lambda: not dh.com.busy()
                       and dh.facade.engine.state.solver.name == "READY", 120.0)
    press = _Operator()
    press.reports = []
    answers = [press.execute(_Context())]
    deleting = getattr(press, "_mode", None)
    deleted = wait(lambda: dh.com.info.response.get("data") == "NO_DATA", 30.0)
    tool("disconnect")
    wait(lambda: not dh.com.is_connected(), 30.0)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    ended = wait(step, 30.0)
    answered()
    dh.record("H_a_later_connection_receives_nothing",
              built_again and deleting == "delete" and deleted and ended
              and answers[-1] == {"CANCELLED"}
              and dh.com.info.response.get("data") == "NO_DATA",
              {"mode": deleting, "answer": sorted(answers[-1]),
               "reports": press.reports,
               "data": dh.com.info.response.get("data")})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + (
        _DRIVER_BODY
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 300.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
