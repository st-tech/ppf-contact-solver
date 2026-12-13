# File: scenarios/bl_mcp_runtime_offline.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# MCP runtime tools with no connection: a refused call writes nothing, and a
# tool reports what it really did.
#
# The tools are called through the handler registry, so each call runs the
# validation an MCP call runs.
#
# Assertions:
#   A. ``refused_connect_writes_nothing`` -- connect_ssh and
#      connect_linux_native refused by the Connect button's own checks leave
#      every connection setting as it was.
#   B. ``empty_project_name_is_refused`` -- connect refuses an empty project
#      name as the button does, and neither it nor a read fills one in.
#   C. ``refused_debug_calls_write_nothing`` -- debug_data_send,
#      execute_server_command and execute_shell_command (offline, and with an
#      empty command) and delete_log_file (a missing file) leave the Debug
#      panel's fields as they were.
#   D. ``log_path_set_cleared_and_kept`` -- set_console_log_path makes console
#      lines land in the file and "" stops that; delete_log_file refuses a
#      file the field does not hold and leaves the log where it was.
#   E. ``jupyter_port_round_trips`` -- set_scene_parameters writes the
#      JupyterLab port and get_scene_parameters reports it.
#   F. ``capture_writes_what_it_reports`` -- capture_viewport_image refuses a
#      path with no image suffix, a missing folder and a size under 4, and
#      writes the file, format and size it reports at 50% scene resolution.
#   G. ``edit_mode_measures_the_edited_mesh`` -- get_average_edge_length in
#      Edit Mode measures the mesh as edited.
#   H. ``empty_gpu_uuid_is_refused`` -- set_solver_gpu with an empty uuid
#      changes nothing.
#   I. ``job_and_debug_outcomes_read_back`` -- how a capture, a bake and a
#      local git pull ended, which their buttons only report in the status
#      bar, is read back with get_modal_job_status and
#      get_debug_operation_results. The operators' own ending code is driven
#      by hand: the driver holds the main thread, so no modal timer fires.
#   J. ``bake_that_raises_ends_the_job`` -- a bake whose frame raises is not
#      left running, and get_modal_job_status says why it ended.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True
BACKENDS = ("real",)

# It captures the viewport, which needs an OpenGL context, so it is left out
# where Blender runs without one (PPF_BLENDER_HEADLESS=1, the Windows CI leg).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import io
import os
import tempfile
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def refused(answer):
        return answer.get("status") == "error"

    plane = dh.reset_scene_to_pinned_plane(name="RuntimeSheet")
    root = dh.groups.get_addon_data(bpy.context.scene)
    state, ssh = root.state, root.ssh_state
    state.project_name = "runtime_offline"
    tmp = tempfile.mkdtemp()

    def settings():
        return {p.identifier: getattr(ssh, p.identifier)
                for p in ssh.bl_rna.properties
                if not p.is_readonly and p.identifier != "rna_type"}

    # ----- A -----------------------------------------------------------------
    ssh.server_type = "CUSTOM"
    ssh.host = "kept-host"
    before = settings()
    bad_ssh = tool("connect_ssh", {"host": "", "username": "u", "key_path": "/k",
                                   "remote_path": "/r"})
    after_ssh = settings()
    bad_native = tool("connect_linux_native", {"path": "", "port": 12345})
    dh.record("A_refused_connect_writes_nothing",
              refused(bad_ssh) and refused(bad_native)
              and after_ssh == before and settings() == before,
              {"ssh": bad_ssh, "native": bad_native,
               "changed": sorted(k for k, v in settings().items() if before[k] != v)})

    # ----- B -----------------------------------------------------------------
    ssh.linux_native_path = tmp
    state.project_name = ""
    tool("get_connection_settings")
    tool("list_solver_builds")
    empty = tool("connect")
    kept_empty = state.project_name
    state.project_name = "runtime_offline"
    dh.record("B_empty_project_name_is_refused",
              refused(empty) and "project name is empty" in empty.get("message", "")
              and kept_empty == "",
              {"connect": empty, "project_name": kept_empty})

    # ----- C -----------------------------------------------------------------
    state.data_size = 3
    state.server_script = "--kept 1"
    state.shell_command = "kept"
    state.use_shell = False
    state.log_file_path = ""
    calls = {
        "send": tool("debug_data_send", {"data_size_mb": 7}),
        "server": tool("execute_server_command", {"server_script": "--x 2"}),
        "shell": tool("execute_shell_command", {"shell_command": "echo x"}),
        "empty": tool("execute_shell_command", {"shell_command": "   "}),
        "delete": tool("delete_log_file",
                       {"log_file_path": os.path.join(tmp, "absent.log")}),
    }
    fields = (state.data_size, state.server_script, state.shell_command,
              state.use_shell, state.log_file_path)
    dh.record("C_refused_debug_calls_write_nothing",
              all(refused(a) for a in calls.values())
              and "empty" in calls["empty"].get("message", "")
              and fields == (3, "--kept 1", "kept", False, ""),
              {"fields": fields,
               "answers": {k: a.get("message") for k, a in calls.items()}})

    # ----- D -----------------------------------------------------------------
    console = __import__(pkg + ".models.console", fromlist=["console"]).console
    log = os.path.join(tmp, "console.log")
    other = os.path.join(tmp, "other.log")
    set_log = tool("set_console_log_path", {"log_file_path": log})
    console.write("line-while-logging")
    console.process_messages()
    logged = os.path.exists(log) and "line-while-logging" in open(log).read()
    with open(other, "w") as handle:
        handle.write("old\n")
    deleted = tool("delete_log_file", {"log_file_path": other})
    kept_path = state.log_file_path
    cleared = tool("set_console_log_path", {"log_file_path": ""})
    console.write("line-after-clear")
    console.process_messages()
    dh.record("D_log_path_set_cleared_and_kept",
              set_log.get("status") == "success" and logged
              and deleted.get("status") == "error" and os.path.exists(other)
              and kept_path == log and cleared.get("status") == "success"
              and state.log_file_path == ""
              and "line-after-clear" not in open(log).read(),
              {"set": set_log, "deleted": deleted, "kept_path": kept_path})

    # ----- E -----------------------------------------------------------------
    wrote = tool("set_scene_parameters", {"jupyter_port": 8123})
    read = tool("get_scene_parameters")["parameters"].get("jupyter_port")
    dh.record("E_jupyter_port_round_trips",
              wrote.get("status") == "success" and state.jupyter_port == 8123
              and read == 8123,
              {"wrote": wrote, "read": read})

    # ----- F -----------------------------------------------------------------
    render = bpy.context.scene.render
    render.resolution_percentage = 50
    saved = (render.filepath, render.resolution_x, render.resolution_y,
             render.resolution_percentage, render.use_file_extension,
             render.image_settings.file_format)
    bad = {
        "suffix": tool("capture_viewport_image",
                       {"filepath": os.path.join(tmp, "noext")}),
        "folder": tool("capture_viewport_image",
                       {"filepath": os.path.join(tmp, "absent", "a.png")}),
        "size": tool("capture_viewport_image",
                     {"filepath": os.path.join(tmp, "b.png"), "max_size": -5}),
    }
    shot_path = os.path.join(tmp, "shot.jpg")
    shot = tool("capture_viewport_image", {"filepath": shot_path, "max_size": 200})
    written = None
    if os.path.exists(shot_path):
        image = bpy.data.images.load(shot_path)
        written = (list(image.size), image.file_format)
        bpy.data.images.remove(image)
    restored = (render.filepath, render.resolution_x, render.resolution_y,
                render.resolution_percentage, render.use_file_extension,
                render.image_settings.file_format) == saved
    # Under --background there is no OpenGL context: the capture is refused up
    # front, writes nothing and leaves the render settings as they were.
    capture_refused = (refused(shot) and "background" in shot.get("message", "")
                       and written is None)
    dh.record("F_capture_writes_what_it_reports",
              all(refused(a) for a in bad.values())
              and (capture_refused if bpy.app.background else
                   shot.get("status") == "success"
                   and shot.get("filepath") == shot_path
                   and written == (shot.get("resolution"), "JPEG"))
              and restored,
              {"shot": shot, "written": written, "restored": restored,
               "bad": {k: a.get("message") for k, a in bad.items()}})

    # ----- G -----------------------------------------------------------------
    plane = bpy.data.objects["RuntimeSheet"]
    bpy.context.view_layer.objects.active = plane
    plane.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT")
    import bmesh
    mesh = bmesh.from_edit_mesh(plane.data)
    for vertex in mesh.verts:
        vertex.co *= 10.0
    bmesh.update_edit_mesh(plane.data)
    edge = tool("get_average_edge_length", {"object_name": plane.name})
    bpy.ops.object.mode_set(mode="OBJECT")
    dh.record("G_edit_mode_measures_the_edited_mesh",
              abs(edge.get("average_edge_length", 0.0) - 10.0) < 1e-5,
              {"answer": edge})

    # ----- H -----------------------------------------------------------------
    ssh.solver_gpu_index = -1
    ssh.solver_gpu_uuid = ""
    gpu = tool("set_solver_gpu", {"uuid": ""})
    dh.record("H_empty_gpu_uuid_is_refused",
              refused(gpu) and ssh.solver_gpu_index == -1,
              {"answer": gpu, "index": ssh.solver_gpu_index})

    # ----- I -----------------------------------------------------------------
    import types

    static = __import__(pkg + ".ui.dynamics.static_deform_ops", fromlist=["x"])
    pins = __import__(pkg + ".ui.dynamics.pin_capture_ops", fromlist=["x"])
    bake = __import__(pkg + ".ui.dynamics.bake_ops", fromlist=["x"])
    debug_ops = __import__(pkg + ".ui.debug_ops", fromlist=["x"])
    timer = types.SimpleNamespace(type="TIMER")
    stub = types.SimpleNamespace(
        report=lambda kind, message: None,
        _teardown=lambda context: None,
    )
    static._capture_job.update(aborted=True, error="rig static failure")
    static._ModalCaptureBase.modal(stub, bpy.context, timer)
    static._reset_job()
    pins._capture_job.update(aborted=True, error="rig pin failure")
    pins.OBJECT_OT_CapturePinDeformation.modal(stub, bpy.context, timer)
    pins._reset_job()
    bake._bake_job.update(aborted=True)
    # The modal hands each tick to the method of that name, as the operator
    # object does, so a stand-in carries it bound.
    bake_abort_stub = types.SimpleNamespace(
        report=stub.report, _teardown=stub._teardown)
    bake_abort_stub._modal_tick = types.MethodType(
        bake._ModalBakeBase._modal_tick, bake_abort_stub)
    bake._ModalBakeBase.modal(bake_abort_stub, bpy.context, timer)
    bake._reset_job()
    outcomes = tool("get_modal_job_status").get("last_outcomes") or {}

    pull = debug_ops.DEBUG_OT_GitPullLocal
    pull._process = types.SimpleNamespace(poll=lambda: 1)
    pull_stub = type("Pull", (), {
        "_process": pull._process,
        "_stderr": io.BytesIO(b"rig pull failure"),
        "report": lambda self, k, m: None})()
    pull.on_complete(pull_stub, bpy.context)
    pulled = tool("get_debug_operation_results").get("local_git_pull") or {}
    pull._process = None
    dh.record("I_job_and_debug_outcomes_read_back",
              outcomes.get("static_deformation_capture", {}).get("message")
              == "rig static failure"
              and outcomes.get("pin_deformation_capture", {}).get("message")
              == "rig pin failure"
              and outcomes.get("bake", {}).get("level") == "INFO"
              and pulled.get("exit_code") == 1
              and pulled.get("error") == "rig pull failure",
              {"outcomes": outcomes, "pull": pulled})

    # ----- J -----------------------------------------------------------------
    def failing_tick():
        raise RuntimeError("rig frame failure")

    real_tick = bake._tick_job
    bake._bake_job.update(active=True, aborted=False, objects=[])
    bake._tick_job = failing_tick
    bake_stub = types.SimpleNamespace(
        report=lambda kind, message: None,
        _teardown=lambda context: bake._reset_job(),
    )
    bake_stub._modal_tick = types.MethodType(
        bake._ModalBakeBase._modal_tick, bake_stub)
    try:
        ended = bake._ModalBakeBase.modal(bake_stub, bpy.context, timer)
    except RuntimeError:
        ended = None
    finally:
        bake._tick_job = real_tick
    running = bake.is_bake_running()
    bake._reset_job()
    failed = (tool("get_modal_job_status").get("last_outcomes") or {}).get("bake", {})
    dh.record("J_bake_that_raises_ends_the_job",
              ended == {"CANCELLED"} and not running
              and failed.get("level") == "ERROR"
              and "rig frame failure" in failed.get("message", ""),
              {"ended": str(ended), "running": running, "outcome": failed})

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 120.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
