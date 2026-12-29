# File: scenarios/bl_mcp_connect_and_paths.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# What the connection, console, screenshot and notebook tools are told must be
# what they use, judged by what the add-on received or what landed on disk.
#
# Subtests:
#   A. ``every_connect_argument_reaches_the_transport`` -- each connect tool's
#      path, port and container arrive at the communicator's connect call,
#      Docker over SSH included, whose directory is the Container Path.
#   B. ``refused_docker_ssh_keeps_the_container_path``
#   C. ``unwritable_log_path_is_refused`` -- set_console_log_path refuses what
#      the Debug panel marks under the field.
#   D. ``failed_log_write_is_shown_in_the_console`` -- once per cause.
#   E. ``blend_relative_output_needs_a_saved_file``
#   F. ``notebook_path_is_the_one_written`` -- an absolute or nameless path is
#      refused, and the URL of a written one is percent-encoded.
#   G. ``refusal_naming_ok_is_a_refusal`` -- the server's refusal of a path
#      that holds the letters of its success reply is reported as a refusal,
#      and no export is recorded.
#   H. ``silent_server_does_not_hang_the_notebook`` -- a server that accepts
#      the connection and never answers ends the export with an error.
#   I. ``notebook_url_is_readable_without_exporting`` -- get_connection_info
#      reports where Open URL would go and writes no notebook.
#   J. ``other_project_refusal_names_it`` -- Fetch and Delete Remote Data,
#      greyed while the connection is on another project, say so.
#   K. ``connection_warnings_are_readable`` -- get_connection_settings carries
#      the connection box's warning lines.
#   L. ``run_refusal_names_the_solved_animation``

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

# It captures the viewport, which needs an OpenGL context, so it is left out
# where Blender runs without one (PPF_BLENDER_HEADLESS=1, the Windows CI leg).
NEEDS_EVENT_LOOP = True


_DRIVER_BODY = r"""
import contextlib
import os
import shutil
import socket
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def refused(answer):
        return answer.get("status") == "error"

    tmp = tempfile.mkdtemp()
    root = dh.groups.get_addon_data(bpy.context.scene)
    state, ssh = root.state, root.ssh_state
    state.project_name = "connect_and_paths"

    # ----- A -----------------------------------------------------------------
    connection_ops = __import__(pkg + ".ui.connection_ops", fromlist=["com"])
    com = connection_ops.com
    names = ("connect_ssh", "connect_docker", "connect_linux_native",
             "connect_win_native", "connect_mac_native")
    real = {name: getattr(com, name) for name in names}
    real_module_exists = connection_ops.module_exists
    got = []

    def record(name):
        return lambda *args, **kwargs: got.append((name, args, kwargs))

    key = os.path.join(tmp, "key")
    base = {"host": "h", "username": "u", "key_path": key, "port": 2222}
    try:
        for name in names:
            setattr(com, name, record(name))
        connection_ops.module_exists = lambda *_args: True
        answers = [
            tool("connect_ssh", dict(base, remote_path="/plain/solver")),
            tool("connect_ssh", dict(base, remote_path="/inside/solver",
                                     container="box")),
            tool("connect_docker", {"container": "c", "path": "/d/solver",
                                    "port": 12001}),
            tool("connect_linux_native", {"path": os.path.join(tmp, "l"), "port": 12002}),
            tool("connect_win_native", {"path": os.path.join(tmp, "w"), "port": 12003}),
            tool("connect_mac_native", {"path": os.path.join(tmp, "m"), "port": 12004}),
        ]
        received = [
            (got[0][2]["path"], got[0][2]["container"], got[0][2]["port"]),
            (got[1][2]["path"], got[1][2]["container"], got[1][2]["port"]),
            (got[2][1][1], got[2][1][0], got[2][2]["server_port"]),
            got[3][1][:2], got[4][1][:2], got[5][1][:2],
        ]
        wanted = [
            ("/plain/solver", None, 2222), ("/inside/solver", "box", 2222),
            ("/d/solver", "c", 12001),
            (os.path.join(tmp, "l"), 12002), (os.path.join(tmp, "w"), 12003),
            (os.path.join(tmp, "m"), 12004),
        ]
        dh.record("A_every_connect_argument_reaches_the_transport",
                  not any(refused(a) for a in answers)
                  and [tuple(v) for v in received] == wanted,
                  {"received": received, "answers": [a.get("message") for a in answers]})

        unnamed = tool("connect_ssh", dict(base, username="", remote_path="/r"))
        dh.record("A_an_empty_username_leaves_no_at_sign",
                  unnamed.get("message") == "SSH connection initiated to h:2222",
                  {"answer": unnamed})

        # ----- B -------------------------------------------------------------
        ssh.docker_path = "/kept/path"
        bad = tool("connect_ssh", dict(base, host="", remote_path="/r", container="x"))
        dh.record("B_refused_docker_ssh_keeps_the_container_path",
                  refused(bad) and ssh.docker_path == "/kept/path",
                  {"answer": bad, "docker_path": ssh.docker_path})
    finally:
        for name, method in real.items():
            setattr(com, name, method)
        connection_ops.module_exists = real_module_exists

    # ----- C -----------------------------------------------------------------
    console_mod = __import__(pkg + ".models.console", fromlist=["console"])
    console = console_mod.console
    locked = os.path.join(tmp, "locked")
    os.mkdir(locked)
    os.chmod(locked, 0o500)
    # Asked of the filesystem: a superuser can write the folder all the same.
    unwritable = not os.access(locked, os.W_OK)
    target = os.path.join(locked, "console.log")
    state.log_file_path = ""
    answer = tool("set_console_log_path", {"log_file_path": target})
    marked = console_mod.log_path_refusal(target)
    dh.record("C_unwritable_log_path_is_refused",
              refused(answer) == unwritable == bool(marked)
              and state.log_file_path == ("" if unwritable else target),
              {"answer": answer, "marked": marked, "unwritable": unwritable})
    os.chmod(locked, 0o700)

    # ----- D -----------------------------------------------------------------
    state.max_console_lines = 1000

    def failures():
        text = console.get_or_create()
        return [line.body for line in text.lines
                if "Console log export failed" in line.body]

    state.log_file_path = tmp
    before = len(failures())
    for word in ("one", "two"):
        console.write(word)
        console.process_messages()
    shown = len(failures()) - before
    state.log_file_path = ""
    console.write("off")
    console.process_messages()
    state.log_file_path = tmp
    console.write("again")
    console.process_messages()
    again = len(failures()) - before
    state.log_file_path = ""
    dh.record("D_failed_log_write_is_shown_in_the_console",
              shown == 1 and again == 2,
              {"shown": shown, "after_reset": again, "lines": failures()})

    # ----- E -----------------------------------------------------------------
    unsaved_file = bpy.data.filepath == ""
    # Under --background there is no OpenGL context: the capture is refused
    # up front and writes nothing; with a window it writes the file.
    def capture_ok(answer, path):
        if bpy.app.background:
            return refused(answer) and "background" in answer.get("message", "") \
                and not os.path.exists(path)
        return answer.get("status") == "success" and os.path.isfile(path)

    work = os.path.join(tmp, "cwd")
    os.mkdir(work)
    with contextlib.chdir(work):
        unsaved = tool("capture_viewport_image",
                       {"filepath": "//shot.png", "max_size": 64})
        stray = os.listdir(work)
        project = os.path.join(tmp, "project")
        os.mkdir(project)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.join(project, "p.blend"))
        saved = tool("capture_viewport_image",
                     {"filepath": "//shot.png", "max_size": 64})
    dh.record("E_blend_relative_output_needs_a_saved_file",
              unsaved_file and refused(unsaved) and "saved" in unsaved.get("message", "")
              and stray == []
              and capture_ok(saved, os.path.join(project, "shot.png")),
              {"unsaved": unsaved, "stray": stray, "saved": saved})

    # ----- F -----------------------------------------------------------------
    root = dh.groups.get_addon_data(bpy.context.scene)
    root.state.project_name = "connect_and_paths"
    root.state.jupyter_last_export = ""
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle()
    folder = "rig-notebook-%d" % os.getpid()
    unexported = tool("get_connection_info").get("jupyter")
    absolute = tool("export_jupyter_notebook", {"filepath": "/" + folder + "/a.ipynb"})
    nameless = tool("export_jupyter_notebook", {"filepath": folder + "/.ipynb"})
    kept = root.state.jupyter_last_export
    relative = folder + "/a #1.ipynb"
    wrote = tool("export_jupyter_notebook", {"filepath": relative})
    # The server writes under the examples folder of the tree its binary sits
    # in, which for a target/<backend>/release build is <repo>/target.
    places = [os.path.join(LOCAL_PATH, *middle, "examples", folder, "a #1.ipynb")
              for middle in ((), ("target",))]
    written = [path for path in places if os.path.isfile(path)]
    existed = len(written) == 1
    found = written[0] if written else places[0]
    # Where Open URL would go, read without writing the notebook again.
    stamp = os.path.getmtime(found) if existed else 0.0
    read_back = tool("get_connection_info").get("jupyter") or {}
    untouched = existed and os.path.getmtime(found) == stamp
    removed = tool("delete_jupyter_notebook")
    gone = not os.path.exists(found)
    if os.path.isdir(os.path.dirname(found)):
        shutil.rmtree(os.path.dirname(found))
    dh.record("F_notebook_path_is_the_one_written",
              refused(absolute) and refused(nameless) and kept == ""
              and wrote.get("status") == "success" and existed
              and wrote.get("url", "").endswith("/lab/tree/%s/a%%20%%231.ipynb" % folder)
              and removed.get("status") == "success" and gone,
              {"absolute": absolute, "nameless": nameless, "wrote": wrote,
               "existed": existed, "removed": removed, "gone": gone})

    # ----- I -----------------------------------------------------------------
    after_delete = tool("get_connection_info").get("jupyter")
    empty = {"port": root.state.jupyter_port, "last_export": None,
             "last_export_server": None, "url": None}
    dh.record("I_notebook_url_is_readable_without_exporting",
              unexported == empty and after_delete == empty and untouched
              and read_back.get("last_export") == relative
              and read_back.get("url") == wrote.get("url"),
              {"unexported": unexported, "read_back": read_back,
               "after_delete": after_delete, "untouched": untouched})

    # ----- J -----------------------------------------------------------------
    # A connection still on another project than the scene names greys Fetch
    # and Delete Remote Data; the refusals say so.
    com.switch_project("elsewhere")
    dh.settle_idle()
    fetch = tool("fetch_animation")
    delete = tool("delete_remote_data")
    com.switch_project(root.state.project_name)
    dh.settle_idle()
    after = tool("fetch_animation")
    dh.record("J_other_project_refusal_names_it",
              all(refused(a) and "'elsewhere'" in str(a) for a in (fetch, delete))
              and "elsewhere" not in str(after),
              {"fetch": fetch, "delete": delete, "after": after})

    # ----- K -----------------------------------------------------------------
    # The warning lines of the connection box, read from the settings. The
    # ping warning weighs the idle stop in force: the connected server's when
    # its answer reports one, else the setting a Start Server would use. The
    # last answer outlives a server that crashed or stopped itself: with none
    # running, the setting is what counts.
    utils = __import__(pkg + ".core.utils", fromlist=["x"])
    quiet = tool("get_connection_settings").get("warnings")
    props = root.ssh_state
    kept_type, kept_path = props.server_type, props.win_native_path
    kept_ping, kept_idle = props.ping_interval, props.server_idle_timeout
    real_long = utils.windows_long_paths_enabled
    com_cls = type(__import__(pkg + ".core.client", fromlist=["x"]).communicator)
    real_response = com_cls.response
    real_running = com_cls.is_server_running

    def answered(response, running=True):
        com_cls.response = property(lambda self: dict(response))
        com_cls.is_server_running = lambda self: running
        try:
            return tool("get_connection_settings").get("warnings")
        finally:
            com_cls.response = real_response
            com_cls.is_server_running = real_running

    try:
        props.ping_interval, props.server_idle_timeout = 60, 30
        pinged = answered({})
        server_off = answered({"idle_timeout_s": 0})
        server_gone = answered({"idle_timeout_s": 0}, running=False)
        props.server_idle_timeout = 0
        server_stops = answered({"idle_timeout_s": 30})
        props.ping_interval, props.server_idle_timeout = kept_ping, kept_idle
        utils.windows_long_paths_enabled = lambda: False
        props.server_type = "WIN_NATIVE"
        props.win_native_path = "C:\\" + "a" * 250
        long_path = tool("get_connection_settings").get("warnings")
        props.win_native_path = "C:\\a"
        short_path = tool("get_connection_settings").get("warnings")
        utils.windows_long_paths_enabled = lambda: True
        props.win_native_path = "C:\\" + "a" * 250
        enabled = tool("get_connection_settings").get("warnings")
    finally:
        com_cls.response = real_response
        com_cls.is_server_running = real_running
        utils.windows_long_paths_enabled = real_long
        props.server_type, props.win_native_path = kept_type, kept_path
        props.ping_interval, props.server_idle_timeout = kept_ping, kept_idle
    dh.record("K_connection_warnings_are_readable",
              quiet == [] and short_path == [] and enabled == []
              and server_off == []
              and len(server_gone or []) == 1 and "server_idle_timeout" in server_gone[0]
              and len(pinged or []) == 1 and "server_idle_timeout" in pinged[0]
              and len(server_stops or []) == 1
              and "connected server's idle stop" in server_stops[0]
              and len(long_path or []) == 1 and "too long" in long_path[0],
              {"quiet": quiet, "pinged": pinged, "server_off": server_off,
               "server_gone": server_gone,
               "server_stops": server_stops, "long": long_path,
               "short": short_path, "enabled": enabled})

    # ----- L -----------------------------------------------------------------
    # Run is greyed while the scene holds a solved animation, which the panel
    # says under the buttons; the refusal says it too.
    solver_ui = __import__(pkg + ".ui.solver", fromlist=["x"])
    bare = tool("run_simulation")
    real_blocks = solver_ui.local_animation_blocks_run
    solver_ui.local_animation_blocks_run = lambda _c: True
    try:
        cached = tool("run_simulation")
    finally:
        solver_ui.local_animation_blocks_run = real_blocks
    dh.record("L_run_refusal_names_the_solved_animation",
              refused(bare) and "clear_local_animation" not in str(bare)
              and refused(cached) and "clear_local_animation" in str(cached),
              {"bare": bare, "cached": cached})

    # ----- G -----------------------------------------------------------------
    escaping = tool("export_jupyter_notebook",
                    {"filepath": "../../%s-LOOK.ipynb" % folder})
    dh.record("G_refusal_naming_ok_is_a_refusal",
              refused(escaping) and "sandbox" in str(escaping)
              and root.state.jupyter_last_export == "",
              {"answer": escaping, "recorded": root.state.jupyter_last_export})

    # ----- H -----------------------------------------------------------------
    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen(1)

    def open_silent():
        s = socket.create_connection(silent.getsockname())
        # The longest the check waits: an exchange that sets no limit of its
        # own is cut off by this one, later than the limit below.
        s.settimeout(30.0)
        return s

    backends = __import__(pkg + ".core.backends", fromlist=["x"])
    instance = com.connection.instance
    limit = getattr(backends, "_TRANSFER_CHANNEL_TIMEOUT_S")
    backends._TRANSFER_CHANNEL_TIMEOUT_S = 1.0
    instance.open_channel = open_silent
    try:
        began = time.time()
        stalled = tool("export_jupyter_notebook", {"filepath": folder + "/s.ipynb"})
        took = time.time() - began
    finally:
        del instance.open_channel
        backends._TRANSFER_CHANNEL_TIMEOUT_S = limit
        silent.close()
    dh.record("H_silent_server_does_not_hang_the_notebook",
              refused(stalled) and took < 10.0 and root.state.jupyter_last_export == "",
              {"answer": stalled, "seconds": took})

except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


_DRIVER_TEMPLATE = dl.DRIVER_LIB + _DRIVER_BODY


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        _DRIVER_TEMPLATE
        .replace("<<LOCAL_PATH>>", REPO_ROOT_POSIX)
        .replace("<<SERVER_PORT>>", str(ctx.server_port))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
