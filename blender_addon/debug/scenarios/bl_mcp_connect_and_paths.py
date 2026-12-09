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

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)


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
              and stray == [] and saved.get("status") == "success"
              and os.path.isfile(os.path.join(project, "shot.png")),
              {"unsaved": unsaved, "stray": stray, "saved": saved})

    # ----- F -----------------------------------------------------------------
    root = dh.groups.get_addon_data(bpy.context.scene)
    root.state.project_name = "connect_and_paths"
    root.state.jupyter_last_export = ""
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT,
               project_name=root.state.project_name)
    dh.settle_idle()
    folder = "rig-notebook-%d" % os.getpid()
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
