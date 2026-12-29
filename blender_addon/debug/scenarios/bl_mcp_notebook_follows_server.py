# File: scenarios/bl_mcp_notebook_follows_server.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A notebook lives on the solver host that wrote it.
#
# export_jupyter_notebook records the path it wrote, and the solver server
# answers OK to a delete of a notebook it does not hold. After a reconnect to
# another server, delete_jupyter_notebook therefore reported "Deleted ..." and
# cleared the record while the notebook stayed on the server that held it.
#
#   A. delete_over_another_server_is_refused: the notebook is exported over
#      the rig's server; the connection is then made to another server (a
#      different port), and delete_jupyter_notebook is refused naming the
#      other server, leaving the record and the file.
#   B. delete_over_the_same_server_deletes: reconnected to the rig's server,
#      the delete removes the file and the record.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True
BACKENDS = ("real",)

_DRIVER_BODY = r"""
import os
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
OTHER_PORT = SERVER_PORT + 1
PROJECT = "mcp_notebook_server"

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()

    def tool(name, arguments=None):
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

    def drop():
        tool("disconnect")
        wait(lambda: not dh.com.is_connected(), 15.0)

    dh.reset_scene_to_pinned_plane(name="NotebookSheet")
    root = dh.configure_state(project_name=PROJECT, frame_count=4)
    root.state.jupyter_last_export = ""
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.settle_idle()
    folder = "rig-notebook-server-%d" % os.getpid()
    relative = folder + "/b.ipynb"
    wrote = tool("export_jupyter_notebook", {"filepath": relative})
    places = [os.path.join(LOCAL_PATH, *middle, "examples", folder, "b.ipynb")
              for middle in ((), ("target",))]
    written = [path for path in places if os.path.isfile(path)]
    found = written[0] if len(written) == 1 else places[0]

    # ----- A -----------------------------------------------------------------
    drop()
    selected, path_field, backend_type = dh.platform_native()
    device = dh.resolve_native_device(backend_type, LOCAL_PATH)
    root.ssh_state.docker_port = OTHER_PORT
    dh.com.connect_linux_native(LOCAL_PATH, OTHER_PORT, device)
    connected = wait(lambda: dh.com.is_connected(), 30.0)
    refused_delete = tool("delete_jupyter_notebook")
    named_server = tool("get_connection_info")["jupyter"].get("last_export_server")
    dh.record("A_delete_over_another_server_is_refused",
              wrote.get("status") == "success" and os.path.isfile(found)
              and connected and refused_delete.get("status") == "error"
              and "another server" in refused_delete.get("message", "")
              and root.state.jupyter_last_export == relative
              and bool(named_server)
              and named_server == root.state.jupyter_last_export_server
              and os.path.isfile(found),
              {"named_server": named_server, "wrote": wrote, "connected": connected, "answer": refused_delete,
               "record": root.state.jupyter_last_export, "file": found,
               "file_exists": os.path.isfile(found)})

    # ----- B -----------------------------------------------------------------
    drop()
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.settle_idle()
    deleted = tool("delete_jupyter_notebook")
    dh.record("B_delete_over_the_same_server_deletes",
              deleted.get("status") == "success" and not os.path.exists(found)
              and root.state.jupyter_last_export == ""
              and tool("get_connection_info")["jupyter"].get("last_export_server") is None,
              {"answer": deleted, "file_exists": os.path.exists(found),
               "record": root.state.jupyter_last_export})
    # ----- C -----------------------------------------------------------------
    # The project name is the string the notebook opens, so one the panel
    # flags (a space, a quote) is refused and writes nothing.
    root.state.project_name = 'bad "name'
    refused_export = tool("export_jupyter_notebook", {"filepath": relative})
    dh.record("C_export_with_an_invalid_project_name_is_refused",
              refused_export.get("status") == "error"
              and "project name" in refused_export.get("message", "")
              and not os.path.exists(found)
              and root.state.jupyter_last_export == "",
              {"answer": refused_export, "file_exists": os.path.exists(found),
               "record": root.state.jupyter_last_export})
    root.state.project_name = PROJECT
    accepted = tool("export_jupyter_notebook", {"filepath": relative})
    source = open(found, encoding="utf-8").read() if os.path.isfile(found) else ""
    dh.record("C_export_with_a_valid_project_name_writes_it",
              accepted.get("status") == "success"
              and 'BlenderApp.open(\\"%s\\")' % PROJECT in source,
              {"answer": accepted, "file_exists": os.path.isfile(found)})
    tool("delete_jupyter_notebook")
    for path in places:
        folder_path = os.path.dirname(path)
        if os.path.isdir(folder_path) and not os.listdir(folder_path):
            os.rmdir(folder_path)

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
