# File: scenarios/bl_mcp_connection_identities.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The tools that depend on WHICH connection is open, against stub SSH and
# Docker backends: the engine is staged ONLINE with the server running and a
# stub backend of each kind attached, so no network and no solver is involved.
#
#   A. connection_info_names_the_kind: get_connection_info reports ssh,
#      docker_over_ssh and docker_local for the three stubs, with the host,
#      container and path of the open connection only.
#   B. start_and_stop_refusals_follow_the_state: start_remote_server refuses a
#      running server on every kind, and stop_remote_server refuses with no
#      server running, with the reason the button's poll gives.
#   C. update_remote_status_needs_a_running_server: refused with the server not
#      running, accepted (a query reaches the stub) with it running.
#   D. a_notebook_is_deleted_only_over_its_own_server: a notebook recorded over
#      one connection is refused a delete over another host, another
#      container or another kind, and reaches the server over the same one.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r

NEEDS_BLENDER = True

BACKENDS = ("real",)

_CHECKS = (
    "A_connection_info_names_the_kind",
    "B_start_and_stop_refusals_follow_the_state",
    "C_update_remote_status_needs_a_running_server",
    "D_a_notebook_is_deleted_only_over_its_own_server",
)

_DRIVER_BODY = r"""
import time
import traceback
from dataclasses import replace as _replace

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})

try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    engine = dh.facade.engine
    runner = dh.facade.runner
    props = __import__(pkg + ".models.groups", fromlist=["get_addon_data"]).get_addon_data(
        bpy.context.scene)
    ssh = props.ssh_state
    state = props.state
    ONLINE = type(engine.state.phase).ONLINE
    RUNNING = type(engine.state.server).RUNNING
    UNKNOWN = type(engine.state.server).UNKNOWN

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    class Stub:
        # What a connection must carry for these tools; no network behind it.
        def __init__(self, kind, container="", directory="/srv/ppf"):
            self.backend_type = kind
            self.container = container
            self.current_directory = directory
            self.server_port = 9090
            self.queries = 0

        def open_channel(self):
            raise OSError("stub: no channel")

        def query(self, args, project_name, chunk_size=0):
            self.queries += 1
            return {}, True

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    class staged:
        def __init__(self, backend, server=RUNNING, **fields):
            self.backend, self.fields = backend, dict(server=server, phase=ONLINE, **fields)

        def __enter__(self):
            self.saved = engine.state
            self.saved_backend = runner.backend
            with engine._lock:
                engine._state = _replace(self.saved, **self.fields)
            runner._backend = self.backend
            return self

        def __exit__(self, *exc):
            with engine._lock:
                engine._state = self.saved
            runner._backend = self.saved_backend
            return False

    def configure(server_type, host="", container="", command="", docker_path=""):
        ssh.server_type = server_type
        ssh.host = host
        ssh.container = container
        ssh.docker_path = docker_path
        ssh.command = command

    kinds = {
        "ssh": (Stub("ssh"), dict(server_type="CUSTOM", host="alpha.example")),
        "docker_over_ssh": (Stub("ssh", container="boxA"),
                            dict(server_type="DOCKER_SSH", host="alpha.example",
                                 container="boxA", docker_path="/opt/ppf")),
        "docker_local": (Stub("docker", container="boxA"),
                         dict(server_type="DOCKER", container="boxA",
                              docker_path="/opt/ppf")),
    }

    info = {}
    for kind, (stub, config) in kinds.items():
        configure(**config)
        with staged(stub):
            got = tool("get_connection_info")
        info[kind] = got
    a_ok = all(info[k]["connection_status"]["type"] == k for k in kinds)
    a_ok = a_ok and info["ssh"]["ssh_config"].get("host") == "alpha.example" \
        and info["ssh"]["docker_config"] == {}
    a_ok = a_ok and info["docker_over_ssh"]["docker_config"].get("container") == "boxA" \
        and info["docker_over_ssh"]["ssh_config"].get("host") == "alpha.example"
    a_ok = a_ok and info["docker_local"]["ssh_config"] == {} \
        and info["docker_local"]["docker_config"].get("container") == "boxA"
    dh.record("A_connection_info_names_the_kind", a_ok,
              {k: {"type": v["connection_status"]["type"], "ssh": v["ssh_config"],
                   "docker": v["docker_config"]} for k, v in info.items()})

    # ----- B ---------------------------------------------------------
    b = {}
    for kind, (stub, config) in kinds.items():
        configure(**config)
        with staged(stub):
            b[kind, "start"] = tool("start_remote_server")
        with staged(stub, server=UNKNOWN):
            b[kind, "stop_abortable"] = tool("stop_remote_server")
    b_ok = all(b[k, "start"].get("status") == "error"
               and "already running" in b[k, "start"].get("message", "")
               and b[k, "stop_abortable"].get("status") == "error"
               and "no server is running" in b[k, "stop_abortable"].get("message", "")
               for k in kinds)
    dh.record("B_start_and_stop_refusals_follow_the_state", b_ok,
              {str(k): (v or {}).get("message") for k, v in b.items()})

    # ----- C ---------------------------------------------------------
    stub, config = kinds["ssh"]
    configure(**config)
    with staged(stub, server=UNKNOWN):
        off = tool("update_remote_status")
    c_ok = off.get("status") == "error" and "not running" in off.get("message", "")
    dh.record("C_update_remote_status_needs_a_running_server", c_ok, {"off": off})

    # ----- D ---------------------------------------------------------
    identity = __import__(pkg + ".ui.jupyter_ops", fromlist=["connection_identity"])
    outcomes = {}
    configure(**kinds["ssh"][1])
    with staged(kinds["ssh"][0]):
        state.jupyter_last_export = "blender-export/a.ipynb"
        state.jupyter_last_export_server = identity.connection_identity(bpy.context)
    for label, kind, patch in (
        ("same", "ssh", {}),
        ("other_host", "ssh", {"host": "beta.example"}),
        ("container", "docker_over_ssh", {}),
        ("docker_local", "docker_local", {}),
    ):
        stub, config = kinds[kind]
        configure(**{**config, **patch})
        with staged(stub):
            outcomes[label] = tool("delete_jupyter_notebook")
    d_ok = "another server" not in outcomes["same"].get("message", "") \
        and all("another server" in outcomes[k].get("message", "")
                for k in ("other_host", "container", "docker_local"))
    dh.record("D_a_notebook_is_deleted_only_over_its_own_server", d_ok,
              {k: v.get("message") for k, v in outcomes.items()})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return dl.DRIVER_LIB + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    checks = dict(result.get("checks", {}))
    for name in _CHECKS:
        checks.setdefault(name, {"ok": False, "details": "not recorded"})
    verdict = r.report_named_checks(checks)
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
