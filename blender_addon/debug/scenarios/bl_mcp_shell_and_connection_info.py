# File: scenarios/bl_mcp_shell_and_connection_info.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The shell tools on every way a command reaches the solver host, and what
# get_connection_info says about an SSH Command connection.
#
# Assertions:
#   A. ``command_type_is_described_by_its_command`` -- for the two SSH Command
#      types, get_connection_info reports the host, port, user and jump the
#      command names, not what another type's fields still hold; a command
#      that does not parse is reported with the reason; plain SSH reports its
#      own fields.
#   B. ``ssh_command_with_much_output_returns`` -- an SSH command that writes
#      more than a channel window on either stream returns, and one that
#      writes bytes that are not UTF-8 is not reported as failed. The SSH
#      client is a stand-in that blocks as a full window does.
#   C. ``no_shell_runs_words_on_a_native_host`` -- execute_shell_command with
#      use_shell false runs a program with its arguments, quoted ones kept
#      whole.
#   D. ``git_pull_remote_runs_git`` -- git_pull_remote on a native connection
#      reaches git (pointed at a directory that is no repository, so nothing
#      is pulled).
#   E. ``output_that_is_not_utf8_is_not_a_failure`` -- a native command that
#      writes a stray byte exits 0.
#   F. ``disconnect_leaves_a_command_that_never_ends`` -- after disconnect
#      and a new connection, a command runs while one of the old connection
#      is still running, and the old one's output is not reported as the
#      new connection's.
#   H. ``command_reading_input_gets_none`` -- a command that reads its input
#      finds it ended, rather than waiting on Blender's.
#   I. ``a_new_connection_has_no_command_result`` -- after disconnect and a
#      new connection, get_shell_command_result reports no command.
#   G. ``native_device_is_settled_at_connect`` -- on a native connection with
#      its server stopped, start_remote_server and set_connection_settings
#      refuse a different Compute Device or GPU Backend, which that launch
#      does not read, and write nothing; the held values are accepted.
#
# The tools are called through the handler registry, so each call runs the
# validation and the connection gate an MCP call runs. Nothing is simulated.

from __future__ import annotations

from . import _driver_lib as dl
from . import _runner as r
from . import REPO_ROOT_POSIX

NEEDS_BLENDER = True

# A Windows command line is split by the program itself, so the native checks
# are of the POSIX hosts.
PLATFORMS = ("linux", "darwin")
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import tempfile
import threading
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
LOCAL_PATH = "<<LOCAL_PATH>>"
SERVER_PORT = <<SERVER_PORT>>
PROJECT = "mcp_shell_and_connection_info"


try:
    dh = DriverHelpers(pkg, result)
    decorators = __import__(pkg + ".mcp.decorators", fromlist=["get_handler_registry"])
    registry = decorators.get_handler_registry()
    backends = __import__(pkg + ".core.backends", fromlist=["SSHBackend"])

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    # ----- A. what an SSH Command connection is ------------------------------
    stale = {"server_type": "CUSTOM", "host": "stale.example", "username": "old",
             "port": 22, "proxy_jump": "oldjump"}
    wrote = tool("set_connection_settings", {"settings": stale})
    plain = tool("get_connection_info")["ssh_config"]
    seen = {"plain": plain, "wrote": wrote.get("status")}
    ok = (plain.get("host") == "stale.example" and plain.get("username") == "old"
          and plain.get("proxy_jump") == "oldjump")
    for kind in ("COMMAND", "DOCKER_SSH_COMMAND"):
        tool("set_connection_settings", {"settings": {
            "server_type": kind,
            "command": "ssh -p 2222 -J hop bob@new.example"}})
        named = tool("get_connection_info")["ssh_config"]
        tool("set_connection_settings", {"settings": {"command": "ssh new.example"}})
        bare = tool("get_connection_info")["ssh_config"]
        tool("set_connection_settings", {"settings": {"command": "ssh -Z host"}})
        broken = tool("get_connection_info")["ssh_config"]
        seen[kind] = {"named": named, "bare": bare, "broken": broken}
        ok = (ok and named.get("host") == "new.example" and named.get("port") == 2222
              and named.get("username") == "bob" and named.get("proxy_jump") == "hop"
              and "key_path" not in named
              and bare.get("host") == "new.example"
              and not {"port", "username", "proxy_jump", "key_path"} & set(bare)
              and "-Z" in broken.get("ssh_command_error", "")
              and "host" not in broken)
    dh.record("A_command_type_is_described_by_its_command", ok, seen)

    # ----- B. much output over SSH --------------------------------------------
    class _Command:
        def __init__(self):
            self.read_out = threading.Event()
            self.read_err = threading.Event()

        def exec_command(self, command, timeout=None):
            command_state = self

            class _Channel:
                def shutdown_write(self):
                    pass

                def recv_exit_status(self):
                    done = (command_state.read_out.wait(5.0)
                            and command_state.read_err.wait(5.0))
                    if not done:
                        raise RuntimeError("waited for a command its output blocks")
                    return 0

            class _Out:
                channel = _Channel()

                def read(self):
                    if not command_state.read_err.wait(5.0):
                        raise RuntimeError("stderr was not read beside stdout")
                    command_state.read_out.set()
                    return b"\xffout"

            class _Err:
                def read(self):
                    command_state.read_err.set()
                    return b"err"

            return None, _Out(), _Err()

    backend = object.__new__(backends.SSHBackend)
    backend._instance = _Command()
    backend._directory = "/tmp"
    backend._container = ""
    answer = backend.exec_command("yes", shell=True)
    dh.record("B_ssh_command_with_much_output_returns",
              answer.get("exit_code") == 0 and answer.get("stdout") == ["�out"]
              and answer.get("stderr") == ["err"],
              {"answer": answer})

    # ----- native connection ---------------------------------------------------
    dh.reset_scene_to_pinned_plane(name="ShellSheet")
    dh.configure_state(project_name=PROJECT, frame_count=4)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    dh.log("connected")

    def run(name, arguments=None):
        before = dh.com.exec_output
        sent = tool(name, arguments)
        deadline = time.time() + 30.0
        while time.time() < deadline:
            dh.facade.tick()
            if dh.com.exec_output is not before and not dh.com.busy():
                break
            time.sleep(0.05)
        answered = tool("get_shell_command_result")
        return sent, answered, dh.com.exec_output is not before

    sent, answered, ran = run("execute_shell_command", {
        "shell_command": "printf '%s|' 'a b' c", "use_shell": False})
    dh.record("C_no_shell_runs_words_on_a_native_host",
              sent.get("status") == "success" and ran
              and answered.get("exit_code") == 0 and answered.get("stdout") == ["a b|c|"],
              {"sent": sent, "result": answered})

    previous = os.environ.get("GIT_DIR")
    os.environ["GIT_DIR"] = "/nonexistent-ppf-rig"
    try:
        sent, answered, ran = run("git_pull_remote")
    finally:
        if previous is None:
            del os.environ["GIT_DIR"]
        else:
            os.environ["GIT_DIR"] = previous
    dh.record("D_git_pull_remote_runs_git",
              sent.get("status") == "success" and ran
              and answered.get("exit_code") == 128
              and "not a git repository" in " ".join(answered.get("stderr") or []),
              {"sent": sent, "result": answered})

    sent, answered, ran = run("execute_shell_command",
                              {"shell_command": "printf '\\377ok'"})
    dh.record("E_output_that_is_not_utf8_is_not_a_failure",
              sent.get("status") == "success" and ran
              and answered.get("exit_code") == 0 and answered.get("stdout") == ["�ok"],
              {"sent": sent, "result": answered})

    # ----- H. a command that reads its input -----------------------------------
    # Blender's own input is made one that never ends, as a terminal's is.
    read_end, write_end = os.pipe()
    kept_input = os.dup(0)
    os.dup2(read_end, 0)
    try:
        _, answered, ran = run("execute_shell_command", {"shell_command": "cat"})
    finally:
        os.close(write_end)
        os.dup2(kept_input, 0)
        os.close(kept_input)
        os.close(read_end)
    deadline = time.time() + 10.0
    while time.time() < deadline and dh.com.busy():
        dh.facade.tick()
        time.sleep(0.05)
    dh.record("H_command_reading_input_gets_none",
              ran and answered.get("exit_code") == 0 and answered.get("stdout") == [],
              {"result": answered, "ran": ran})

    # ----- F. a command that outlives its connection ---------------------------
    gate = os.path.join(tempfile.mkdtemp(), "release")
    ended = gate + ".ended"
    # Bounded, so a failing run leaves no process behind.
    held_command = ("i=0; while [ ! -e '%s' ] && [ $i -lt 600 ]; do sleep 0.1; "
                    "i=$((i+1)); done; echo from-the-old; touch '%s'" % (gate, ended))
    sent = tool("execute_shell_command", {"shell_command": held_command})
    deadline = time.time() + 3.0
    while time.time() < deadline:
        dh.facade.tick()
        time.sleep(0.05)
    still = bool(dh.com.busy())
    tool("disconnect")
    deadline = time.time() + 10.0
    while time.time() < deadline and dh.com.is_connected():
        dh.facade.tick()
        time.sleep(0.05)
    dh.connect(local_path=LOCAL_PATH, server_port=SERVER_PORT, project_name=PROJECT)
    # The commands above ran on the connection that is gone.
    fresh = tool("get_shell_command_result")
    dh.record("I_a_new_connection_has_no_command_result",
              fresh.get("status") == "success" and fresh.get("exit_code") is None
              and fresh.get("stdout") is None and fresh.get("stderr") is None,
              {"fresh": fresh})
    _, answered, ran = run("execute_shell_command", {"shell_command": "echo after"})
    open(gate, "w").close()
    deadline = time.time() + 30.0
    while time.time() < deadline and not os.path.exists(ended):
        dh.facade.tick()
        time.sleep(0.05)
    for _ in range(20):
        dh.facade.tick()
        time.sleep(0.05)
    later = tool("get_shell_command_result")
    _, again, ran_again = run("execute_shell_command", {"shell_command": "echo again"})
    dh.record("F_disconnect_leaves_a_command_that_never_ends",
              sent.get("status") == "success" and still
              and ran and answered.get("stdout") == ["after"]
              and later.get("stdout") == ["after"]
              and ran_again and again.get("stdout") == ["again"],
              {"sent": sent, "still_busy": still, "first": answered,
               "later": later, "again": again})

    # ----- G. the device of a native connection --------------------------------
    stopped = tool("stop_remote_server")
    deadline = time.time() + 30.0
    while time.time() < deadline and (dh.com.is_server_running() or dh.com.busy()
                                      or dh.com.is_server_stopping()):
        dh.facade.tick()
        time.sleep(0.05)
    props = dh.groups.get_addon_data(bpy.context.scene).ssh_state
    held = (props.native_device, props.native_gpu_backend)
    other = "GPU" if held[0] == "CPU" else "CPU"
    backend_choice = "ROCM" if held[1] != "ROCM" else "CUDA"
    refused = {
        "start_device": tool("start_remote_server", {"device": other}),
        "start_backend": tool("start_remote_server", {"gpu_backend": backend_choice}),
        "set_device": tool("set_connection_settings", {"settings": {"native_device": other}}),
        "set_backend": tool("set_connection_settings",
                            {"settings": {"native_gpu_backend": backend_choice}}),
    }
    kept = (props.native_device, props.native_gpu_backend)
    listed = tool("get_connection_settings")["settings"]["native_device"]
    accepted = tool("start_remote_server", {"device": held[0], "gpu_backend": held[1]})
    dh.record("G_native_device_is_settled_at_connect",
              stopped.get("status") == "success" and not dh.com.is_server_stopping()
              and all(a.get("status") != "success" and "disconnect" in str(a)
                      for a in refused.values())
              and kept == held and listed.get("editable") is False
              and accepted.get("status") == "success",
              {"stopped": stopped, "refused": refused, "held": held, "kept": kept,
               "listed": listed, "accepted": accepted})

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
