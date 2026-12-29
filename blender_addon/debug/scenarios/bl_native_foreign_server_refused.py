# File: scenarios/bl_native_foreign_server_refused.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A native connection takes no server of another build for its own, whenever
# it appears on the port.
#
# WHY. Connect and Start Server refused a server whose runs use another build.
# One started after Connect (from a terminal or another Blender), or in the
# place of the add-on's own server that had exited, was found by the status
# poll and shown running: Start Server's refusal was gone within a second and
# every solve used the other build, whatever Compute Device said.
#
# The other build is this root's own server started with another
# CARGO_TARGET_DIR, which is what it reports and takes its solver from. No
# run is made.
#
# Subtests:
#   A. appears_after_connect: the server is not shown running, and the error
#      names it and stays over further polls; Force Terminate Process is
#      offered (get_connection_info).
#   B. start_server_refusal_stays: start_remote_server over MCP ends not
#      running, with the error still naming it after further polls.
#   C. own_server_starts: with the other one gone, start_remote_server runs
#      the add-on's own server and clears the error.
#   D. takes_the_port_of_ours: our server dies and the other one takes the
#      port: refused as in A.
#   E. same_build_is_taken: a server of the selected build started after
#      Connect is shown running (the refusal is of another build only).

from __future__ import annotations

from . import _driver_lib as dl
from . import _mcp_lib as ml
from . import _runner as r
from . import REPO_ROOT_POSIX


NEEDS_BLENDER = True
PLATFORMS = ("darwin", "win32", "linux")
# A real server binary is what is started twice here.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import subprocess
import sys
import tempfile
import time
import traceback

result.setdefault("phases", [])
result.setdefault("errors", [])
result.setdefault("checks", {})
REPO = <<REPO_REPR>>

# The add-on's own server is spawned here, not attached to the worker's.
for _name in ("PPF_WIN_NATIVE_NO_SPAWN", "PPF_MAC_NATIVE_NO_SPAWN",
              "PPF_LINUX_NATIVE_NO_SPAWN"):
    os.environ.pop(_name, None)

foreign = []
try:
    dh = DriverHelpers(pkg, result)
    conn = __import__(pkg + ".core.connection", fromlist=["x"])
    server_type, path_field, backend_type = {
        "win32": ("WIN_NATIVE", "win_native_path", "win_native"),
        "darwin": ("MAC_NATIVE", "mac_native_path", "mac_native"),
    }.get(sys.platform, ("LINUX_NATIVE", "linux_native_path", "linux_native"))
    resolver, _, _, resolve_root = conn.native_resolvers(backend_type)
    root = resolve_root(REPO) or REPO
    device = "CPU" if resolver(root, conn.DEVICE_CPU) else "GPU"
    server_bin = resolver(root, device)
    if server_bin is None:
        raise RuntimeError(f"no server build under {root}")
    port = mcp_alloc_free_port()
    other_dir = tempfile.mkdtemp(prefix="other-build-")
    own_dir = conn._expected_target_dir(root, server_bin)

    def start_foreign(target_dir):
        env = dict(os.environ, CARGO_TARGET_DIR=target_dir)
        said = os.path.join(target_dir if target_dir != own_dir else other_dir,
                            "second-server-%d.log" % len(foreign))
        with open(said, "wb") as out:
            process = subprocess.Popen(
                [server_bin, "--port", str(port)], cwd=root, env=env,
                stdout=out, stderr=subprocess.STDOUT)
        foreign.append(process)
        began = time.time()
        # A loaded Windows host takes seconds to answer one ping.
        while conn._query_ppf_cts_server(port, timeout=10.0) is None:
            if process.poll() is not None or time.time() > began + 60.0:
                with open(said, encoding="utf-8", errors="replace") as log:
                    tail = log.read()[-1500:]
                raise RuntimeError(
                    "the second server never answered (start %d, exit %s, "
                    "after %.0f s): %s" % (
                        len(foreign), process.poll(), time.time() - began, tail))
            time.sleep(0.1)
        result.setdefault("answered_after_s", []).append(round(time.time() - began, 1))
        return process

    def end(process):
        process.kill()
        process.wait(timeout=10)

    def pump(seconds, until=None):
        deadline = time.time() + seconds
        while time.time() < deadline:
            dh.facade.engine.dispatch(dh.events.PollTick())
            dh.facade.tick()
            if until is not None and until():
                return True
            time.sleep(0.1)
        return False

    mcp_port, mcp_mod = mcp_start_server(pkg, mcp_alloc_free_port())
    url = "http://127.0.0.1:%d/mcp" % mcp_port

    def info():
        payload, _ = mcp_tool(pkg, url, "get_connection_info")
        status = payload["connection_status"]
        return {"running": status["server_running"], "error": status["error"],
                "force_terminate": payload["force_terminate"]["offered"]}

    def refused(seen):
        return (not seen["running"] and seen["force_terminate"]
                and "already running on port" in seen["error"]
                and other_dir in seen["error"])

    def state():
        return dh.facade.engine.state

    scene_state = dh.groups.get_addon_data(bpy.context.scene).ssh_state
    scene_state.server_type = server_type
    setattr(scene_state, path_field, REPO)
    scene_state.docker_port = port
    scene_state.native_device = device
    def connect():
        dh.com.set_project_name("native_foreign_server")
        getattr(dh.com, f"connect_{backend_type}")(REPO, port, device)
        if not pump(30.0, lambda: state().phase.name == "ONLINE"):
            raise RuntimeError(f"never connected: {state().error}")
        pump(1.0)

    # ----- A --------------------------------------------------------
    connect()
    other = start_foreign(other_dir)
    pump(20.0, lambda: state().server.name == "RUNNING" or other_dir in state().error)
    first = info()
    pump(2.0)
    later = info()
    dh.record("A_appears_after_connect", refused(first) and refused(later),
              {"first": first, "later": later})

    # ----- B --------------------------------------------------------
    reply, _ = mcp_tool(pkg, url, "start_remote_server")
    # The attempt is over before the next step: a loaded host takes a while,
    # and one still under way would start our server once the port frees.
    pump(30.0, lambda: state().server.name != "LAUNCHING")
    pump(5.0)
    after = info()
    dh.record("B_start_server_refusal_stays", refused(after),
              {"reply": reply, "after": after})

    # ----- C --------------------------------------------------------
    end(other)
    reply, _ = mcp_tool(pkg, url, "start_remote_server")
    pump(30.0, lambda: state().server.name == "RUNNING" and not state().error)
    pump(1.0)
    ours = info()
    process = dh.facade.runner._backend._process
    console, _ = mcp_tool(pkg, url, "get_console_lines")
    started = [line for line in console["console_lines"]
               if "Solver server started" in line]
    dh.record("C_own_server_starts",
              ours["running"] and ours["error"] == "" and process is not None
              # A CPU server is not reported as started on a GPU.
              and bool(started)
              and (device != "CPU" or ("CPU build" in started[-1]
                                       and "GPU" not in started[-1])),
              {"reply": reply, "ours": ours, "console": started})

    # ----- D --------------------------------------------------------
    if process is not None:
        end(process)
    other = start_foreign(other_dir)
    pump(20.0, lambda: other_dir in state().error)
    pump(2.0)
    replaced = info()
    dh.record("D_takes_the_port_of_ours", refused(replaced), replaced)

    # ----- E --------------------------------------------------------
    end(other)
    dh.com.disconnect()
    pump(2.0, lambda: state().phase.name == "OFFLINE")
    connect()
    same = start_foreign(own_dir)
    pump(20.0, lambda: state().server.name == "RUNNING")
    pump(1.0)
    taken = info()
    dh.record("E_same_build_is_taken",
              taken["running"] and taken["error"] == "",
              taken)
    dh.com.disconnect()
    pump(2.0, lambda: state().phase.name == "OFFLINE")

    mcp_mod.stop_mcp_server()

except Exception as exc:
    result["errors"].append(f"{type(exc).__name__}: {exc}")
    result["errors"].append(traceback.format_exc())
finally:
    for process in foreign:
        if process.poll() is None:
            process.kill()
            process.wait(timeout=10)
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return (
        (dl.DRIVER_LIB + ml.MCP_LIB + _DRIVER_BODY)
        .replace("<<REPO_REPR>>", repr(REPO_ROOT_POSIX))
    )


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx, timeout=max(ctx.timeout, 180.0))
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
