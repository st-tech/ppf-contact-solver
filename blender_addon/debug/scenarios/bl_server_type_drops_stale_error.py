# File: scenarios/bl_server_type_drops_stale_error.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A failed Connect leaves its error in the panel. Setting another connection
# Type kept it there, beside settings it says nothing about.
#
#   A. failed_connect_shows_an_error: a Native connection to a directory with
#      no server binary fails with an error.
#   B. type_change_clears_it: offline, setting the Type clears that error.
#   C. type_change_keeps_a_live_error: over a connection, a script that sets
#      the Type leaves the error shown.
#   D. type_change_keeps_an_attempts_state: the same while connecting.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# headless-ok: no window, no GL, no popups; no server or solver is started.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import os
import sys
import tempfile
import time
import traceback
from dataclasses import replace

result.setdefault("errors", [])
result.setdefault("checks", {})


def record(name, ok, details):
    result["checks"][name] = {"ok": bool(ok), "details": details}


try:
    facade = __import__(pkg + ".core.facade", fromlist=["engine"])
    state_mod = __import__(pkg + ".core.state", fromlist=["Phase"])
    com = facade.communicator
    engine = facade.engine
    groups = __import__(pkg + ".models.groups", fromlist=["get_addon_data"])
    ssh = groups.get_addon_data(bpy.context.scene).ssh_state

    native = {"win32": "WIN_NATIVE", "darwin": "MAC_NATIVE"}.get(
        sys.platform, "LINUX_NATIVE")
    ssh.server_type = native
    facade.tick()
    # A Native root is resolved by walking UP from the chosen folder (a
    # subfolder of a checkout resolves to the checkout), so a folder under the
    # rig's own temp directory finds a server in any ancestor that holds one:
    # on CI the box's built server in ~/target/release, six levels up from
    # <debug root>/<run>/worker-NN/tmp/, made this "empty" root valid and the
    # Connect never failed (run 49711495299). So the root is made where no
    # ancestor holds a server, and it is checked to be so.
    conn = __import__(pkg + ".core.connection", fromlist=["resolve_linux_native_root"])
    resolver = {"WIN_NATIVE": conn.resolve_win_native_root,
                "MAC_NATIVE": conn.resolve_mac_native_root}.get(
        native, conn.resolve_linux_native_root)

    def empty_root():
        tried = []
        for base in ("/tmp", tempfile.gettempdir()):
            if not os.path.isdir(base):
                continue
            path = tempfile.mkdtemp(dir=base)
            if resolver(path) is None:
                return path
            tried.append(path)
        raise RuntimeError("no folder without a server above it: %r" % (tried,))

    setattr(ssh, native.lower() + "_path", empty_root())
    ssh.docker_port = <<SERVER_PORT>>
    # The rig's workers attach to a server without looking for a binary; this
    # Connect must look, as an artist's does, and so fail before any spawn.
    no_spawn = "PPF_%s_NO_SPAWN" % native
    kept = os.environ.pop(no_spawn, None)
    try:
        try:
            bpy.ops.ssh.run_command()
            raised = ""
        except RuntimeError as exc:
            raised = str(exc)
        deadline = time.time() + 20.0
        facade.tick()
        while com.is_connecting() and time.time() < deadline:
            time.sleep(0.05)
            facade.tick()
    finally:
        if kept is not None:
            os.environ[no_spawn] = kept
    failed = com.error
    record("A_failed_connect_shows_an_error",
           "not found under" in failed and engine.state.phase == state_mod.Phase.OFFLINE,
           {"error": failed, "raised": raised})

    ssh.server_type = "DOCKER"
    facade.tick()
    record("B_type_change_clears_it", failed and com.error == "",
           {"error": com.error})

    # The two states the panel locks the Type in, set directly: only a script
    # can set it there, and no server is needed to show the error stays.
    for check, phase in (("C_type_change_keeps_a_live_error", state_mod.Phase.ONLINE),
                         ("D_type_change_keeps_an_attempts_state",
                          state_mod.Phase.CONNECTING)):
        saved = engine.state
        engine._state = replace(saved, phase=phase, error="kept")
        ssh.server_type = "CUSTOM" if ssh.server_type != "CUSTOM" else "DOCKER"
        facade.tick()
        record(check, com.error == "kept" and engine.state.phase == phase,
               {"error": com.error, "phase": engine.state.phase.name})
        engine._state = saved

except Exception as exc:
    result["errors"].append("%s: %s" % (type(exc).__name__, exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_BODY.replace("<<SERVER_PORT>>", str(ctx.server_port))


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
