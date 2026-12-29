# File: scenarios/bl_mcp_panel_readouts.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Three read-outs the Connection box draws that no tool reported.
#
# The transfer rate: while data moves to or from the server, the status line
# carries it in parentheses ("Sending Data... (1.20 MB/s)"). get_remote_status
# reported the progress but not the rate.
#
# The Force Terminate Process row: under a failure whose way out is a kill
# (a held port, a protocol mismatch, any error while disconnected) the panel
# draws the button and a line saying what holds the port: a solver server of
# ours, another program, or nothing; for a remote type, what the engine knows.
# An agent could call force_terminate_server but could not see that line, so it
# could not tell a kill with something to end from one with nothing.
#
# The states are staged on the engine snapshot (no server, no backend), as
# bl_force_terminate_port stages them, and the rate arrives through the
# engine's own ProgressUpdated event. Each answer is held to what the panel
# draws in the same state, read from a recording of the panel's draw.
#
#   A. traffic_reported: with a rate standing, get_remote_status's traffic is
#      it, and the panel's status line carries it.
#   B. traffic_null_without_rate: once the rate is cleared, traffic is null and
#      the line carries no parentheses.
#   C. no_row_without_error: no error, so neither the panel nor
#      get_connection_info offers the row.
#   D. free_port_reported: a local type, disconnected, a port-in-use refusal,
#      nothing on the port: offered, "free", and the panel's line.
#   E. foreign_port_reported: a plain socket holds the port: "foreign", and the
#      panel's line.
#   E2. wildcard_listener_reported: the same for a socket listening on
#      0.0.0.0. On Windows a bind to 127.0.0.1 succeeds beside it, so a probe
#      of that address alone read a held port as free.
#   E3. silent_listener_not_called_foreign: a listener that has not answered,
#      as a busy host's server of ours does, is "silent", not "foreign".
#   F. remote_disconnected_not_offered: a remote type with no connection has no
#      row, so none is reported.
#   G. remote_connected_reported: a remote type, connected, a held-port
#      refusal: offered, no loopback verdict, and the panel's line.
#
# The GPU outcome line: under the GPU picker the panel says when the server it
# reached is on another GPU than the one selected, resolved none, or does not
# say. list_solver_gpus reported the selection and the devices, not that line.
#
#   H. gpu_mismatch_reported: the server is on GPU 0 with GPU 2 selected:
#      list_solver_gpus's confirmation is the panel's two lines.
#   I. gpu_agreement_reports_nothing: on the selected GPU, nothing.
#   J. gpu_unknown_and_none_reported: a server that names no GPU index, and
#      one that resolved no device, each the panel's line.
#   K. no_gpu_picker_reports_nothing: disconnected, or on a CPU device, the
#      panel draws no picker and nothing is reported.

from __future__ import annotations

from . import _runner as r

NEEDS_BLENDER = True

# Staged engine state only: no server, no build, no solve.
BACKENDS = ("real",)


_DRIVER_BODY = r"""
import socket
import threading
import time
import traceback
from dataclasses import replace as _replace

result.setdefault("errors", [])
result.setdefault("checks", {})


class _FakeLayout:
    # Records label() and operator() calls of a panel draw.
    def __init__(self):
        self.operators = []
        self.labels = []
        self.enabled = True
        self.alert = False

    def __getattr__(self, key):
        if key.startswith("__"):
            raise AttributeError(key)
        return lambda *a, **k: self

    def label(self, text="", icon="", **kw):
        self.labels.append(text)

    def operator(self, idname, *a, **kw):
        self.operators.append(idname)
        return self


class _PanelSelf:
    def __init__(self, layout):
        self.layout = layout


try:
    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    decorators = imp(".mcp.decorators")
    registry = decorators.get_handler_registry()
    facade = imp(".core.facade")
    events = imp(".core.events")
    groups = imp(".models.groups")
    conn_ops = imp(".ui.connection_ops")
    main_panel = imp(".ui.main_panel")
    engine = facade.engine
    com = facade.communicator
    kill_idname = conn_ops.SOLVER_OT_ForceTerminatePort.bl_idname

    def tool(name, arguments=None):
        return registry[name]["func"](arguments or {})

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    def draw():
        fl = _FakeLayout()
        main_panel.MAIN_PT_RemotePanel.draw(_PanelSelf(fl), bpy.context)
        return fl

    class staged:
        def __init__(self, **fields):
            self.fields = fields

        def __enter__(self):
            self.saved = engine.state
            with engine._lock:
                engine._state = _replace(self.saved, **self.fields)
            return self

        def __exit__(self, *exc):
            with engine._lock:
                engine._state = self.saved
            return False

    root = groups.get_addon_data(bpy.context.scene)
    root.state.show_connection = True
    props = root.ssh_state
    ONLINE = type(engine.state.phase).ONLINE
    local_type = {"win32": "WIN_NATIVE", "darwin": "MAC_NATIVE"}.get(
        sys.platform, "LINUX_NATIVE")

    # ----- A, B: the transfer rate ---------------------------------------
    rate = "1.20 MB/s"
    with staged(phase=ONLINE, error=""):
        engine.dispatch(events.ProgressUpdated(progress=0.25, traffic=rate))
        facade.tick()
        status = tool("get_remote_status")
        lines = draw().labels
        check("A_traffic_reported",
              status.get("status") == "success"
              and status.get("traffic") == rate == com.info.traffic
              and any(line.endswith("(%s)" % rate) for line in lines),
              {"traffic": status.get("traffic"), "lines": lines[:6]})
        engine.dispatch(events.ProgressUpdated(progress=0.5, traffic=""))
        facade.tick()
        status = tool("get_remote_status")
        lines = draw().labels
        check("B_traffic_null_without_rate",
              status.get("status") == "success" and "traffic" in status
              and status["traffic"] is None and com.info.progress == 0.5
              and not any(line.endswith(")") and "/s" in line for line in lines),
              {"traffic": status.get("traffic"), "lines": lines[:6]})

    # ----- C to G: the Force Terminate Process row -----------------------
    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    probe.bind(("127.0.0.1", 0))
    port = probe.getsockname()[1]
    probe.close()
    props.server_type = local_type
    props.docker_port = port

    def reading():
        # The panel's line first: it primes the listener cache the tool then
        # reads, so the two cannot disagree across a probe taken apart.
        conn_ops._listener_cache = None
        fl = draw()
        info = tool("get_connection_info")
        return fl, info.get("force_terminate")

    with staged(error=""):
        fl, ft = reading()
    check("C_no_row_without_error",
          kill_idname not in fl.operators
          and ft == {"offered": False, "port_status": None, "listener": None},
          {"force_terminate": ft, "drawn": kill_idname in fl.operators})

    refusal = "Port %d is in use" % port
    with staged(error=refusal):
        fl, ft = reading()
    line = "Nothing is listening on port %d" % port
    check("D_free_port_reported",
          kill_idname in fl.operators and line in fl.labels
          and ft == {"offered": True, "port_status": line, "listener": "free"},
          {"force_terminate": ft, "labels": fl.labels})

    def answering(address, reply):
        # A listener on the port that sends *reply* to each caller, or keeps
        # it waiting when *reply* is None.
        holder = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if sys.platform != "win32":  # Past the last listener's TIME_WAIT.
            holder.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        holder.bind((address, port))
        holder.listen(4)
        holder.settimeout(0.05)
        done = threading.Event()

        def serve():
            held = []
            while not done.is_set():
                try:
                    caller, _ = holder.accept()
                except OSError:
                    continue
                held.append(caller)
                if reply is not None:
                    try:
                        caller.settimeout(1.0)
                        caller.recv(8192)
                        caller.sendall(reply)
                        caller.close()
                    except OSError:
                        pass
            for caller in held:
                caller.close()
            holder.close()

        thread = threading.Thread(target=serve)
        thread.start()

        def stop():
            done.set()
            thread.join(timeout=10)

        return stop

    def held_port(address, reply):
        stop = answering(address, reply)
        try:
            with staged(error=refusal):
                return reading()
        finally:
            stop()

    foreign = b"HTTP/1.1 400 Bad Request\r\n\r\n"
    fl, ft = held_port("127.0.0.1", foreign)
    line = "Port %d is held by another program" % port
    check("E_foreign_port_reported",
          kill_idname in fl.operators and line in fl.labels
          and ft == {"offered": True, "port_status": line, "listener": "foreign"},
          {"force_terminate": ft, "labels": fl.labels})

    # A program listening on every interface holds the loopback port too.
    # Windows lets a bind to 127.0.0.1 succeed beside it, so a probe of that
    # address alone read the port as free there.
    fl, ft = held_port("0.0.0.0", foreign)
    check("E2_wildcard_listener_reported",
          kill_idname in fl.operators and line in fl.labels
          and ft == {"offered": True, "port_status": line, "listener": "foreign"},
          {"force_terminate": ft, "labels": fl.labels})

    # A server of ours on a loaded host answers later than a panel draw may
    # wait. It is not called another program.
    fl, ft = held_port("127.0.0.1", None)
    line = "The program on port %d has not answered" % port
    check("E3_silent_listener_not_called_foreign",
          kill_idname in fl.operators and line in fl.labels
          and ft == {"offered": True, "port_status": line, "listener": "silent"},
          {"force_terminate": ft, "labels": fl.labels})

    try:
        props.server_type = "CUSTOM"
        with staged(error=refusal):
            fl, ft = reading()
        check("F_remote_disconnected_not_offered",
              kill_idname not in fl.operators
              and ft == {"offered": False, "port_status": None, "listener": None},
              {"force_terminate": ft, "drawn": kill_idname in fl.operators})

        remote_refusal = "Server port %d is already in use on the remote host." % port
        with staged(phase=ONLINE, error=remote_refusal):
            fl, ft = reading()
        line = ("Cannot check port %d from here: Force Terminate Process ends "
                "the ppf-cts-server on that port" % port)
        check("G_remote_connected_reported",
              kill_idname in fl.operators and line in fl.labels
              and ft == {"offered": True, "port_status": line, "listener": None},
              {"force_terminate": ft, "labels": fl.labels})
    finally:
        props.server_type = local_type

    # ----- H to K: the line under the GPU picker ---------------------------
    # What the server reports is patched onto the communicator, as
    # bl_solver_gpu_select does: the rig's server is a CPU build with no GPU.
    com_class = type(com)
    original_response = com_class.response
    props.native_device = "GPU"
    props.solver_gpu_uuid = ""
    props.solver_gpu_index = 2

    def confirmation(hardware, phase=ONLINE):
        com_class.response = property(lambda _self: {"hardware": hardware})
        try:
            with staged(phase=phase, error=""):
                fl = draw()
                return fl.labels, tool("list_solver_gpus").get("confirmation")
        finally:
            com_class.response = original_response

    moved = ("Solver is on GPU 0, not the selected GPU 2",
             "Press Stop Server, then Start Server, to move it")
    lines, reported = confirmation({"GPU Index": 0, "GPU": "0: NVIDIA L4"})
    check("H_gpu_mismatch_reported",
          all(line in lines for line in moved)
          and reported == [{"level": "error", "text": moved[0]},
                           {"level": "info", "text": moved[1]}],
          {"confirmation": reported, "labels": lines})

    lines, reported = confirmation({"GPU Index": 2, "GPU": "2: NVIDIA L4"})
    check("I_gpu_agreement_reports_nothing",
          reported == [] and not any(line in lines for line in moved),
          {"confirmation": reported, "labels": lines})

    silent = "Server does not report which GPU it is on"
    lines, reported = confirmation({"GPU": "NVIDIA L4"})
    no_device = "CUDA_VISIBLE_DEVICES is set to '9', which selects no GPU"
    lines2, reported2 = confirmation({"GPU Index": -1, "GPU": no_device})
    check("J_gpu_unknown_and_none_reported",
          silent in lines and reported == [{"level": "info", "text": silent}]
          and no_device in lines2
          and reported2 == [{"level": "error", "text": no_device}],
          {"silent": reported, "no_device": reported2,
           "labels": [lines, lines2]})

    OFFLINE = type(engine.state.phase).OFFLINE
    lines, reported = confirmation({"GPU Index": 0, "GPU": "0: NVIDIA L4"},
                                   phase=OFFLINE)
    props.native_device = "CPU"
    try:
        lines2, reported2 = confirmation({"GPU Index": 0, "GPU": "0: NVIDIA L4"})
    finally:
        props.native_device = "GPU"
    check("K_no_gpu_picker_reports_nothing",
          reported == [] and reported2 == []
          and not any(line in lines + lines2 for line in moved),
          {"disconnected": reported, "cpu": reported2})
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return "import sys\n" + _DRIVER_BODY


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    verdict = r.report_named_checks(result.get("checks", {}))
    if result.get("errors"):
        verdict["status"] = "fail"
        verdict.setdefault("violations", []).extend(result["errors"][:2])
    return verdict
