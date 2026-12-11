# File: scenarios/bl_command_reports_carry_their_id.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The reports of the remote commands the debug tools and MCP send (a shell
# command, a data send, a data receive), a Fetch All asked for while a run
# starts, and what a failed job reports over a native backend whose server
# is down.
#
#   A. answer_keeps_running_command: a shell command is queued when the
#      answer of a poll already in flight lands. The answer ended the command
#      shown, so the add-on read idle while the command ran.
#   B. late_report_keeps_next_command: a shell command is ended shown by an
#      error from another job; a second command is asked for; the first
#      one's report arrived first and ended the second one shown, so a
#      caller waiting for the second read the first one's output.
#   C. send_report_keeps_upload: a data send is ended shown by such an error
#      and Transfer is clicked; the send's report ended the upload shown, and
#      the upload then landed with the build it owed never asked for.
#   D. loss_keeps_receive: a poll finds the server gone while a data receive
#      runs. The receive was ended shown, its data still on its way.
#   E. fetch_refused_while_starting: Fetch All asked for while a run starts
#      (the output still holds the run before) was accepted.
#   F. native_stopped_server_keeps_connection: over a native backend with no
#      server on its port, an upload fails. The backend read the closed port
#      as the connection gone, and the add-on disconnected.
#
# No server, no solver: the real reducer, facade, runner and I/O worker,
# with a stub backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import socket, tempfile, threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    import bpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    stm = imp(".core.state")
    events = imp(".core.events")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    backends = imp(".core.backends")
    engine, runner, com = facade.engine, facade.runner, facade.communicator

    ROOT = "/tmp/_rig_command_reports"

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    def answer(status=protocol.STATUS_READY, frame=3):
        return {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "u1",
                "status": status, "frame": frame, "root": ROOT}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.gate = threading.Event()
            self.second = threading.Event()
            self.asked = []
            self.ran = []

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            self.asked.append((request or {}).get("request", ""))
            if (request or {}).get("request") == "build":
                return (answer(protocol.STATUS_BUILDING, 0), True)
            return (answer(), True)

        def exec_command(self, command, shell=False, **_):
            if command == "first":
                self.gate.wait(5.0)
            if command == "second":
                self.second.wait(5.0)
            self.ran.append(command)
            return {"exit_code": 0, "stdout": [command], "stderr": []}

        def send_data(self, remote_path, data, project, **_):
            self.gate.wait(5.0)
            self.ran.append("send")

        def receive_data(self, remote_path, project, **_):
            self.gate.wait(5.0)
            self.ran.append("receive")
            return b"received"

        def upload_atomic(self, project_root, data, param, project, **_):
            self.ran.append("upload")

        def is_alive(self):
            return True

        def disconnect(self):
            pass

    def settle(cond, limit=3.0):
        end = time.monotonic() + limit
        while time.monotonic() < end and not cond():
            facade.tick()
            time.sleep(0.02)
        facade.tick()
        return cond()

    def online(**kw):
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=ROOT, frame=3,
                server_upload_id="u1", known_upload_id="u1", **kw)

    def running(stub, what):
        # The command is on the worker, held at the stub's gate.
        end = time.monotonic() + 3.0
        while time.monotonic() < end and not runner.commands_pending():
            time.sleep(0.01)
        return runner.commands_pending()

    def release(stub):
        stub.gate.set()
        settle(lambda: not runner.commands_pending() and not engine.has_pending())

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-command-reports"

        # A. A poll's answer lands while a shell command runs.
        stub = _Stub()
        runner._backend = stub
        online()
        com.exec("first", shell=True)
        held = running(stub, "first")
        engine.dispatch(events.ServerPolled(response=answer()))
        facade.tick()
        during = (engine.state.activity.name, com.busy())
        release(stub)
        after = engine.state.activity.name
        check("A_answer_keeps_running_command",
              held and during == ("EXECUTING", True) and after == "IDLE"
              and (com.exec_output or {}).get("stdout") == ["first"],
              {"during": during, "after": after, "output": com.exec_output})

        # B. A command ended shown by another job's error, then a second one.
        stub = _Stub()
        runner._backend = stub
        online()
        com.exec("first", shell=True)
        held = running(stub, "first")
        engine.dispatch(events.ErrorOccurred(error="rig: another job failed", source="rig"))
        facade.tick()
        # Another job's error ends nothing shown: an Abort ends it.
        kept_b = engine.state.activity.name == "EXECUTING"
        engine.dispatch(events.AbortRequested())
        facade.tick()
        com.exec("second", shell=True)
        asked = engine.state.activity.name
        # The first command ends and reports; the second is held running.
        stub.gate.set()
        settle(lambda: (com.exec_output or {}).get("stdout") == ["first"])
        time.sleep(0.1)
        facade.tick()
        first_reported = (com.busy(), dict(com.exec_output or {}).get("stdout"))
        stub.second.set()
        seen = None
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            facade.tick()
            if not com.busy():
                seen = dict(com.exec_output or {}).get("stdout")
                break
            time.sleep(0.01)
        settle(lambda: not runner.commands_pending() and not engine.has_pending())
        check("B_late_report_keeps_next_command",
              held and kept_b and asked == "EXECUTING" and first_reported[0]
              and seen == ["second"],
              {"kept_over_other_error": kept_b, "second_asked": asked, "busy_and_output_after_first_report": first_reported,
               "output_when_idle": seen, "ran": stub.ran})

        # C. A data send ended shown by an error, then Transfer.
        stub = _Stub()
        runner._backend = stub
        online()
        com.data_send(ROOT + "/x.bin", b"x")
        held = running(stub, "send")
        engine.dispatch(events.ErrorOccurred(error="rig: another job failed", source="rig"))
        facade.tick()
        kept_c = engine.state.activity.name == "SENDING"
        engine.dispatch(events.AbortRequested())
        facade.tick()
        com.build_pipeline(data=b"d", param=b"p", data_hash="dh", param_hash="ph")
        transfer = engine.state.activity.name
        release(stub)
        settle(lambda: "build" in stub.asked, limit=2.0)
        check("C_send_report_keeps_upload",
              held and kept_c and transfer == "SENDING" and "upload" in stub.ran
              and "build" in stub.asked,
              {"kept_over_other_error": kept_c, "transfer": transfer, "ran": stub.ran, "asked": stub.asked,
               "end": engine.state.activity.name})

        # D. A poll finds the server gone while a data receive runs.
        stub = _Stub()
        runner._backend = stub
        online()
        com.data_receive(ROOT + "/x.bin")
        held = running(stub, "receive")
        engine.dispatch(events.ServerLost())
        facade.tick()
        during = engine.state.activity.name
        release(stub)
        check("D_loss_keeps_receive",
              held and during == "RECEIVING" and engine.state.activity.name == "IDLE"
              and com.data == b"received",
              {"during": during, "after": engine.state.activity.name,
               "received": repr(com.data)})

        # E. Fetch All while a run starts.
        stub = _Stub()
        runner._backend = stub
        online()
        engine.dispatch(events.RunRequested())
        facade.tick()
        starting = engine.state.solver.name
        com.fetch()
        fetch = engine.state.activity.name
        settle(lambda: not runner.commands_pending() and not engine.has_pending())
        check("E_fetch_refused_while_starting",
              starting == "STARTING" and fetch == "IDLE",
              {"solver": starting, "activity_after_fetch": fetch})
        engine.reset()

        # F. A native backend with no server on its port.
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
        probe.close()
        online()
        runner._backend = backends.LinuxNativeBackend(
            tempfile.gettempdir(), closed_port, None)
        runner.execute(effects.DoUploadAtomic(
            project_root=tempfile.mkdtemp(prefix="rig_native_"), data=b"d", param=b"p"))
        end = time.monotonic() + 5.0
        seen = []
        while time.monotonic() < end:
            seen = [type(ev).__name__ for ev in list(engine._queue.queue)]
            if "ErrorOccurred" in seen or "ConnectionLost" in seen:
                break
            time.sleep(0.02)
        check("F_native_stopped_server_keeps_connection",
              "ErrorOccurred" in seen and "ConnectionLost" not in seen,
              {"reports": seen})
        runner._backend = None
        engine.reset()
    finally:
        time.sleep(0.1)
        runner._backend = saved_backend
        runner.project_name = saved_name
        engine.reset()
except Exception as exc:
    result["errors"].append(type(exc).__name__ + ": " + str(exc))
    result["errors"].append(traceback.format_exc())
"""


def build_driver(ctx: r.ScenarioContext) -> str:
    return _DRIVER_TEMPLATE


def run(ctx: r.ScenarioContext) -> dict:
    result, err = r.wait_blender_result(ctx)
    if err is not None:
        return err
    return r.report_named_checks(result.get("checks", {}))
