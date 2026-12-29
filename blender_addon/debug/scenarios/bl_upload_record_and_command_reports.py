# File: scenarios/bl_upload_record_and_command_reports.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The scene's record of fetched frames across another client's upload, and
# the reports of the remote commands the debug tools send.
#
#   A. refusal_keeps_known_upload: frames 1 to 3 of upload u1 are recorded;
#      the server refuses one poll (busy with another project, an answer that
#      names no upload), then names u2, another client's upload. The refusal
#      had blanked the upload the add-on knew, so u2 read as the first upload
#      named and the record of u1's frames was kept.
#   B. no_data_keeps_known_upload: the same across an answer of a server
#      holding no data (the project deleted), which names no upload either.
#   C. foreign_upload_ends_fetch_all: a Fetch All of u1 is downloading its
#      first frame when an answer names u2. The record was cleared, and the
#      fetch went on queuing u1's frames, which the pump then applied and
#      recorded under u2. The fetch now ends there, with nothing queued.
#   D. command_refused_offline: a shell command, a data send and a data
#      receive asked for with the connection gone (a loss processed by the
#      same tick). Each was accepted and sent to no backend, which reports
#      nothing, so the add-on showed it in flight until an Abort.
#   E. late_command_report_keeps_build: a shell command runs while a poll
#      finds the server gone, and the artist aborts it; the server is back
#      and Build is clicked. The command's report ended the build's wait
#      with its request still queued.
#   F. docker_stopped_server_keeps_connection: over Docker, an upload meets
#      a stopped server in a running container. The backend read the closed
#      server port as the connection gone, and the add-on disconnected; over
#      SSH the same failure is an error shown on the connection it keeps. A
#      container that has stopped is still the connection lost.
#
# No server, no solver: the real reducer, facade, runner, I/O worker and
# frame apply, with a stub backend.

from __future__ import annotations


from . import _runner as r


NEEDS_BLENDER = True

BACKENDS = ("real",)


_DRIVER_TEMPLATE = r"""
import pickle, threading, time, traceback
result.setdefault("errors", [])
result.setdefault("checks", {})


try:
    import bpy
    import numpy
    from dataclasses import replace

    def imp(m):
        return __import__(pkg + m, fromlist=["x"])

    facade = imp(".core.facade")
    client = imp(".core.client")
    stm = imp(".core.state")
    events = imp(".core.events")
    effects = imp(".core.effects")
    protocol = imp(".core.protocol")
    groups = imp(".models.groups")
    engine, runner, com = facade.engine, facade.runner, facade.communicator
    scene = bpy.context.scene
    record = groups.get_addon_data(scene).state

    ROOT = "/tmp/_rig_upload_record"

    def check(name, ok, details):
        result["checks"][name] = {"ok": bool(ok), "details": details}

    class _Stub:
        backend_type = "linux_native"
        server_port = 9090

        def __init__(self):
            self.entered = threading.Event()
            self.go = threading.Event()
            self.exec_go = threading.Event()
            self.exec_go.set()
            self.build_go = threading.Event()
            self.asked = []

        @property
        def current_directory(self):
            return "/tmp"

        def query(self, request, project, chunk):
            kind = (request or {}).get("request", "")
            self.asked.append(kind)
            if kind == "build":
                self.build_go.wait(5.0)
            return ({}, False)

        def receive_data(self, path, project, chunk_size=None, **_):
            if path.endswith("statistics_manifest.cbor"):
                return b""
            if "vert_" in path:
                self.entered.set()
                self.go.wait(5.0)
                return numpy.zeros((1, 3), dtype=numpy.float32).tobytes()
            raise RuntimeError("rig: nothing else to receive")

        def exec_command(self, command, shell=False, **_):
            self.exec_go.wait(5.0)
            return {"exit_code": 0, "stdout": [], "stderr": []}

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

    def queued():
        with runner._anim_lock:
            return [f[0] for f in runner._anim_frames]

    def answer(uid, status=protocol.STATUS_READY, frame=3, **extra):
        r = {"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": uid,
             "status": status, "frame": frame, "root": ROOT}
        r.update(extra)
        return r

    def polled(resp):
        engine.dispatch(events.ServerPolled(response=resp))
        facade.tick()

    def online(**kw):
        # Connected, and the first answer names u1.
        engine.reset()
        with engine._lock:
            engine._state = replace(
                stm.AppState(), phase=stm.Phase.ONLINE, server=stm.Server.RUNNING,
                solver=stm.Solver.READY, remote_root=ROOT, frame=3, **kw)
        polled(answer("u1"))

    def recorded(frames):
        record.clear_fetched_frames()
        for n in frames:
            record.add_fetched_frame(n)

    saved_name, saved_backend = runner.project_name, runner._backend
    try:
        runner.project_name = "rig-upload-record"

        # A. A refusal between u1 and u2.
        online()
        recorded([1, 2, 3])
        polled({"protocol_version": protocol.PROTOCOL_VERSION, "upload_id": "",
                "status": "", "error": "the server is busy with project 'other'",
                "busy_project": "other", "busy_with": "run", "root": ROOT})
        polled(answer("u2", protocol.STATUS_NO_BUILD, 0))
        after = record.convert_fetched_frames_to_list()
        check("A_refusal_keeps_known_upload", after == [],
              {"record_after_u2": after, "upload_id": engine.state.server_upload_id})

        # B. No data between u1 and u2.
        online()
        recorded([1, 2, 3])
        polled(answer("", protocol.STATUS_NO_DATA, 0))
        polled(answer("u2", protocol.STATUS_NO_BUILD, 0))
        after = record.convert_fetched_frames_to_list()
        check("B_no_data_keeps_known_upload", after == [],
              {"record_after_u2": after, "upload_id": engine.state.server_upload_id})

        # C. Fetch All of u1 downloading its first frame when u2 is named.
        stub = _Stub()
        runner._backend = stub
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        with runner._anim_lock:
            runner._anim_map = {"rig-uuid": numpy.zeros(1, dtype=numpy.int64)}
            runner._anim_upload_id = "u1"
            runner._anim_statistics_manifest = b""
            runner._ensure_fluid_scene = lambda *_: b""
        runner._count_remote_frames = lambda root: 3
        runner._response_cache.record(answer("u1"))
        fetch_id = 51
        online(activity=stm.Activity.FETCHING, fetch_id=fetch_id)
        record.clear_fetched_frames()
        runner.execute(effects.DoFetchFrames(root=ROOT, frame_count=3,
                                             fetch_id=fetch_id))
        downloading = stub.entered.wait(3.0)
        polled(answer("u2", protocol.STATUS_NO_BUILD, 0))
        shown = (engine.state.activity.name, bool(engine.state.error))
        stub.go.set()
        settle(lambda: not runner.commands_pending())
        left = queued()
        client._suspended = None
        client.apply_animation()
        facade.tick()
        after = record.convert_fetched_frames_to_list()
        check("C_foreign_upload_ends_fetch_all",
              downloading and shown == ("IDLE", True) and not left and after == []
              and engine.state.activity == stm.Activity.IDLE,
              {"downloading": downloading, "after_u2": shown, "queued": left,
               "record_after": after, "end": engine.state.activity.name})
        del runner._count_remote_frames
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()

        # D. Commands asked for once the connection is gone.
        runner._backend = None
        offline = {}
        for name, ask in (
            ("exec", lambda: com.exec("true", shell=True)),
            ("send", lambda: com.data_send(ROOT + "/x.bin", b"x")),
            ("receive", lambda: com.data_receive(ROOT + "/x.bin")),
        ):
            online()
            engine.dispatch(events.ConnectionLost(cause="rig"))
            ask()
            settle(lambda: not runner.commands_pending(), limit=1.0)
            offline[name] = engine.state.activity.name
        check("D_command_refused_offline",
              all(v == "IDLE" for v in offline.values()), {"activity": offline})

        # E. A shell command outlives a lost server, then Build is clicked.
        stub = _Stub()
        stub.exec_go.clear()
        runner._backend = stub
        online()
        com.exec("true", shell=True)
        running = engine.state.activity.name
        deadline = time.monotonic() + 3.0
        while not runner.commands_pending() and time.monotonic() < deadline:
            time.sleep(0.01)
        engine.dispatch(events.ServerLost())
        facade.tick()
        com.abort()
        lost = engine.state.activity.name
        back = replace(engine.state, server=stm.Server.RUNNING,
                       solver=stm.Solver.READY)
        with engine._lock:
            engine._state = back
        com.build()
        building = engine.state.activity.name
        stub.exec_go.set()
        deadline = time.monotonic() + 3.0
        while "build" not in stub.asked and time.monotonic() < deadline:
            time.sleep(0.01)
        time.sleep(0.05)
        reports = [type(ev).__name__ for ev in list(engine._queue.queue)]
        facade.tick()
        check("E_late_command_report_keeps_build",
              running == "EXECUTING" and building == "BUILDING"
              and "ExecComplete" in reports
              and engine.state.activity == stm.Activity.BUILDING,
              {"command": running, "after_loss": lost, "build": building,
               "reports": reports,
               "after_reports": engine.state.activity.name})
        stub.build_go.set()
        time.sleep(0.1)
        engine.reset()

        # F. Docker: an upload meets a stopped server in a running container,
        # and then in a container that has stopped.
        backends = imp(".core.backends")
        import socket
        probe = socket.socket()
        probe.bind(("127.0.0.1", 0))
        closed_port = probe.getsockname()[1]
        probe.close()

        class _Container:
            def __init__(self, status):
                self.status = status

            def reload(self):
                pass

        reports = {}
        for status in ("running", "exited"):
            online()
            runner.project_name = "rig-upload-record"
            # What a new transfer does first: the Abort in E left the flag up.
            runner.execute(effects.DoClearInterrupt())
            runner._backend = backends.DockerBackend(
                _Container(status), "/root/ppf-contact-solver", closed_port,
                container="rig")
            runner.execute(effects.DoUploadAtomic(
                project_root=ROOT, data=b"d", param=b"p"))
            deadline = time.monotonic() + 5.0
            seen = []
            while time.monotonic() < deadline:
                seen = [type(ev).__name__ for ev in list(engine._queue.queue)]
                if "ErrorOccurred" in seen or "ConnectionLost" in seen:
                    break
                time.sleep(0.02)
            reports[status] = seen
            runner._backend = None
            engine.reset()
        check("F_docker_stopped_server_keeps_connection",
              "ErrorOccurred" in reports["running"]
              and "ConnectionLost" not in reports["running"]
              and "ConnectionLost" in reports["exited"],
              {"reports": reports})
    finally:
        time.sleep(0.1)
        client._suspended = None
        runner.set_applying(False)
        runner.__dict__.pop("_count_remote_frames", None)
        runner._backend = saved_backend
        runner.project_name = saved_name
        runner.execute(effects.DoResetAnimationBuffer())
        runner.clear_fetched_frames()
        record.clear_fetched_frames()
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
