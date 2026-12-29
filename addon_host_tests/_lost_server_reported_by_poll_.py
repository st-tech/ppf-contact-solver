# File: addon_host_tests/_lost_server_reported_by_poll_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# A server that answered and then stopped answering is reported lost by the
# background poll, not only by a user request.
#
# EffectRunner._do_query used to dispatch ServerLost only for a query that
# carried a request. A background poll that got no answer stayed silent, so a
# server that crashed, stopped on its idle timeout or was killed on the host
# left the panel showing a run in progress (or a build being waited on) until
# someone pressed a button that sends a request. A background poll now reports
# it when the connection is REFUSED, which is what a server that is gone
# does. The silence is kept for a server that has never answered (``server``
# not RUNNING), since one still booting must not trip a lost-server reset,
# and for a live server that accepted the connection and stalled past the
# channel timeout, which it does while finalizing a run.
#
# Covers, with the real runner and the real query channel code against a
# stand-in engine and a stand-in channel:
#   * a refused background poll of a server seen RUNNING dispatches
#     ServerLost;
#   * a stalled background poll of a server seen RUNNING dispatches nothing;
#   * a failed background poll of a server not yet answering dispatches
#     nothing, refused or stalled;
#   * a refused request dispatches ServerLost; a request a live server
#     stalls on dispatches ErrorOccurred, which ends the operation with an
#     error and keeps the server state (it used to report ServerLost too,
#     blanking a healthy server's panel);
#   * Terminate whose follow-up poll stalls dispatches ErrorOccurred, not
#     the empty response that reads as a server gone;
#   * a poll that is answered dispatches ServerPolled, and a refusal after an
#     answer is still reported (the record of the last failure is reset);
#   * ServerLost from a running solver leaves no run shown in progress.

from __future__ import annotations

import json
import socket
import threading

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def mods():
    return (load_addon_module("core.state"), load_addon_module("core.events"),
            load_addon_module("core.transitions"),
            load_addon_module("core.effect_runner"),
            load_addon_module("core.backends"))


class Channel:
    """A query channel that answers, or accepts and then never answers."""

    def __init__(self, answers: bool):
        self.answers = answers
        self.reply = [json.dumps({"status": "ok"}).encode(), b""]

    def settimeout(self, _seconds):
        pass

    def sendall(self, _data):
        pass

    def send(self, data):
        return len(data)

    def recv(self, _n):
        if self.answers == "closes":
            return b""
        if self.answers == "resets":
            raise ConnectionResetError(104, "Connection reset by peer")
        if not self.answers:
            raise socket.timeout("timed out")
        return self.reply.pop(0)

    def close(self):
        pass


class Backend:
    """The real query code over a stand-in channel."""

    def __init__(self, backends, server, alive=True):
        self.backends = backends
        self.server = server  # "answers", "refuses", "stalls", "closes", "resets"
        self.alive = alive  # the transport to the solver host (an ssh session)

    def is_alive(self):
        return self.alive

    def open_channel(self):
        if self.server == "refuses":
            raise ConnectionRefusedError(111, "Connection refused")
        answers = {"answers": True, "stalls": False}
        return Channel(answers=answers.get(self.server, self.server))

    def query(self, request, project, chunk):
        return self.backends._query_via_channel(self.open_channel, request,
                                                project, chunk)


def dispatched(mods, server, behaviour, request, terminate=False, alive=True):
    state, _, _, runner_mod, backends = mods

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.ONLINE, server=server,
                                        remote_root="/r")
            self.sent = []

        def dispatch(self, event):
            self.sent.append(type(event).__name__)

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    runner.stop()  # no ping thread or worker: _do_query is called directly
    runner._backend = Backend(backends, behaviour, alive)
    runner._project_name = "p"
    if terminate:
        runner._do_terminate()
    else:
        runner._do_query(request)
    return engine.sent


@pytest.mark.parametrize("server, behaviour, request_, expected", [
    ("RUNNING", "refuses", None, ["ServerLost"]),
    ("RUNNING", "stalls", None, []),
    ("UNKNOWN", "refuses", None, []),
    ("UNKNOWN", "stalls", None, []),
    ("RUNNING", "refuses", {"request": "delete"}, ["ServerLost"]),
    ("RUNNING", "stalls", {"request": "delete"}, ["ErrorOccurred"]),
    ("UNKNOWN", "refuses", {"request": "delete"}, ["ServerLost"]),
    ("UNKNOWN", "stalls", {"request": "delete"}, ["ErrorOccurred"]),
    # A published Docker port with nothing behind it accepts, then closes.
    ("RUNNING", "closes", None, ["ServerLost"]),
    ("RUNNING", "resets", None, ["ServerLost"]),
    ("UNKNOWN", "closes", None, []),
    ("RUNNING", "closes", {"request": "delete"}, ["ServerLost"]),
])
def test_an_unanswered_query(mods, server, behaviour, request_, expected):
    state = mods[0]
    assert dispatched(mods, getattr(state.Server, server), behaviour,
                      request_) == expected


def test_an_answered_poll_is_not_a_loss_and_resets_the_record(mods):
    state = mods[0]
    running = state.Server.RUNNING
    assert dispatched(mods, running, "refuses", None) == ["ServerLost"]
    assert dispatched(mods, running, "answers", None) == ["ServerPolled"]
    assert dispatched(mods, running, "stalls", None) == []
    assert dispatched(mods, running, "refuses", None) == ["ServerLost"]


# The transport itself is closed: whatever the server was thought to be, and
# poll or request, the query reports the loss, marked so the add-on goes
# offline rather than asking again over a connection that is gone.
@pytest.mark.parametrize("server", ["RUNNING", "UNKNOWN"])
@pytest.mark.parametrize("request_", [None, {"request": "delete"}])
def test_a_closed_transport_is_reported_as_lost(mods, server, request_):
    state = mods[0]
    assert dispatched(mods, getattr(state.Server, server), "stalls", request_,
                      alive=False) == ["ServerLost"]


def test_a_lost_server_ends_the_shown_run(mods):
    state, events, transitions, _, _ = mods
    s = state.AppState(phase=state.Phase.ONLINE, server=state.Server.RUNNING,
                       remote_root="/r", solver=state.Solver.RUNNING)
    s, _ = transitions.transition(s, events.ServerLost())
    assert s.server != state.Server.RUNNING
    assert s.solver != state.Solver.RUNNING


@pytest.mark.parametrize("behaviour, expected", [
    ("answers", "ServerPolled"),
    ("stalls", "ErrorOccurred"),
    ("refuses", "ServerPolled"),  # the empty response: the server is gone
])
def test_terminate_reports_a_stall_as_a_failed_request(mods, behaviour, expected):
    state = mods[0]
    sent = dispatched(mods, state.Server.RUNNING, behaviour, None, terminate=True)
    assert sent == [expected]


def test_a_stalled_request_keeps_the_server(mods):
    state, events, transitions, runner_mod, _ = mods
    s = state.AppState(phase=state.Phase.ONLINE, server=state.Server.RUNNING,
                       remote_root="/r", solver=state.Solver.RUNNING,
                       activity=state.Activity.EXECUTING)
    # As _do_query reports it: a request left unanswered, here a status update's.
    s, _ = transitions.transition(s, events.ErrorOccurred(
        error=runner_mod._NO_ANSWER, source="query", query_failed=True))
    assert s.server == state.Server.RUNNING
    assert s.solver == state.Solver.RUNNING
    assert s.activity == state.Activity.IDLE and s.error


@pytest.mark.parametrize("activity, expected", [
    # The Abort is done: the old job's error is no news.
    ("IDLE", []),
    # Aborting waits on a build, which a transfer's error does not end.
    ("ABORTING", []),
])
def test_an_aborted_transfers_late_error(mods, activity, expected):
    state, _, _, runner_mod, _ = mods

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.ONLINE,
                                        activity=getattr(state.Activity, activity))
            self.sent = []

        def dispatch(self, event):
            self.sent.append(type(event).__name__)

    class Alive:
        def is_alive(self):
            return True

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    reported, done = [], threading.Event()
    runner._report = lambda event: reported.append(type(event).__name__)

    def interrupted(*_):
        runner._interrupt.set()  # the Abort, while the job was running
        try:
            raise RuntimeError("Upload interrupted")
        finally:
            runner._submit_cmd(done.set)

    runner._do_send_data = interrupted
    runner._backend = Alive()
    try:
        runner._submit_cmd(runner._do_send_data)
        assert done.wait(5)
    finally:
        runner._backend = None
        runner.stop()
    assert reported == expected


def test_a_loss_found_after_the_connection_moved_on_keeps_the_new_queue(mods):
    # A job fails and the transport is found gone, but a Disconnect and a
    # Connect landed between the job's check of its connection and the
    # clearing of the queue: the new connection's queued job ran on, and no
    # loss was reported into it. Before, its queue was cleared, so an upload
    # or a build request queued there never ran nor reported.
    state, _, _, runner_mod, _ = mods

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.ONLINE)
            self.sent = []

        def dispatch(self, event):
            self.sent.append(type(event).__name__)

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    ran = threading.Event()

    class MovedOn:
        moved = False

        def is_alive(self):
            if not self.moved:
                self.moved = True
                runner._next_connection()
                runner._submit_cmd(ran.set)
            return False

    def failing():
        raise RuntimeError("transport closed")

    runner._backend = MovedOn()
    try:
        runner._submit_cmd(failing)
        assert ran.wait(5), "the new connection's queued job was cleared"
    finally:
        runner._backend = None
        runner.stop()
    assert "ConnectionLost" not in engine.sent


def test_a_backend_a_disable_cut_off_while_probing_is_closed_once(mods, monkeypatch):
    # An attempt adopts its backend and probes the host; a disable (stop)
    # takes its ticket, and the enable reports the attempt failed: it closes
    # the backend with that report, once, and the attempt's own end closes
    # nothing more. Before, it stayed published offline (the Refresh probes
    # ran on it), and a connect made before the probes ended had the old
    # attempt leave it open for good.
    state, events, _, runner_mod, _ = mods

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.CONNECTING)
            self.sent = []

        def dispatch(self, event):
            self.sent.append(type(event).__name__)

    class Backend:
        closed = 0

        def disconnect(self):
            Backend.closed += 1

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    old = Backend()
    probing, release = threading.Event(), threading.Event()
    monkeypatch.setattr(runner_mod, "create_backend", lambda *_a: old)

    def probe(_backend, _generation=None):
        probing.set()
        assert release.wait(5)

    runner._probe_solver_host_gpus = probe
    runner._probe_solver_host_builds = lambda _backend, _generation=None: None
    runner._last_saved_session_id = lambda: ""
    runner._saved_record_run = lambda: ""
    runner._saved_record_upload = lambda: ""
    try:
        epoch = runner._take_connect_ticket()
        attempt = threading.Thread(target=runner._do_connect,
                                   args=("local", {}, "s", "", "", "", epoch))
        attempt.start()
        assert probing.wait(5)
        runner.stop()
        runner.restart()
        closed_at_enable = Backend.closed
        published_at_enable = runner._backend
        release.set()
        attempt.join(5)
    finally:
        release.set()
        runner.stop()
    assert closed_at_enable == 1
    assert published_at_enable is None
    assert Backend.closed == 1
    assert "ConnectionFailed" in engine.sent
    assert runner._backend is None
    assert "Connected" not in engine.sent


@pytest.mark.parametrize("activity, ends", [
    ("BUILDING", True),      # waited on the stopped server's polls
    ("ABORTING", False),     # its cancel and terminate are still to be answered
    ("SENDING", False),      # the worker's own job: its report ends it
])
def test_a_failed_stop_ends_what_waited_on_the_server(mods, activity, ends):
    # A protocol mismatch asks for the server to be stopped; when that stop
    # fails the server is no longer known to run and nothing polls it. A build
    # waited on stayed shown with nothing left to end it.
    state, events, transitions, _, _ = mods
    s = state.AppState(phase=state.Phase.ONLINE, server=state.Server.STOPPING,
                       activity=getattr(state.Activity, activity),
                       solver=state.Solver.BUILDING, server_building=True,
                       version_ok=False, remote_root="/r", upload_req=7)
    after, _ = transitions.transition(s, events.ErrorOccurred(
        error="stop failed", ends_stop=True))
    assert after.server == state.Server.UNKNOWN
    assert (after.activity == state.Activity.IDLE) is ends


@pytest.mark.parametrize("exit_code", [None, 0])
def test_stop_server_looks_at_the_port_once_ours_is_gone(mods, monkeypatch,
                                                         exit_code):
    backends = mods[4]
    asked = []
    monkeypatch.setattr(backends, "kill_local_server",
                        lambda port: asked.append(port) or "killed")

    class Exited:
        def poll(self):
            return 0

    class Native:
        _port = 9090
        _process = None if exit_code is None else Exited()

    assert backends._native_stop_server(Native()) == "killed"
    assert asked == [9090]


def _starting(state):
    return state.AppState(phase=state.Phase.ONLINE, server=state.Server.RUNNING,
                          remote_root="/r", solver=state.Solver.STARTING,
                          run_clears_record=True, start_drops_buffer=True,
                          starting_poll_guard=1)


# The start request itself finds the transport closed after it was sent: the
# start is settled once. Delegated through the public ``transition``, the
# loss settled it twice, running the run's clearing effects a second time.
def test_a_closed_transport_settles_a_starting_run_once(mods):
    state, events, transitions, _, _ = mods
    s2, effects = transitions.transition(
        _starting(state), events.ServerLost(transport_dead=True, answers_start=True))
    names = [type(e).__name__ for e in effects]
    assert names.count("DoRunTakenUp") == 1, names
    assert names.count("DoDisconnect") == 1, names
    assert s2.phase == state.Phase.OFFLINE


# Another request (a poll, a build) or a command finds the transport closed
# while a Run waits for its answer: that start never reached the server (had
# it run first, its own answer settled it), so the scene's fetched frames and
# animation are kept. Taken up, they were cleared for a run that never began.
@pytest.mark.parametrize("loss", ["poll", "command"])
def test_a_loss_found_by_another_request_turns_the_start_down(mods, loss):
    state, events, transitions, _, _ = mods
    event = (events.ServerLost(transport_dead=True) if loss == "poll"
             else events.ConnectionLost(cause="closed", unsent=False))
    s2, effects = transitions.transition(_starting(state), event)
    names = [type(e).__name__ for e in effects]
    assert "DoRunTakenUp" not in names, names
    assert names.count("DoDisconnect") == 1, names
    assert s2.phase == state.Phase.OFFLINE


def test_a_disable_right_after_an_attempt_reported_keeps_its_backend(mods):
    # An attempt that has queued its Connected report holds a live backend; the
    # add-on is still CONNECTING until the engine takes the report. A disable
    # and enable in that window must not report the attempt failed and close
    # the backend, or the report would land ONLINE with no backend.
    state, events, _, runner_mod, _ = mods

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.CONNECTING)
            self.sent = []

        def dispatch(self, event):
            self.sent.append(type(event).__name__)

    class Connected:
        pass

    class Backend:
        closed = 0

        def disconnect(self):
            Backend.closed += 1

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    backend = Backend()
    try:
        epoch = runner._take_connect_ticket()
        runner._backend = backend
        assert runner._report_attempt(epoch, Connected())
        runner.stop()
        runner.restart()
    finally:
        runner.stop()
    assert engine.sent == ["Connected"]
    assert runner._backend is backend
    assert Backend.closed == 0


def test_a_terminate_that_never_reached_a_running_server_is_reported(mods, monkeypatch):
    state, _, _, runner_mod, backends = mods
    monkeypatch.setattr(runner_mod.time, "sleep", lambda _s: None)

    class Busy(Channel):
        def __init__(self):
            super().__init__(answers=True)
            self.reply = [json.dumps({"status": "BUSY"}).encode(), b""]

    class OnceRefused(Backend):
        opened = 0

        def open_channel(self):
            self.opened += 1
            if self.opened == 1:
                raise ConnectionRefusedError(111, "Connection refused")
            return Busy()

    class Engine:
        def __init__(self):
            self.state = state.AppState(phase=state.Phase.ONLINE,
                                        server=state.Server.RUNNING, remote_root="/r")
            self.sent = []

        def dispatch(self, event):
            self.sent.append((type(event).__name__, getattr(event, "error", "")))

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    runner.stop()
    runner._backend = OnceRefused(backends, "answers")
    runner._project_name = "p"
    runner._do_terminate()
    assert engine.sent == [("ErrorOccurred", "Terminate was not delivered to the server")]


@pytest.mark.parametrize("server, error, request_, expected", [
    # Found by the heartbeat, or in the place of a server shown running.
    ("UNKNOWN", "", None, ["ServerLost", "ErrorOccurred"]),
    ("RUNNING", "other build", None, ["ServerLost", "ErrorOccurred"]),
    # A request of the user's is always answered.
    ("UNKNOWN", "other build", {"request": "build"},
     ["ServerLost", "ErrorOccurred"]),
    # Already said, and nothing changed: the heartbeat stays quiet.
    ("UNKNOWN", "other build", None, []),
    # The stop under way reports what became of the server.
    ("STOPPING", "", None, []),
])
def test_a_native_server_of_another_build_is_never_reported_as_polled(
        mods, server, error, request_, expected):
    state, _, _, runner_mod, backends = mods

    class Native(backends.LinuxNativeBackend):
        def __init__(self):
            pass

        def is_alive(self):
            return True

        def query(self, request, project, chunk):
            return {"status": "ok"}, True

        def other_build_refusal(self, response):
            return "other build"

    class Engine:
        def __init__(self):
            self.state = state.AppState(
                phase=state.Phase.ONLINE, server=getattr(state.Server, server),
                error=error, remote_root="/r")
            self.sent = []

        def dispatch(self, event):
            self.sent.append(type(event).__name__)

    engine = Engine()
    runner = runner_mod.EffectRunner(engine)
    runner.stop()
    runner._backend = Native()
    runner._project_name = "p"
    runner._do_query(request_)
    assert engine.sent == expected
