# File: addon_host_tests/_state_machine_properties_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Properties of the add-on's state machine that hold after any sequence of
# events, checked on seeded random sequences.
#
# The hand-written tests next to this one each walk a path someone thought
# of. This one walks paths nobody thought of: it draws long sequences of
# events (server responses, user requests, worker completions, errors) in
# any order, including orders a real session would rarely produce, such as a
# completion arriving after an abort or a response arriving mid-upload, and
# checks after every single step that the state still makes sense. The seeds
# are fixed, so a run is deterministic and a failure reproduces exactly; the
# failure message names the seed, the step and the events that led there.
#
# Checked after every step:
#   * the transition is pure: the same (state, event) gives the same result
#     twice, and the state handed in is left as it was;
#   * a request its guard refuses hands back the very same state object;
#   * an empty server response leaves the client idle and the server unknown;
#   * a disconnect returns the default state, whatever came before;
#   * a lost connection returns the default state carrying only the error;
#   * a well-formed response marks the server running and the protocol
#     accepted, and mirrors the response's upload id;
#   * abort, terminate and a worker error drop any build owed to an upload;
#   * the stale-poll guard stays within 0..3;
#   * entering a build starts with no pinned upload id, a run or resume
#     seeds the stale-poll guard at its full depth, and a response that
#     reports a starting solver starts it at zero;
#   * the fields that belong to one phase do not outlive it: a build is owed
#     to an upload (and the resume-rebuild flag rides on it) only while that
#     upload is in flight, the stale-poll guard is non-zero only while the
#     solver is starting, and an upload is pinned only while a build is
#     waited on. Each once failed: a server lost mid-upload returned the
#     client to idle still owing a build, a build requested from STARTING
#     kept the guard, and an abort during a build kept the pinned upload.

from __future__ import annotations

import copy
import random
from dataclasses import replace

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def machine():
    return Machine()


class Machine:
    def __init__(self):
        self.state = load_addon_module("core.state")
        self.transitions = load_addon_module("core.transitions")
        self.events = load_addon_module("core.events")
        self.protocol = load_addon_module("core.protocol")


SEEDS = [1, 2, 3, 4]
SEQUENCES = 300
STEPS = 80

STATUSES = [
    "NO_DATA", "NO_BUILD", "BUILDING", "READY", "RESUMABLE", "FAILED",
    "BUSY", "SAVE_AND_QUIT",
]


# ---------------------------------------------------------------------------
# Event generation
# ---------------------------------------------------------------------------

def random_response(m, rng):
    # One answer in eight is the refusal of a server that is busy with
    # another project: an error with no status, naming that project.
    if rng.randrange(8) == 0:
        return {
            "protocol_version": m.protocol.PROTOCOL_VERSION,
            "upload_id": "",
            "status": "",
            "error": "busy with project 'other'",
            "busy_project": "other",
            "busy_with": rng.choice(["build", "run"]),
            "other_solvers": rng.randint(0, 2),
            "root": "/r",
        }
    return {
        "loaded": rng.choice([False, True]),
        "other_solvers": rng.randint(0, 2),
        "protocol_version": m.protocol.PROTOCOL_VERSION,
        "upload_id": rng.choice(["", "u1", "u2", "u3"]),
        "status": rng.choice(STATUSES),
        "error": rng.choice(["", "", "", "e1", "e2", "e3"]),
        "frame": rng.randint(0, 3),
        "initialized": rng.choice([False, True]),
        "root": "/r",
    }


def random_event(m, rng):
    ev = m.events
    makers = [
        # Server responses carry the most weight: they are what arrives most
        # often in a live session, and the richest part of the machine.
        (8, lambda: ev.ServerPolled(response=random_response(m, rng),
                                    answers_start=rng.randrange(4) == 0,
                                    answers_build=rng.randrange(4) == 0)),
        (1, lambda: ev.ServerPolled(response={})),
        (1, lambda: ev.ServerLost(answers_start=rng.randrange(3) == 0,
                                  answers_build=rng.randrange(3) == 0)),
        (2, lambda: ev.PollTick()),
        (2, lambda: ev.BuildRequested()),
        (2, lambda: ev.RunRequested()),
        (2, lambda: ev.ResumeRequested()),
        (1, lambda: ev.AbortRequested()),
        (1, lambda: ev.TerminateRequested()),
        (3, lambda: ev.BuildPipelineRequested(
            data=b"d", param=b"p", data_hash="dh", param_hash="ph",
            preserve_output=rng.choice([False, True]))),
        (1, lambda: ev.UploadOnlyRequested(
            data=b"d", param=b"p", data_hash="dh", param_hash="ph")),
        (3, lambda: ev.UploadPipelineComplete()),
        (1, lambda: ev.ErrorOccurred(error="x", source="w",
                                     answers_start=rng.randrange(3) == 0)),
        # A worker job's error, naming its job as its own report would.
        (1, lambda: ev.ErrorOccurred(error="x", source="w",
                                     **rng.choice([
                                         {"upload_id": rng.randint(1, 2)},
                                         {"fetch_id": rng.randint(1, 2)},
                                         {"command_id": rng.randint(1, 2)},
                                         {"query_failed": True,
                                          "command_id": rng.randint(0, 2)},
                                     ]))),
        (1, lambda: ev.SendDataRequested(remote_path="/r/f", data=b"d",
                                         command_id=rng.randint(1, 2))),
        (1, lambda: ev.SendDataComplete(command_id=rng.randint(1, 2))),
        (1, lambda: ev.FetchRequested()),
        (1, lambda: ev.FetchComplete(total_frames=rng.randint(0, 2))),
        (1, lambda: ev.AllFramesApplied()),
        (1, lambda: ev.FetchFailed(reason="f")),
        (1, lambda: ev.ExecRequested(command="ls", command_id=rng.randint(1, 2))),
        (1, lambda: ev.ExecComplete(command_id=rng.randint(1, 2))),
        (1, lambda: ev.QueryRequested(request={"request": "ping"})),
        (1, lambda: ev.ConnectRequested(backend_type="local")),
        (1, lambda: ev.Connected(remote_root="/r", session_id="s")),
        # Rare, since each one throws the walk back to the start.
        (0.2, lambda: ev.DisconnectRequested()),
        (0.2, lambda: ev.ConnectionLost(cause="c")),
    ]
    weights = [w for w, _ in makers]
    return rng.choices(makers, weights=weights)[0][1]()


def start_states(m):
    st = m.state
    return {
        "online": st.AppState(
            phase=st.Phase.ONLINE, server=st.Server.RUNNING, remote_root="/r"),
        "default": st.AppState(),
    }


# ---------------------------------------------------------------------------
# Invariants
#
# Each takes (machine, state before, event, state after, effects) and returns
# a description of what went wrong, or None.
# ---------------------------------------------------------------------------

def _is_refused(m, s, e):
    """True when ``e`` is a request whose guard ``s`` does not satisfy, so the
    machine has to leave the state exactly as it was."""
    ev, st = m.events, m.state
    Act, Sol = st.Activity, st.Solver
    if isinstance(e, ev.RunRequested):
        return not (s.can_operate
                    and s.solver in (Sol.READY, Sol.RESUMABLE, Sol.FAILED))
    if isinstance(e, ev.ResumeRequested):
        return not (s.can_operate and s.solver in (Sol.RESUMABLE, Sol.FAILED))
    if isinstance(e, ev.BuildRequested):
        return not s.can_operate
    if isinstance(e, (ev.BuildPipelineRequested, ev.UploadOnlyRequested)):
        return not (s.can_operate and s.remote_root)
    if isinstance(e, (ev.SendDataRequested, ev.ExecRequested)):
        return s.busy or s.phase != st.Phase.ONLINE or not e.command_id
    if isinstance(e, ev.FetchRequested):
        return s.busy or s.solver == Sol.STARTING
    if isinstance(e, ev.QueryRequested):
        return s.busy
    if isinstance(e, ev.UploadPipelineComplete):
        # Never refused: a report the state does not wait on is of an upload
        # the server took all the same, and is recorded (own_upload).
        return False
    if isinstance(e, ev.AllFramesApplied):
        return s.activity != Act.APPLYING
    if isinstance(e, ev.FetchFailed):
        return s.activity not in (Act.FETCHING, Act.APPLYING)
    if isinstance(e, ev.ConnectRequested):
        return s.phase != st.Phase.OFFLINE
    if isinstance(e, ev.AbortRequested):
        # Only what is in flight is aborted, and an abort already waited on
        # is not asked again.
        # A build the server runs that the add-on did not start counts.
        outside = (not s.busy and s.server == st.Server.RUNNING
                   and s.solver == st.Solver.BUILDING)
        return not (s.busy or outside) or s.activity == Act.ABORTING
    if isinstance(e, (ev.TerminateRequested, ev.ServerPolled)):
        # Only over a connection.
        return s.phase != st.Phase.ONLINE
    if isinstance(e, (ev.Connected, ev.ConnectionFailed)):
        # An attempt's answer, only while it is awaited.
        return s.phase != st.Phase.CONNECTING
    return False


def inv_purity(m, s, e, t, fx):
    # The function holds no hidden state and mutates nothing it is handed:
    # the same input gives an equal output, and the input is left intact.
    snapshot = copy.deepcopy(s)
    t2, fx2 = m.transitions.transition(s, e)
    if t2 != t or fx2 != fx:
        return "a second call on the same (state, event) gave another result"
    if s != snapshot:
        return "the input state was changed by the call"
    return None


def inv_refused_is_identity(m, s, e, t, fx):
    # A refused request changes nothing at all, not even by rebuilding an
    # equal copy: the caller may compare by identity to tell it was refused.
    if _is_refused(m, s, e) and t is not s:
        return "a guard-refused request did not return the same state object"
    return None


def inv_empty_response(m, s, e, t, fx):
    # An empty response means the server stopped answering. Whatever the
    # client was doing has nobody left to finish it, except a start or a
    # build whose request is still queued: that request's own answer, or
    # its own failure, finishes it; and an upload, a fetch or a command (a
    # data send or receive, a shell command) the worker is carrying out,
    # which its own report finishes.
    ev, st = m.events, m.state
    lost = isinstance(e, ev.ServerLost) or (
        isinstance(e, ev.ServerPolled) and not e.response)
    if lost and not _is_refused(m, s, e):
        if t.server != st.Server.UNKNOWN:
            return "a lost server was not marked unknown"
        start_queued = (s.solver == st.Solver.STARTING
                        and s.starting_poll_guard > 0 and not e.answers_start)
        own_build = e.answers_build and s.build_requests == 1
        build_queued = (s.activity == st.Activity.BUILDING
                        and not s.server_building and not own_build)
        transfer = s.activity in (st.Activity.SENDING, st.Activity.FETCHING,
                                  st.Activity.APPLYING) or bool(s.command_id)
        if transfer and t.activity != s.activity:
            return "a lost server ended an upload, a fetch or a command under way"
        if start_queued:
            if (t.solver, t.starting_poll_guard) != (
                    st.Solver.STARTING, s.starting_poll_guard):
                return "a lost server dropped a start still unanswered"
        elif build_queued:
            if (t.activity, t.solver) != (st.Activity.BUILDING, st.Solver.BUILDING):
                return "a lost server dropped a build still unanswered"
        elif t.activity != st.Activity.IDLE and not transfer:
            return "an empty response left activity or server set"
    return None


def inv_disconnect(m, s, e, t, fx):
    # Disconnecting forgets everything; a fresh connect starts from scratch.
    if isinstance(e, m.events.DisconnectRequested):
        if replace(t, error="") != m.state.AppState():
            return "disconnect did not return the default state"
    return None


def inv_connection_lost(m, s, e, t, fx):
    # A dropped connection forgets everything too, but says why.
    if isinstance(e, m.events.ConnectionLost):
        if t != m.state.AppState(error=t.error) or not t.error:
            return "a lost connection did not return the default state with an error"
    return None


def inv_well_formed_response(m, s, e, t, fx):
    # Any response with a protocol version this client speaks and a status
    # proves the server is up and compatible, and its upload id is the one
    # the server now holds.
    ev, st = m.events, m.state
    # (A refusal from before an unanswered start request is discarded whole.)
    discarded = (
        isinstance(e, ev.ServerPolled) and bool(e.response.get("busy_project"))
        and not e.answers_start and s.solver == st.Solver.STARTING
        and s.starting_poll_guard > 0) or _is_refused(m, s, e)
    if isinstance(e, ev.ServerPolled) and e.response and not discarded:
        if t.server != st.Server.RUNNING or not t.version_ok:
            return "a well-formed response did not mark the server running"
        if t.server_upload_id != e.response["upload_id"]:
            return "a well-formed response's upload id was not mirrored"
    return None


def inv_give_up_drops_owed_build(m, s, e, t, fx):
    # Giving up on whatever is in flight also gives up on the build an
    # upload would have chained.
    ev, st = m.events, m.state
    if _is_refused(m, s, e):
        return None
    outside = not s.busy and s.solver == st.Solver.BUILDING
    if isinstance(e, ev.AbortRequested) and not (
            s.server == st.Server.RUNNING
            and (s.activity == st.Activity.BUILDING or outside)):
        # Only a build's cancel is waited on (the server's); with no server
        # running, or another job aborted, the abort is over at once.
        if t.activity != st.Activity.IDLE:
            return "an abort with no build to wait for did not end at once"
    elif isinstance(e, (ev.AbortRequested, ev.TerminateRequested)):
        if t.activity != st.Activity.ABORTING:
            return "abort or terminate did not enter ABORTING"
    if isinstance(e, ev.ErrorOccurred):
        # An error ends the job it names, and an error naming none ends
        # nothing shown: it is another job's.
        of_shown = (
            (e.upload_id and e.upload_id == s.upload_req
             and s.activity == st.Activity.SENDING and not s.command_id)
            or (e.fetch_id and e.fetch_id == s.fetch_id
                and s.activity in (st.Activity.FETCHING, st.Activity.APPLYING))
            or (e.command_id and e.command_id == s.command_id))
        if of_shown and t.activity != st.Activity.IDLE:
            return "the error of the job shown did not end it"
        if not (e.upload_id or e.fetch_id or e.command_id or e.query_failed) \
                and t.activity != s.activity:
            return "an error naming no job ended what was shown"
    if isinstance(e, (ev.AbortRequested, ev.TerminateRequested)) or (
            isinstance(e, ev.ErrorOccurred) and t.activity == st.Activity.IDLE):
        if t.pending_build or t.pending_build_preserve_output:
            return "giving up kept an owed build"
    return None


def inv_guard_bounded(m, s, e, t, fx):
    # The guard is up or down: a start request is unanswered, or none is.
    if t.starting_poll_guard not in (0, 1):
        return f"starting_poll_guard={t.starting_poll_guard} is not 0 or 1"
    return None


def inv_guard_holds_until_the_start_is_answered(m, s, e, t, fx):
    # While a start request is unanswered, nothing the server says that is
    # not its answer may read as the run being over (or as anything but
    # the run starting or under way), whatever it carries: an old status,
    # the last run's error, an old refusal.
    ev, st = m.events, m.state
    if (isinstance(e, ev.ServerPolled) and e.response and not e.answers_start
            and s.solver == st.Solver.STARTING and s.starting_poll_guard > 0):
        if t.solver not in (st.Solver.STARTING, st.Solver.RUNNING, st.Solver.SAVING):
            return f"an answer from before the start read as {t.solver.name}"
    if (isinstance(e, ev.ErrorOccurred) and not e.answers_start
            and s.solver == st.Solver.STARTING
            and t.starting_poll_guard != s.starting_poll_guard):
        return "another command's error lowered the guard"
    if (isinstance(e, ev.ServerPolled) and e.response and e.answers_start
            and t.starting_poll_guard != 0):
        return "the start's own answer left the guard up"
    return None


def inv_build_waits_for_its_request(m, s, e, t, fx):
    # While a build request is unanswered (the server has neither answered
    # it nor reported the build in progress), nothing else the server says
    # reads as the build's verdict or ends the wait without an error, except
    # the refusal of a server busy with another project.
    ev, st = m.events, m.state
    if (isinstance(e, ev.ServerPolled) and e.response and not e.answers_build
            and s.activity == st.Activity.BUILDING and not s.server_building
            and not e.response.get("busy_project")):
        if t.solver in (st.Solver.READY, st.Solver.RESUMABLE, st.Solver.FAILED):
            return f"an answer from before the build request read as {t.solver.name}"
        if t.activity == st.Activity.IDLE and not t.error:
            return "an answer from before the build request ended the wait"
    return None


def inv_busy_elsewhere(m, s, e, t, fx):
    # A server busy with another project offers this one nothing, and no
    # launch stage is shown except of a run in flight.
    st = m.state
    if t.busy_project and t.can_operate:
        return "commands offered while the server is busy with another project"
    if t.busy_project and t.server != st.Server.RUNNING:
        return "busy_project outlived the server that reported it"
    if t.solver_loaded and t.solver not in (
            st.Solver.STARTING, st.Solver.RUNNING, st.Solver.SAVING):
        return f"solver_loaded while solver={t.solver.name}"
    if t.watching and t.activity == st.Activity.IDLE:
        _, effs = m.transitions.transition(t, m.events.PollTick())
        if not effs:
            return "nothing polls while something outside is watched for"
    return None


def inv_fresh_entries(m, s, e, t, fx):
    # A stale value left in a field from an earlier operation must never
    # act on the next one: a build always begins unpinned, so its first
    # response pins the upload it is really building, and a run or resume
    # always begins with its guard up.
    st = m.state
    if (t.activity == st.Activity.BUILDING
            and s.activity != st.Activity.BUILDING
            and t.active_upload_id != ""):
        return "a build began with an upload id already pinned"
    if (isinstance(e, (m.events.RunRequested, m.events.ResumeRequested))
            and t is not s and t.starting_poll_guard != 1):
        return "a run or resume did not raise the starting guard"
    # A response that itself reports a starting solver is fresh news, not a
    # stale poll, so it begins with no budget to discard anything.
    if (isinstance(e, m.events.ServerPolled)
            and s.solver != st.Solver.STARTING
            and t.solver == st.Solver.STARTING
            and t.starting_poll_guard != 0):
        return "a response entering STARTING carried a stale-poll guard"
    return None


def inv_pending_build_only_while_sending(m, s, e, t, fx):
    # The owed build belongs to the upload in flight; once nothing is being
    # sent, nothing can complete the upload and chain the build.
    st = m.state
    if t.pending_build and t.activity != st.Activity.SENDING:
        return f"pending_build set while activity={t.activity.name}"
    if t.pending_build_preserve_output and not t.pending_build:
        return "pending_build_preserve_output set without pending_build"
    return None


def inv_guard_only_while_starting(m, s, e, t, fx):
    # The guard exists to discard stale polls while a run is starting.
    st = m.state
    if t.starting_poll_guard > 0 and t.solver != st.Solver.STARTING:
        return (f"starting_poll_guard={t.starting_poll_guard} "
                f"while solver={t.solver.name}")
    return None


def inv_upload_pinned_only_while_building(m, s, e, t, fx):
    # The pinned upload id identifies the build in flight and means nothing
    # once there is none.
    st = m.state
    if t.active_upload_id != "" and t.activity != st.Activity.BUILDING:
        return (f"active_upload_id={t.active_upload_id!r} "
                f"while activity={t.activity.name}")
    return None


HOLDING = [
    inv_purity,
    inv_refused_is_identity,
    inv_empty_response,
    inv_disconnect,
    inv_connection_lost,
    inv_well_formed_response,
    inv_give_up_drops_owed_build,
    inv_guard_bounded,
    inv_guard_holds_until_the_start_is_answered,
    inv_build_waits_for_its_request,
    inv_busy_elsewhere,
    inv_fresh_entries,
    # The phase-scoped fields: transition() drops each once the state has
    # left the phase it belongs to (transitions._scoped).
    inv_pending_build_only_while_sending,
    inv_guard_only_while_starting,
    inv_upload_pinned_only_while_building,
]


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------

def _describe(e):
    name = type(e).__name__
    if name == "ServerPolled":
        r = e.response
        if not r:
            return "ServerPolled({})"
        extra = "".join(
            f" {k}={r[k]!r}" for k in (
                "error", "frame", "initialized", "loaded", "busy_project",
                "other_solvers") if r.get(k))
        if e.answers_start:
            extra += " answers_start"
        return f"ServerPolled({r['status']} upload={r['upload_id']!r}{extra})"
    return repr(e)


def walk(m, seed, start, checks):
    """Run SEQUENCES random sequences from ``start``, checking every invariant
    in ``checks`` after every step. Fails on the first violation."""
    rng = random.Random(seed)
    origin = start_states(m)[start]
    for seq in range(SEQUENCES):
        s = origin
        history = []
        for step in range(STEPS):
            e = random_event(m, rng)
            history.append(e)
            t, fx = m.transitions.transition(s, e)
            for check in checks:
                problem = check(m, s, e, t, fx)
                if problem:
                    trail = "\n  ".join(_describe(x) for x in history)
                    pytest.fail(
                        f"{check.__name__}: {problem}\n"
                        f"seed={seed} start={start} sequence={seq} "
                        f"step={step}\nevents:\n  {trail}",
                        pytrace=False,
                    )
            s = t


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("start", ["online", "default"])
@pytest.mark.parametrize("seed", SEEDS)
def test_invariants_hold_on_random_sequences(machine, seed, start):
    walk(machine, seed, start, HOLDING)
