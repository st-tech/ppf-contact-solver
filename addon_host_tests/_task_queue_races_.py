# File: addon_host_tests/_task_queue_races_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The task queue under many threads: a call whose cancellation answered "it
# never ran" never runs, a call that was not cancelled while queued runs
# exactly once, a call Stop refused never runs, and nothing is left in any
# table when every call has ended. The pump runs on its own thread, as
# Blender's timer does, and the posters race it with cancel, orphan and Stop.
# ``QUINT_TASK_RACES`` raises the number of calls per thread for a long run.

from __future__ import annotations

import os
import random
import threading
import time

import pytest

from conftest import load_addon_module

THREADS = 6
PER_THREAD = int(os.environ.get("QUINT_TASK_RACES", "1500"))


@pytest.fixture()
def ts(monkeypatch):
    tasks = load_addon_module("mcp.task_system")
    # Whatever an earlier test left behind is not this test's.
    with tasks._mcp_lock:
        tasks._mcp_task_queue.clear()
        tasks._mcp_results.clear()
        tasks._mcp_running.clear()
        tasks._cancelled_tasks.clear()
        tasks._orphaned_tasks.clear()
        tasks._stoppers.clear()
    return tasks


def _race(ts, monkeypatch, *, with_stop: bool, seed: int):
    protocol = load_addon_module("mcp.protocol")
    executed = []  # task ids, in the order they ran
    exec_lock = threading.Lock()

    def execute(task_type, args):
        with exec_lock:
            executed.append(args["id"])
        if args["slow"]:
            time.sleep(0.0005)
        return {"status": "success", "id": args["id"]}

    monkeypatch.setattr(ts, "_execute_blender_task", execute)
    monkeypatch.setattr(ts, "history_moves", lambda: 0)

    stop_pump = threading.Event()

    def pump():
        while not stop_pump.is_set():
            ts.process_mcp_tasks()
            time.sleep(0)

    pump_thread = threading.Thread(target=pump, daemon=True)
    pump_thread.start()

    verdicts = []  # (task id, how it ended)
    out_lock = threading.Lock()
    failures = []

    def poster(index):
        rng = random.Random(seed * 1000 + index)
        for n in range(PER_THREAD):
            ident = f"t{index}_{n}"
            task_id = ts.post_mcp_task("x", {"id": ident, "slow": rng.random() < 0.2})
            how = rng.choice(["cancel", "cancel", "orphan", "orphan_then_cancel", "collect"])
            if with_stop and rng.random() < 0.02:
                ts.refuse_queued_tasks()
            if how == "cancel":
                if rng.random() < 0.5:
                    time.sleep(0)
                queued = ts.cancel_mcp_task(task_id)
                end = "cancelled_queued" if queued else "cancelled_late"
            elif how == "orphan_then_cancel":
                # A dropped legacy request, whose cancellation comes later.
                ts.orphan_mcp_task(task_id)
                if rng.random() < 0.5:
                    time.sleep(0)
                queued = ts.cancel_mcp_task(task_id)
                end = "cancelled_queued" if queued else "cancelled_late"
            elif how == "orphan":
                ts.orphan_mcp_task(task_id)
                end = "orphaned"
            else:
                deadline = time.time() + 20
                end = None
                while time.time() < deadline:
                    try:
                        found, _ = ts.try_get_mcp_result(task_id)
                    except protocol.ProtocolError:
                        end = "refused"
                        break
                    if found:
                        end = "collected"
                        break
                    time.sleep(0)
                if end is None:
                    failures.append(f"{ident} never ended")
                    end = "lost"
            with out_lock:
                verdicts.append((ident, end))

    threads = [threading.Thread(target=poster, args=(i,)) for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not any(t.is_alive() for t in threads), "a poster hung"
    deadline = time.time() + 20
    while time.time() < deadline and (ts._mcp_task_queue or ts._mcp_running):
        time.sleep(0.001)
    stop_pump.set()
    pump_thread.join(5)
    assert not failures, failures[:3]

    ran = {}
    for ident in executed:
        ran[ident] = ran.get(ident, 0) + 1
    assert all(n == 1 for n in ran.values()), "a call ran twice"
    for ident, end in verdicts:
        if end == "cancelled_queued":
            assert ident not in ran, f"{ident} was cancelled while queued, then ran"
        elif end == "collected":
            assert ident in ran, f"{ident} was collected without running"
        elif end == "refused":
            assert ident not in ran, f"{ident} was refused by Stop, then ran"
    assert len(verdicts) == THREADS * PER_THREAD
    with ts._mcp_lock:
        left = (list(ts._mcp_task_queue), set(ts._mcp_running), dict(ts._mcp_results),
                set(ts._cancelled_tasks), set(ts._orphaned_tasks),
                dict(ts._stoppers))
    assert not any(left), f"tables not empty at the end: {left}"


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_cancel_orphan_and_collect_race_the_pump(ts, monkeypatch, seed):
    _race(ts, monkeypatch, with_stop=False, seed=seed)


@pytest.mark.parametrize("seed", [4, 5])
def test_stop_races_the_pump_and_the_posters(ts, monkeypatch, seed):
    _race(ts, monkeypatch, with_stop=True, seed=seed)


def test_a_session_cancellation_races_the_post_and_the_pump(ts, monkeypatch):
    """``Session.cancel_request`` against ``post_task``: a request cancelled
    before its task was queued queues none, one whose cancellation took the
    task off the queue never runs it, and the rest run once."""
    sessions = load_addon_module("mcp.sessions")
    executed = []
    lock = threading.Lock()

    def execute(task_type, args):
        with lock:
            executed.append(args["id"])
        return {"status": "success"}

    monkeypatch.setattr(ts, "_execute_blender_task", execute)
    monkeypatch.setattr(ts, "history_moves", lambda: 0)
    took_off_queue = set()
    real_cancel = sessions.cancel_mcp_task

    def recording_cancel(task_id):
        queued = real_cancel(task_id)
        if queued:
            with lock:
                took_off_queue.add(task_id)
        return queued

    monkeypatch.setattr(sessions, "cancel_mcp_task", recording_cancel)
    stop_pump = threading.Event()

    def pump():
        while not stop_pump.is_set():
            ts.process_mcp_tasks()
            time.sleep(0)

    threading.Thread(target=pump, daemon=True).start()
    session = sessions.Session("s", "2025-11-25")
    posted = {}  # ident -> task id or None
    still_queued = []
    posted_after_cancel = []
    out_lock = threading.Lock()

    def client(index):
        rng = random.Random(index)
        for n in range(PER_THREAD):
            ident = f"c{index}_{n}"
            request_id = ident
            entry = session.begin_request(request_id)
            def cancel_then_look():
                time.sleep(rng.random() * 0.0002)
                if session.cancel_request(request_id) and entry.task_id is not None:
                    # The notification is answered once this returns: a call
                    # still queued by then must already be off the queue.
                    with ts._mcp_lock:
                        if any(t["id"] == entry.task_id for t in ts._mcp_task_queue):
                            still_queued.append(entry.task_id)

            canceller = threading.Thread(target=cancel_then_look)
            canceller.start()
            def post():
                # Called under the session's lock: a request cancelled by now
                # must not reach the queue.
                if entry.cancelled.is_set():
                    posted_after_cancel.append(ident)
                return ts.post_mcp_task("x", {"id": ident})

            task_id = session.post_task(entry, post)
            with out_lock:
                posted[ident] = task_id
            canceller.join()
            if task_id is not None:
                ts.orphan_mcp_task(task_id)
            session.end_request(entry)

    threads = [threading.Thread(target=client, args=(i,)) for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not any(t.is_alive() for t in threads)
    deadline = time.time() + 20
    while time.time() < deadline and (ts._mcp_task_queue or ts._mcp_running):
        time.sleep(0.001)
    stop_pump.set()
    ran = {i: executed.count(i) for i in set(executed)}
    assert all(n == 1 for n in ran.values())
    for ident, task_id in posted.items():
        if task_id is None:
            assert ident not in ran, f"{ident} was cancelled before its post, then ran"
        elif task_id in took_off_queue:
            assert ident not in ran, f"{ident} was taken off the queue, then ran"
    assert not posted_after_cancel, f"queued after its cancellation: {posted_after_cancel[:3]}"
    assert not still_queued, f"a cancellation answered with its call still queued: {still_queued[:3]}"
    assert not session._in_flight
    with ts._mcp_lock:
        left = (list(ts._mcp_task_queue), set(ts._mcp_running), dict(ts._mcp_results),
                set(ts._cancelled_tasks), set(ts._orphaned_tasks),
                dict(ts._stoppers))
    assert not any(left), left


def test_the_session_table_holds_its_bound_and_never_ends_a_busy_session(monkeypatch):
    """Threads open sessions past a cap of three while others register a
    request, hold an event stream, look sessions up and end them. The table
    never grows past the cap, a session with a request in flight or a stream
    open is never ended to make room, and nothing is left held."""
    sessions = load_addon_module("mcp.sessions")
    listener_mod = load_addon_module("mcp.listener")
    protocol = load_addon_module("mcp.protocol")
    monkeypatch.setattr(sessions, "_MAX_SESSIONS", 3)
    sessions.clear_all_sessions()
    listener = listener_mod.Listener([])
    failures = []
    over_cap = []
    made = []
    lock = threading.Lock()

    def worker(index):
        rng = random.Random(index)
        for n in range(PER_THREAD):
            try:
                session = sessions.create_session("2025-11-25", listener)
            except protocol.ProtocolError as exc:
                if exc.http_status != 503:
                    failures.append(f"create refused with {exc.http_status}")
                continue
            with lock:
                made.append(session)
            with sessions._sessions_lock:
                if len(sessions._sessions) > 3:
                    over_cap.append(len(sessions._sessions))
            if rng.random() < 0.5:
                try:
                    entry = session.begin_request(n)
                except protocol.ProtocolError:
                    entry = None  # ended to make room before it registered
                if entry is not None:
                    time.sleep(0)
                    if session.evicted:
                        failures.append("a session with a request in flight was evicted")
                    session.end_request(entry)
            if rng.random() < 0.3 and session.open_stream():
                time.sleep(0)
                if session.evicted:
                    failures.append("a session with a stream open was evicted")
                session.close_stream()
            if rng.random() < 0.3:
                sessions.get_session(session.id)
            if rng.random() < 0.3:
                sessions.delete_session(session.id)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(THREADS)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(120)
    assert not any(t.is_alive() for t in threads)
    assert not failures, failures[:3]
    assert not over_cap, f"the table grew to {over_cap[:3]}"
    for session in made:
        assert not session._in_flight and not session._streams, "a session was left holding"
    sessions.clear_all_sessions()


def test_stop_keeps_the_add_ons_own_task(ts):
    own = ts.post_mcp_task("x", {}, local=True)
    asked = ts.post_mcp_task("x", {})
    ts.refuse_queued_tasks()
    assert [task["id"] for task in ts._mcp_task_queue] == [own]
    with pytest.raises(Exception) as refused:
        ts.try_get_mcp_result(asked)
    assert type(refused.value).__name__ == "ProtocolError"
    ts._mcp_task_queue.clear()


def test_a_dropped_task_keeps_the_work_it_started(ts):
    queued = ts.post_mcp_task("x", {})
    ts.drop_mcp_task(queued)
    assert not ts.mcp_task_pending(queued)
    running = ts.post_mcp_task("x", {})
    ts._take_next_task()
    stopped = []
    ts._hold_stopper(running, lambda: stopped.append(True))
    ts.drop_mcp_task(running)
    assert not stopped
    ts._finish_task(running, {"status": "success"})
    assert ts.try_get_mcp_result(running) == (False, None)
    assert not ts._orphaned_tasks and not ts._stoppers
