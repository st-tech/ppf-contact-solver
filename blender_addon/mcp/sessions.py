# License: GPL-3.0-or-later
"""Session store for the Streamable HTTP MCP transport.

Sessions exist only in the initialize era (2025-11-25 and 2025-06-18); a
2026-07-28 request is stateless and never names one. A session records the
protocol version its ``initialize`` negotiated, and the requests still in
flight on it by JSON-RPC id, so a ``notifications/cancelled`` naming one of
them reaches the call it cancels.

The server answers every JSON-RPC request synchronously over the POST
response, so there is no server-initiated push. Each session keeps a queue
used only to deliver a None sentinel from close(), which unblocks the GET
SSE stream's blocking get() so it can shut down promptly.
"""

import queue
import threading
import time
import uuid


class Session:
    def __init__(self, session_id: str, protocol_version: str):
        self.id = session_id
        self.protocol_version = protocol_version
        self.created_at = time.monotonic()
        self.event_queue: "queue.Queue" = queue.Queue()
        self.closed = False
        self._in_flight: dict = {}
        self._lock = threading.Lock()

    def close(self):
        if self.closed:
            return
        self.closed = True
        self.event_queue.put(None)

    def begin_request(self, request_id) -> threading.Event:
        """Register an in-flight request; the event is set if it is cancelled."""
        cancelled = threading.Event()
        with self._lock:
            self._in_flight[request_id] = cancelled
        return cancelled

    def end_request(self, request_id) -> None:
        with self._lock:
            self._in_flight.pop(request_id, None)

    def cancel_request(self, request_id) -> bool:
        """Signal the in-flight request *request_id*. False if none is in flight.

        A cancellation can always arrive after the response it was meant to
        stop, and one naming a request this session never saw is malformed;
        both are ignored rather than answered as errors.
        """
        with self._lock:
            cancelled = self._in_flight.get(request_id)
        if cancelled is None:
            return False
        cancelled.set()
        return True


_sessions: dict = {}
_sessions_lock = threading.Lock()


def create_session(protocol_version: str) -> Session:
    session_id = uuid.uuid4().hex
    session = Session(session_id, protocol_version)
    with _sessions_lock:
        _sessions[session_id] = session
    return session


def get_session(session_id: str):
    if not session_id:
        return None
    with _sessions_lock:
        return _sessions.get(session_id)


def delete_session(session_id: str) -> bool:
    with _sessions_lock:
        session = _sessions.pop(session_id, None)
    if session is None:
        return False
    session.close()
    return True


def clear_all_sessions() -> None:
    with _sessions_lock:
        sessions = list(_sessions.values())
        _sessions.clear()
    for session in sessions:
        session.close()
