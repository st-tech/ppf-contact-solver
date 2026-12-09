# License: GPL-3.0-or-later
"""Session store for the Streamable HTTP MCP transport.

Sessions exist only in the initialize era (2025-11-25 and 2025-06-18); a
2026-07-28 request is stateless and never names one. A session records the
protocol version its ``initialize`` negotiated, and the requests still in
flight on it by JSON-RPC id, so a ``notifications/cancelled`` naming one of
them reaches the call it cancels. A request whose client dropped the
connection before the answer stays among them while its call is queued or
running, since a drop is no cancellation and the notification may still come.
Once the call has ended there is nothing left to cancel, and the next request
on the session releases the entry and its id.

The server answers every JSON-RPC request synchronously over the POST
response, so there is no server-initiated push. A GET event stream only waits
for the session to end; ``close()`` sets an event, which wakes every stream
the session has, however many its client opened.
"""

import threading
import time
import uuid

from .listener import stopped_error
from .protocol import INVALID_REQUEST, ProtocolError
from .task_system import cancel_mcp_task, mcp_task_pending


class Session:
    def __init__(self, session_id: str, protocol_version: str):
        self.id = session_id
        self.protocol_version = protocol_version
        self.created_at = time.monotonic()
        self.ended = threading.Event()
        self._in_flight: dict = {}
        self._lock = threading.Lock()

    def close(self):
        self.ended.set()

    def begin_request(self, request_id) -> "InFlight":
        """Register an in-flight request, before any of its work is queued.

        Refused while another request with the same id is in flight on this
        session, which the revisions forbid: a cancellation could name only
        one of the two.
        """
        with self._lock:
            self._release_ended()
            if request_id in self._in_flight:
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"A request with id {request_id!r} is already in flight "
                    "on this session",
                )
            entry = InFlight(request_id)
            self._in_flight[request_id] = entry
        return entry

    def post_task(self, entry: "InFlight", post):
        """Queue the task of *entry* by calling *post*, unless it was
        cancelled meanwhile. Returns the task id, or None."""
        with self._lock:
            if entry.cancelled.is_set():
                return None
            entry.task_id = post()
            return entry.task_id

    def end_request(self, entry: "InFlight") -> None:
        with self._lock:
            if self._in_flight.get(entry.request_id) is entry:
                del self._in_flight[entry.request_id]

    def drop_request(self, entry: "InFlight") -> None:
        """Say that no thread is left serving *entry*: its client is gone."""
        with self._lock:
            entry.dropped = True

    def _release_ended(self) -> None:
        """Forget the dropped requests whose call has ended. The caller holds
        ``_lock``. No other thread ever ends them."""
        for request_id, entry in list(self._in_flight.items()):
            if entry.dropped and not mcp_task_pending(entry.task_id):
                del self._in_flight[request_id]

    def cancel_request(self, request_id) -> bool:
        """Cancel the in-flight request *request_id*. False if none is in flight.

        Its queued task is dropped here, before the notification is answered,
        so a call that had not started when the client was told never starts.
        A cancellation can always arrive after the response it was meant to
        stop, and one naming a request this session never saw is malformed;
        both are ignored rather than answered as errors.
        """
        with self._lock:
            entry = self._in_flight.get(request_id)
            if entry is None:
                return False
            entry.cancelled.set()
            if entry.task_id is not None:
                cancel_mcp_task(entry.task_id)
        return True


class InFlight:
    def __init__(self, request_id):
        self.request_id = request_id
        self.cancelled = threading.Event()
        self.task_id = None
        self.dropped = False


_sessions: dict = {}
_sessions_lock = threading.Lock()


def create_session(protocol_version: str, listener) -> Session:
    session_id = uuid.uuid4().hex
    session = Session(session_id, protocol_version)
    with _sessions_lock:
        if listener.closed:
            raise stopped_error()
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
