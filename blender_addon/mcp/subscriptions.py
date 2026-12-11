# File: mcp/subscriptions.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The open `subscriptions/listen` streams of the 2026-07-28 era.
#
# A listen stream is one long-lived POST response. Its state belongs to that
# request alone, so nothing here outlives the connection: an entry exists only
# while the handler thread serving the stream is alive. What the registry adds
# is a way for the server to END every stream on purpose, which is what lets a
# shutdown answer each one with the graceful `subscriptions/listen` result the
# revision asks for, instead of dropping the connection, which a client reads
# as a failure to reconnect from.
#
# This server emits no change notifications (its tool, prompt and resource
# lists are fixed, and no resource update is watched), so an open stream
# carries only its acknowledgment and keep-alive comments until one side ends
# it.

import threading

from .listener import stopped_error
from .protocol import INTERNAL_ERROR, ProtocolError


# The most event streams open at once: listen streams and the GET streams of
# legacy sessions together. Each holds a connection and a request thread for
# as long as its client keeps it, a few hundred kilobytes of memory, and a
# client can open thousands in a second; past the cap a new one is refused.
# It is well under the connection cap (http_handler._MAX_CONNECTIONS), so
# streams alone never take every request thread.
_MAX_STREAMS = 64


def too_many_streams_error() -> ProtocolError:
    return ProtocolError(
        INTERNAL_ERROR,
        f"Too many open event streams ({_MAX_STREAMS}): close a "
        "subscriptions/listen or session GET stream before opening another",
        http_status=503,
    )


class Subscription:
    def __init__(self, request_id):
        self.request_id = request_id
        self.ended = threading.Event()


_subscriptions: set = set()
_lock = threading.Lock()
# Open streams of both kinds; each holds one until it closes.
_open_streams = 0


def _take_slot() -> None:
    """Take one of the ``_MAX_STREAMS`` places, or refuse. Holds ``_lock``."""
    global _open_streams
    if _open_streams >= _MAX_STREAMS:
        raise too_many_streams_error()
    _open_streams += 1


def open_stream_slot() -> None:
    """The place of a session's GET stream, given back by close_stream_slot."""
    with _lock:
        _take_slot()


def close_stream_slot() -> None:
    global _open_streams
    with _lock:
        _open_streams -= 1


def open_subscription(request_id, listener) -> Subscription:
    subscription = Subscription(request_id)
    with _lock:
        if listener.closed:
            raise stopped_error()
        _take_slot()
        _subscriptions.add(subscription)
    return subscription


def close_subscription(subscription: Subscription) -> None:
    global _open_streams
    with _lock:
        if subscription in _subscriptions:
            _subscriptions.discard(subscription)
            _open_streams -= 1


def end_all_subscriptions() -> None:
    """Ask every open listen stream to close gracefully."""
    with _lock:
        subscriptions = list(_subscriptions)
    for subscription in subscriptions:
        subscription.ended.set()
