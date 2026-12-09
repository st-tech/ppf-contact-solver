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


class Subscription:
    def __init__(self, request_id):
        self.request_id = request_id
        self.ended = threading.Event()


_subscriptions: set = set()
_lock = threading.Lock()


def open_subscription(request_id, listener) -> Subscription:
    subscription = Subscription(request_id)
    with _lock:
        if listener.closed:
            raise stopped_error()
        _subscriptions.add(subscription)
    return subscription


def close_subscription(subscription: Subscription) -> None:
    with _lock:
        _subscriptions.discard(subscription)


def end_all_subscriptions() -> None:
    """Ask every open listen stream to close gracefully."""
    with _lock:
        subscriptions = list(_subscriptions)
    for subscription in subscriptions:
        subscription.ended.set()
