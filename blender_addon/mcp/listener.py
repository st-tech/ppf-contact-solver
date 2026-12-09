# File: mcp/listener.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# One run of the MCP server, from Start to Stop.
#
# A connection accepted before Stop is served by a thread that Stop does not
# end: it may still be reading its request while the server closes. Everything
# such a thread registers (a task for the main thread, a session, a
# subscription stream) is therefore registered against the Listener it was
# accepted by, and refused once that Listener is closed. Each registry checks
# `closed` under its own lock, and Stop sets `closed` BEFORE it drains any
# registry, so a registration either sees the flag or is seen by the drain.
# Nothing of a stopped server can be left behind to run, to wait for an answer
# that never comes, or to stay open.
#

from __future__ import annotations

from .protocol import INTERNAL_ERROR, ProtocolError

STOPPED_MESSAGE = "The MCP server was stopped, so this request was not carried out"


class Listener:
    def __init__(self, tools: list):
        # The tool descriptors this run advertises. Taken once, on the thread
        # that starts the server (Blender's main thread): describing a tool
        # reads Blender's property definitions, which a request thread must
        # not do, least of all while the add-on is being unregistered.
        self.tools = tools
        self.closed = False


def stopped_error() -> ProtocolError:
    return ProtocolError(INTERNAL_ERROR, STOPPED_MESSAGE, http_status=503)
