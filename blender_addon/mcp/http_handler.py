# License: GPL-3.0-or-later
"""HTTP handler implementing the MCP Streamable HTTP transport.

Spec: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports

The server answers two protocol eras on one endpoint, and a request selects
its era by its own shape (``protocol.era_of_request``):

- **2026-07-28, stateless.** Each request is a standalone ``POST /mcp``
  carrying its protocol version, client capabilities and client identity in
  ``params._meta``, mirrored into the ``MCP-Protocol-Version``, ``Mcp-Method``
  and ``Mcp-Name`` headers. There is no handshake and no session. ``GET`` and
  ``DELETE`` are answered ``405``. ``subscriptions/listen`` opens the one
  long-lived stream this revision has, and closing a response stream cancels
  its request.

- **2025-11-25 or 2025-06-18, session-bound.** The client opens with
  ``initialize``, which negotiates one of the two and mints an
  ``Mcp-Session-Id`` echoed on every later request. ``GET`` opens a keep-alive
  event stream for that session and ``DELETE`` ends it; a request naming an
  ended session is answered ``404``. The server never pushes events, so the
  stream carries only keep-alive comments. ``ping`` is answered, and
  ``notifications/cancelled`` is what cancels a request, since a dropped
  connection does not in this era.

``server/discover`` is answered in both eras and needs no session, because a
client calls it precisely when it does not yet know what the server speaks.

Every failure leaves through ``ProtocolError``, which carries the JSON-RPC
code out to one place that maps it to an HTTP status for the request's era.
No failure is returned as a successful result.
"""

import io
import json
import re
import selectors
import socket
import sys
import threading
import time

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from ..core.compat.api import current_tool
from . import prompts as prompt_registry
from .integration import get_integrated_handlers
from .listener import STOPPED_MESSAGE, stopped_error
from .rna_bindings import decimal_floats
from .protocol import (
    ERA_LEGACY,
    ERA_MODERN,
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    LATEST_PROTOCOL_VERSION,
    LEGACY_PROTOCOL_VERSION,
    LEGACY_PROTOCOL_VERSIONS,
    META_SUBSCRIPTION_ID,
    METHOD_NOT_FOUND,
    PARSE_ERROR,
    SUPPORTED_PROTOCOL_VERSIONS,
    ProtocolError,
    cacheable,
    complete,
    era_of_request,
    header_list_members,
    http_status_for_error,
    is_loopback_authority,
    is_loopback_origin,
    is_request_id,
    malformed_header_section,
    negotiate_legacy_version,
    normalize_header_fields,
    parse_message,
    refuse_unencodable_text,
    reject_unknown_cursor,
    repeated_header_error,
    request_meta,
    resource_not_found,
    rpc_error,
    rpc_result,
    server_info,
    validate_content_type,
    validate_envelope,
    validate_initialize_params,
    validate_input_response_params,
    validate_legacy_version_header,
    validate_listen_filter,
    validate_meta_object,
    validate_modern_meta,
    validate_progress_token,
    validate_request_headers,
)
from .sessions import (
    create_session,
    delete_session,
    get_session,
    unknown_session_error,
)
from .subscriptions import (
    close_stream_slot,
    close_subscription,
    open_stream_slot,
    open_subscription,
)
from .task_system import (
    cancel_mcp_task,
    orphan_mcp_task,
    post_mcp_task,
    preparing_step,
    try_get_mcp_result,
)

# Kept as module attributes because the add-on's own tooling reads them.
PROTOCOL_VERSION = LATEST_PROTOCOL_VERSION
SERVER_NAME = server_info()["name"]
SERVER_VERSION = server_info()["version"]

_MAX_POST_BYTES = 10 * 1024 * 1024

# What the framing around a body may take, apart from the body itself: one
# chunk-size line (its extension included), the whole trailer section, and all
# the framing lines of one request. Without them a client could keep a request
# thread reading framing, of any length, for the whole read deadline.
_MAX_CHUNK_LINE_BYTES = 4096
_MAX_TRAILER_BYTES = 8192
_MAX_CHUNK_FRAMING_BYTES = 1024 * 1024

# The header section of one request (every field line, together).
_MAX_HEADER_BYTES = 65_536

# The most connections served at once. Each one holds a request thread, a few
# hundred kilobytes, for as long as it lasts: up to _REQUEST_READ_SECONDS for
# a client that sends nothing, a tool call's whole run, a stream's whole life.
# The event streams, which last as long as their clients keep them, are capped
# well below this (subscriptions._MAX_STREAMS), so calls always have threads.
_MAX_CONNECTIONS = 256

# How long a client may take to send one whole request, and how long one write
# to it may block. Each bounds only the client's side of the socket, so a call
# that runs for minutes and a stream that stays open for hours are not touched,
# while a client that stalls cannot hold a request thread for good.
_REQUEST_READ_SECONDS = 60.0
# The request line and header section have a shorter bound of their own: a
# real client sends them in one packet, while a client that connects and sends
# nothing (or a byte a second) holds one of the _MAX_CONNECTIONS slots, and 300
# of them held every slot, so a status call waited a whole read deadline. Once
# the header section is in, the body has the rest of _REQUEST_READ_SECONDS.
_HEADER_READ_SECONDS = 5.0
_WRITE_SECONDS = 60.0
_SSE_KEEPALIVE_SECONDS = 15.0
# How often an open event stream looks for its client having left.
_STREAM_CHECK_SECONDS = 1.0

# A tool call that finishes inside this window is answered with a single JSON
# object, which is the simplest thing for a client to consume. A slower one is
# answered on an event stream instead, so the client sees it is still running
# rather than being told it failed.
_TOOL_CALL_INLINE_SECONDS = 1.0
_TOOL_CALL_PROGRESS_SECONDS = 2.0

# An absolute ceiling on one tool call. This is a bound, not a heuristic: a
# handler that never returns has to surface as an error the caller can read,
# not as a stream that stays open forever.
_TOOL_CALL_MAX_SECONDS = 900.0

# The single endpoint path. A request to any other path is not this server's.
_ENDPOINT_PATH = "/mcp"

# Caching hints. The tool and prompt lists are fixed for the life of the
# add-on process, so they tolerate a long freshness window; the resource list
# and every resource body are read off disk or out of the live scene, so they
# get a short one. Everything that reflects this Blender session is "private":
# only the documentation bundle is identical for every caller.
_TTL_TOOLS_MS = 600_000
_TTL_PROMPTS_MS = 600_000
_TTL_RESOURCE_LIST_MS = 30_000
_TTL_SCENE_MS = 0
_TTL_TEMPLATES_MS = 3_600_000
_TTL_DISCOVER_MS = 3_600_000

_SCENE_RESOURCE_URI = "blender://scene/current"

_CAPABILITIES = {
    "tools": {"listChanged": False},
    "resources": {"subscribe": False, "listChanged": False},
    "prompts": {"listChanged": False},
}

_INSTRUCTIONS = (
    "Drives ZOZO's Contact Solver add-on inside a running Blender. Each "
    "tool's description and input schema state what it needs and what it "
    "refuses; read them before calling it. Scene construction has a required "
    "order: connect, group, assign objects, constrain, set parameters, "
    "build, solve, fetch. A whole setup can also be written as a node graph "
    "in one call: see list_node_types."
)


# RFC 9110 12.4.2: a weight is 0 to 1 with at most three decimals.
_QVALUE = re.compile(r"0(\.[0-9]{0,3})?|1(\.0{0,3})?")

# RFC 9112 7.1: a chunk size is one or more hexadecimal digits.
_CHUNK_SIZE = re.compile(rb"[0-9A-Fa-f]+")


def _quality(accept: str, media_type: str, *, exact: bool = False) -> float | None:
    """The weight an Accept header gives *media_type*, or None if no range in
    it names that type.

    The most specific range that matches decides (RFC 9110 12.5.1), so
    ``application/json;q=0, */*`` refuses JSON, and a weight of 0 means "not
    acceptable". Types are compared whole, so ``application/json-seq`` is not
    ``application/json``. With *exact*, only a range naming the type itself
    counts. A range whose weight is not a number is not read as consent.
    """
    kind = media_type.split("/", 1)[0]
    best: tuple[int, float] | None = None
    for token in accept.split(","):
        name, *params = (part.strip() for part in token.split(";"))
        name = name.lower()
        rank = {media_type: 2, f"{kind}/*": 1, "*/*": 0}.get(name)
        if rank is None or (exact and rank != 2):
            continue
        weight = 1.0
        for param in params:
            key, _, value = param.partition("=")
            if key.strip().lower() == "q":
                value = value.strip()
                weight = float(value) if _QVALUE.fullmatch(value) else 0.0
        if best is None or rank > best[0] or (rank == best[0] and weight > best[1]):
            best = (rank, weight)
    return None if best is None else best[1]


def _accepts_json(accept: str) -> bool:
    """Return True when an Accept header permits a JSON response.

    An absent Accept accepts anything; otherwise see ``_quality``.
    """
    if not accept.strip():
        return True
    return (_quality(accept, "application/json") or 0.0) > 0.0


def _accepts_sse(accept: str) -> bool:
    """Whether the client named ``text/event-stream`` as acceptable.

    Only a range naming it counts, not ``*/*``: a client that never said it
    reads event streams is answered with JSON, waiting out a slow call.
    """
    return (_quality(accept, "text/event-stream", exact=True) or 0.0) > 0.0


def _accepts_event_stream(accept: str) -> bool:
    """Whether a GET's Accept admits the event stream, its only answer.

    Unlike a POST, where ``*/*`` cannot choose between JSON and a stream, a
    GET has one representation, so any range covering it counts, and an
    absent Accept admits everything (RFC 9110 12.5.1).
    """
    if not accept.strip():
        return True
    return (_quality(accept, "text/event-stream") or 0.0) > 0.0


def host_field_problem(version: str, target: str, hosts: list[str]) -> str | None:
    """Why an HTTP/1.1 request's Host field is unusable, or None when it is fine.

    RFC 9112 3.2: a server MUST answer 400 to an HTTP/1.1 request that has no
    Host field. A request-target in absolute form names its authority itself
    and the server ignores Host, so an empty one is then harmless; in the
    usual origin form an empty Host names no host at all. A repeated Host is
    refused later, with the other repeated fields. An HTTP/1.0 request may
    leave Host out (a browser never does, which is what the Host check is for).
    """
    if version < "HTTP/1.1":
        return None
    if not hosts:
        return "Missing Host header: an HTTP/1.1 request carries one (RFC 9112 3.2)"
    if target.startswith("/") and any(not host.strip() for host in hosts):
        return "Empty Host header: it names the host the request is for (RFC 9112 3.2)"
    return None


def _is_local_host(host: str) -> bool:
    if not host:
        # HTTP/1.0 permits omitting Host, and only a non-browser client does;
        # a browser always sends it, which is what the check is for.
        return True
    return is_loopback_authority(host)


class _ClientGoneError(Exception):
    """The client closed the connection, which cancels its request."""


class _RequestReader(io.RawIOBase):
    """The receiving side of one connection, all of it under one deadline.

    One deadline for the request, not one per read: a client that sends a byte
    now and then would otherwise never run out. Between reads the socket holds
    the bound of a write.
    """

    def __init__(self, connection, seconds: float, header_seconds: float):
        super().__init__()
        self._connection = connection
        now = time.monotonic()
        self._body_deadline = now + seconds
        self._deadline = now + min(header_seconds, seconds)
        # While set, the bytes the reader may still take for the header
        # section; spent, it reads as the end of the stream and says so.
        self.header_room: int | None = None
        self.header_room_spent = False

    def readable(self) -> bool:
        return True

    def headers_received(self) -> None:
        """The header section is in: the body may take the rest of the time."""
        self._deadline = self._body_deadline

    def readinto(self, buffer) -> int:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request was not received in time")
        if self.header_room is not None:
            if self.header_room <= 0:
                self.header_room_spent = True
                return 0
            if len(buffer) > self.header_room:
                buffer = memoryview(buffer)[: self.header_room]
        self._connection.settimeout(left)
        try:
            count = self._connection.recv_into(buffer)
        finally:
            self._connection.settimeout(_WRITE_SECONDS)
        if self.header_room is not None:
            self.header_room -= count
        return count


def reuse_address_allowed(platform: str | None = None) -> bool:
    """Whether the listening socket may set SO_REUSEADDR before it binds."""
    return (platform or sys.platform) != "win32"


class MCPHTTPServer(ThreadingHTTPServer):
    """The listening socket of one run of the MCP server.

    *listener* is that run: every request thread registers what it opens
    against it, so Stop leaves nothing behind (see ``mcp.listener``).
    """

    #: Connections the kernel holds for the accept loop. The default of 5 made
    #: the seventh client of a burst wait out a SYN retry (one second, then
    #: three more, then seven) and a few hundred never get in; clients that
    #: share one server are many (agents, streams, stalled ones).
    request_queue_size = 256

    def __init__(self, address, listener, peer=None):
        """*peer* is the server on the other loopback family of the same run:
        the two share one connection count, so the cap bounds the run, not
        each socket."""
        self.listener = listener
        if peer is None:
            self._count = [0]
            self._slot_freed = threading.Condition()
        else:
            self._count = peer._count
            self._slot_freed = peer._slot_freed
        self._closing = False
        super().__init__(address, MCPRequestHandler)

    @property
    def _connections(self) -> int:
        return self._count[0]

    @_connections.setter
    def _connections(self, value: int) -> None:
        self._count[0] = value

    def process_request(self, request, client_address):
        """Serve the accepted connection on a thread of its own, once fewer
        than ``_MAX_CONNECTIONS`` are being served.

        Each connection holds a thread for as long as it lasts, and a client
        can open them faster than any of them ends: unbounded, a few thousand
        took gigabytes and every thread the process could make. At the cap the
        accept loop waits here for one to end, and new clients wait in the
        listen queue meanwhile, as they would behind a busy server, rather
        than being dropped.
        """
        with self._slot_freed:
            while self._connections >= _MAX_CONNECTIONS and not self._closing:
                self._slot_freed.wait()
            if self._closing:
                self.shutdown_request(request)
                return
            self._connections += 1
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._connection_ended()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._connection_ended()

    def _connection_ended(self) -> None:
        with self._slot_freed:
            self._connections -= 1
            self._slot_freed.notify()

    def _close_slots(self) -> None:
        """Let an accept loop waiting for a free slot go: the server closes."""
        with self._slot_freed:
            self._closing = True
            self._slot_freed.notify_all()

    def shutdown(self):
        self._close_slots()
        super().shutdown()

    def server_close(self):
        self._close_slots()
        super().server_close()

    def server_bind(self):
        # SO_REUSEADDR lets a second process bind and listen on a port that
        # is already listening on Windows (it only skips TIME_WAIT elsewhere),
        # so a stale or foreign listener would share the port and take some
        # of the client's connections. Stop then Start rebinds without it:
        # Windows holds no TIME_WAIT against a listener.
        self.allow_reuse_address = reuse_address_allowed()
        super().server_bind()


class MCPHTTPServer6(MCPHTTPServer):
    """The same server on the IPv6 loopback (``::1``), for a client that
    resolves ``localhost`` to ``::1`` first.

    It answers with the same handler, Host and Origin checks as the IPv4
    socket and shares its run's listener. It takes IPv6 only
    (``IPV6_V6ONLY``): the IPv4 side is the other socket, so neither can
    answer for the other.
    """

    address_family = socket.AF_INET6

    def server_bind(self):
        self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
        super().server_bind()


class MCPRequestHandler(BaseHTTPRequestHandler):
    """Request handler for the MCP Streamable HTTP transport."""

    # Set once the response line and headers have gone out as an event stream.
    # After that point the socket carries SSE framing, so a failure has to be
    # written as an event; a second status line would be spliced into the body
    # of the stream the client is already reading.
    _stream_committed = False

    # The protocol era of the request being answered, once it is known. A
    # failure before that (an unparseable body) is answered as a transport
    # failure; after it, the era decides the HTTP status of a JSON-RPC error.
    _era = None

    # Whether the whole request body has been read off the socket.
    _body_read = False

    # The single-valued headers the request repeats.
    _repeated_headers: tuple = ()

    def setup(self):
        super().setup()
        self.connection.settimeout(_WRITE_SECONDS)
        self.rfile.close()
        self._reader = _RequestReader(
            self.connection, _REQUEST_READ_SECONDS, _HEADER_READ_SECONDS
        )
        self.rfile = io.BufferedReader(self._reader)

    def log_message(self, format, *args):
        return

    def parse_request(self):
        """Parse the request, and read its header fields as HTTP defines them."""
        # The header section may take this much, beyond what the request line
        # already read ahead. The base class bounds each line and the number
        # of fields, not their total, which left 100 lines of 64 KiB.
        self._reader.header_room = _MAX_HEADER_BYTES
        self._reader.header_room_spent = False
        try:
            parsed = super().parse_request()
        finally:
            self._reader.header_room = None
            self._reader.headers_received()
        if self._reader.header_room_spent:
            self.send_error(
                HTTPStatus.REQUEST_HEADER_FIELDS_TOO_LARGE,
                f"The header section is over {_MAX_HEADER_BYTES} bytes",
            )
            return False
        if not parsed:
            return False
        if self.request_version == "HTTP/0.9":
            # A request line without a version: its answer would carry no
            # status line or headers, so no refusal could be told from a
            # result. Only HTTP/1.x is served.
            self.send_error(
                HTTPStatus.HTTP_VERSION_NOT_SUPPORTED,
                "HTTP/0.9 is not served: send an HTTP/1.1 request",
            )
            return False
        problem = malformed_header_section(self.headers)
        if problem is not None:
            self.send_error(HTTPStatus.BAD_REQUEST, problem)
            return False
        fields, repeated = normalize_header_fields(list(self.headers.items()))
        for name in list(self.headers.keys()):
            del self.headers[name]
        for name, value in fields:
            self.headers[name] = value
        self._repeated_headers = tuple(repeated)
        problem = host_field_problem(
            self.request_version, self.path, self.headers.get_all("Host", [])
        )
        if problem is not None:
            self.send_error(HTTPStatus.BAD_REQUEST, problem)
            return False
        return True

    def handle_one_request(self):
        # A client may leave at any moment, so any write can fail, the write
        # of an error reply included. There is then nobody to answer and
        # nothing to report: left to the server, each one prints a traceback.
        try:
            super().handle_one_request()
            if getattr(self, "command", None) == "POST" and not self._body_read:
                self._discard_unread_body()
        except ConnectionError:
            self.close_connection = True

    def _discard_unread_body(self) -> None:
        """Take what the client is still sending after it has been refused.

        Closing a socket that holds unread bytes resets the connection, and a
        client in the middle of sending a large body then sees the reset and
        never the refusal. So the response is ended first, and the rest is
        read and dropped until the client stops, within the time one request
        may take to arrive.
        """
        self.close_connection = True
        try:
            self.wfile.flush()
            self.connection.shutdown(socket.SHUT_WR)
            while self.rfile.read1(65_536):
                pass
        except OSError:
            # The deadline of the request, or a client that has left.
            return

    def _server_info(self):
        return server_info()

    def _cors_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header(
            "Access-Control-Allow-Headers",
            "Content-Type, Accept, MCP-Protocol-Version, Mcp-Method, Mcp-Name, "
            "Mcp-Session-Id",
        )
        self.send_header("Access-Control-Expose-Headers", "Mcp-Session-Id")

    def _send_json(self, data, *, status=200, session_id=None):
        body = json.dumps(data, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if session_id:
            self.send_header("Mcp-Session-Id", session_id)
        self._cors_headers()
        self.end_headers()
        self.wfile.write(body)

    def _send_status(self, status, message="", *, allow=None, code=INVALID_REQUEST):
        """Answer with *status* and no result.

        A success (202, 204) has no body. A refusal carries the body the
        transport gives a request it will not serve, a JSON-RPC error with no
        id (*code*, *message*), so that every refusal this server sends reads
        the same way whichever step refused it.
        """
        body = b""
        if status >= 400:
            text = message or HTTPStatus(status).phrase
            body = json.dumps(rpc_error(None, code, text)).encode("utf-8")
        self.send_response(status)
        if body:
            self.send_header("Content-Type", "application/json")
        if status != 204:
            # RFC 9110 8.6: a 204 carries no Content-Length. A 202 is no such
            # response and states its empty body.
            self.send_header("Content-Length", str(len(body)))
        if allow:
            self.send_header("Allow", allow)
        self._cors_headers()
        self.end_headers()
        # A HEAD response carries the headers of the answer and never its
        # body (RFC 9110 9.3.2).
        if body and self.command != "HEAD":
            self.wfile.write(body)

    def send_error(self, code, message=None, explain=None):
        """The base class's own refusals, in the transport's body.

        The base class answers a request it cannot parse (a malformed request
        line or header section, one too long, too many fields, an unknown
        verb) with an HTML page. Those go out as every other refusal does:
        the status, and a JSON-RPC error with no id. The connection then
        closes, since what follows the refused request cannot be framed.
        """
        if self.request_version == "HTTP/0.9":
            # The base class has not read a version yet (the request line
            # itself was refused), and an HTTP/0.9 answer has no status line.
            self.request_version = "HTTP/1.0"
        self.close_connection = True
        # Every caller (the base class and parse_request) names a standard
        # status, which the table holds.
        reason, detail = self.responses[code]
        body = json.dumps(
            rpc_error(None, INVALID_REQUEST, message or detail or reason)
        ).encode("utf-8")
        self.send_response(code)
        self.send_header("Connection", "close")
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self._cors_headers()
        self.end_headers()
        # parse_request sets command (None until the request line is read).
        if self.command != "HEAD":
            self.wfile.write(body)

    def _send_rpc_error(self, request_id, exc: ProtocolError):
        """Answer with the JSON-RPC error and the HTTP status it requires.

        Once a response stream is open there is no status left to send, so the
        error goes out as an event on that stream instead.
        """
        payload = rpc_error(request_id, exc.code, exc.message, exc.data)
        if self._stream_committed:
            self._write_event(payload)
            return
        self._send_json(
            payload,
            status=http_status_for_error(
                exc.code, self._era, override=exc.http_status
            ),
        )

    def _reject_headers(self) -> bool:
        """Refuse a request for its headers alone, before any of it is read.

        That is one from a page not served from loopback or via a foreign
        Host (403), or one that repeats a single-valued header (400).

        Both headers are checked because a DNS-rebinding page resolves its own
        name to 127.0.0.1: the browser then names that domain in Host on every
        request, and in Origin on every request but a same-origin GET. The
        answer is 403 with a JSON-RPC error that has no id, which is the body
        the transport allows for a refused Origin.
        """
        # Every line of each: one foreign value among them is enough. A
        # request target in absolute form (`POST http://name/mcp`) names the
        # authority in place of Host (RFC 9112 3.2.2), so it is held to the
        # same rule.
        authority = urlparse(self.path).netloc
        refused = next(
            (
                f"{name} not allowed: {value}"
                for name, allowed, values in (
                    # Asked of each Origin line present: a non-browser client
                    # sends none, and an empty one is not an origin.
                    ("Origin", is_loopback_origin, self.headers.get_all("Origin", [])),
                    ("Host", _is_local_host, self.headers.get_all("Host", [])),
                    ("Request target", _is_local_host, [authority] if authority else []),
                )
                for value in values
                if not allowed(value)
            ),
            None,
        )
        if refused is not None:
            self._send_json(rpc_error(None, INVALID_REQUEST, refused), status=403)
            return True
        if self._repeated_headers:
            self._send_rpc_error(
                None, repeated_header_error(list(self._repeated_headers))
            )
            return True
        return False

    def _reject_stopped(self) -> bool:
        """Answer 503 for a request a stopped run of the server accepted.

        Stop does not end a connection it accepted: the request on it may
        still be arriving, and its thread then reads it after Stop, or after
        Start has opened the next run on the same port. Served, that request
        was answered by a server the user had stopped, with what that run
        knew (its tool list, the add-on code it was loaded from), and a GET or
        DELETE acted on a session of the next run.
        """
        if not self.server.listener.closed:
            return False
        self._send_status(503, STOPPED_MESSAGE, code=stopped_error().code)
        return True

    def _reject_non_mcp_path(self) -> bool:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path != _ENDPOINT_PATH:
            self._send_status(404)
            return True
        return False

    def _headers_dict(self) -> dict:
        return dict(self.headers.items())

    # ------------------------------------------------------------ verbs

    def do_OPTIONS(self):
        # ``OPTIONS *`` asks about the server as a whole (RFC 9110 9.3.7); any
        # other target is this endpoint's or not served, as for every verb.
        if (self._reject_headers()
                or (self.path != "*" and self._reject_non_mcp_path())
                or self._reject_stopped()):
            return
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def _method_not_allowed(self):
        """Every verb the transport does not define is answered 405 with Allow.

        The base class answers 501 with an HTML page, which is the answer for
        a verb the server does not know at all, not for HEAD or PUT on a known
        endpoint.
        """
        if (self._reject_headers() or self._reject_non_mcp_path()
                or self._reject_stopped()):
            return
        self._send_status(
            405,
            "Method Not Allowed: this endpoint accepts POST.",
            allow="POST, OPTIONS",
        )

    do_HEAD = do_PUT = do_PATCH = do_TRACE = _method_not_allowed

    def do_GET(self):
        """Legacy session event stream, or 405.

        The 2026-07-28 transport has no GET endpoint. A GET is served only
        when it names a live legacy session, which a stateless client never
        has.
        """
        if (self._reject_headers() or self._reject_non_mcp_path()
                or self._reject_stopped()):
            return

        session_id = self.headers.get("Mcp-Session-Id", "")
        if session_id and self._reject_unserved_version():
            return
        session = get_session(session_id)
        if session is not None and not session.open_stream():
            # Evicted between the lookup and here: as good as unknown.
            session = None
        if session is None and session_id:
            # The id names a session that has ended, which its revision
            # answers 404 so the client knows to initialize again.
            self._send_status(404, "Session not found: initialize a new session")
            return
        if session is None:
            self._send_status(
                405,
                "Method Not Allowed: this endpoint accepts POST. A GET event "
                "stream exists only for a session opened with the "
                f"{LEGACY_PROTOCOL_VERSION} initialize handshake.",
                allow="POST, OPTIONS",
            )
            return

        try:
            if not _accepts_event_stream(self.headers.get("Accept", "")):
                # The stream exists; the client said it cannot read one. 405
                # would tell it there is no stream for this session, which
                # is what the revisions give 405 to mean, so this is 406
                # (RFC 9110 15.5.7), as a POST refusing JSON is.
                self._send_status(
                    406, "Accept must include text/event-stream: a GET is "
                    "answered with the session's event stream",
                )
                return
            try:
                open_stream_slot()
            except ProtocolError as exc:
                self._send_status(503, exc.message, code=exc.code)
                return
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache, no-transform")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self._cors_headers()
                self.end_headers()

                # The server never pushes events, so this stream carries only
                # keep-alive comments, and ends as soon as its session does.
                self._hold_stream(session.ended)
            finally:
                close_stream_slot()
        finally:
            session.close_stream()

    def do_DELETE(self):
        """End a legacy session, or 405."""
        if (self._reject_headers() or self._reject_non_mcp_path()
                or self._reject_stopped()):
            return
        session_id = self.headers.get("Mcp-Session-Id", "")
        if session_id and self._reject_unserved_version():
            return
        if session_id and delete_session(session_id):
            self._send_status(204)
            return
        if session_id:
            self._send_status(404, "Session not found: it has already ended")
            return
        self._send_status(
            405,
            "Method Not Allowed: this endpoint accepts POST. Session "
            "termination applies only to a session opened with the "
            f"{LEGACY_PROTOCOL_VERSION} initialize handshake.",
            allow="POST, OPTIONS",
        )

    def _reject_unserved_version(self) -> bool:
        """Answer 400 for a session request naming a version no session speaks."""
        try:
            validate_legacy_version_header(self._headers_dict())
        except ProtocolError as exc:
            self._send_json(
                rpc_error(None, exc.code, exc.message, exc.data), status=400
            )
            return True
        return False

    def _answer_expectation(self) -> bool:
        """Honor ``Expect: 100-continue``, and refuse any other expectation.

        A client that sends the header waits for the interim answer before it
        sends the body; without one it waits out its own timer. Returns False
        when the request was refused.
        """
        expect = self.headers.get("Expect")
        if expect is None:
            return True
        # Every member of the field, empty elements ignored: two lines naming
        # 100-continue are one expectation.
        if set(header_list_members(expect)) != {"100-continue"}:
            self._send_status(417, f"Expectation not supported: {expect}")
            return False
        try:
            # A body this server would refuse from its headers alone is not
            # invited: the client, waiting for the interim answer, would send
            # all of it (up to the whole of a refused length) for nothing.
            self._body_framing()
        except ProtocolError as exc:
            self._send_rpc_error(None, exc)
            return False
        if self.request_version >= "HTTP/1.1":
            # Only an HTTP/1.1 client can have an interim response.
            self.send_response_only(100)
            self.end_headers()
        return True

    def _body_framing(self) -> int | None:
        """How the request's body is framed: its length, or None for chunked.

        Everything here is decided by the header section alone, so a request
        that cannot be read is refused before a single body byte is asked for
        (and before an ``Expect: 100-continue`` is answered with the interim
        response that invites the body).
        """
        transfer = header_list_members(self.headers.get("Transfer-Encoding"))
        encoding = ", ".join(transfer)
        length_text = self.headers.get("Content-Length")
        # Each member of the field (empty elements ignored, as the joined
        # lines of one field can leave them): all of them must be identity.
        coding = ", ".join(
            member for member in header_list_members(
                self.headers.get("Content-Encoding"))
            if member != "identity"
        )
        if coding:
            raise ProtocolError(
                INVALID_REQUEST,
                f"Content-Encoding {coding!r} is not supported: send the "
                "body uncompressed",
                http_status=415,
            )
        if encoding:
            # A request with both framings is the shape request smuggling
            # uses, and one with a coding this server cannot undo would be
            # read as if it were plain.
            if length_text is not None:
                raise ProtocolError(
                    INVALID_REQUEST,
                    "A request carries Content-Length or Transfer-Encoding, not both",
                )
            if encoding != "chunked":
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"Transfer-Encoding {encoding!r} is not supported: "
                    "only chunked is",
                    http_status=501,
                )
            return None
        length_text = "0" if length_text is None else length_text.strip()
        # int() also takes a sign, spaces and underscores.
        if not (length_text.isascii() and length_text.isdigit()):
            raise ProtocolError(PARSE_ERROR, "Invalid Content-Length")
        # A number of thousands of digits is past any limit, and int() refuses
        # to read one (a ValueError no refusal here would catch), so it is
        # judged by its digits.
        significant = length_text.lstrip("0")
        length = int(significant or "0") if len(significant) <= 20 \
            else _MAX_POST_BYTES + 1
        if length > _MAX_POST_BYTES:
            raise ProtocolError(
                INVALID_REQUEST,
                f"Request body too large (limit: {_MAX_POST_BYTES} bytes)",
            )
        return length

    def _read_body(self) -> bytes:
        """The request body, whole, honoring chunked transfer encoding.

        A client that streams the body sends no Content-Length. Reading only
        Content-Length would take such a request as empty and answer a parse
        error for a body that was in fact sent. A body that ends before its
        framing says it does is refused: its first part can read as a complete
        message, which the client had not finished sending.
        """
        try:
            length = self._body_framing()
            if length is None:
                return self._read_chunks()
            body = self.rfile.read(length)
            if len(body) < length:
                raise ProtocolError(
                    PARSE_ERROR,
                    f"Truncated body: Content-Length says {length} bytes and "
                    f"{len(body)} arrived",
                )
            return body
        except TimeoutError as exc:
            raise ProtocolError(
                INVALID_REQUEST,
                "The request body did not arrive within "
                f"{_REQUEST_READ_SECONDS:.0f} seconds",
                http_status=408,
            ) from exc

    def _framing_line(self, limit: int, what: str, status: int = 400) -> bytes:
        """One line of chunked framing, refused past *limit* bytes."""
        line = self.rfile.readline(limit + 1)
        if len(line) > limit:
            raise ProtocolError(
                INVALID_REQUEST, f"A {what} is over {limit} bytes", http_status=status
            )
        if not line.endswith(b"\n"):
            raise ProtocolError(PARSE_ERROR, "Truncated chunked body")
        return line

    def _read_chunks(self) -> bytes:
        chunks = bytearray()
        framing = 0

        def framed(line: bytes) -> None:
            nonlocal framing
            framing += len(line)
            if framing > _MAX_CHUNK_FRAMING_BYTES:
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"The chunk framing is over {_MAX_CHUNK_FRAMING_BYTES} bytes",
                )

        while True:
            line = self._framing_line(_MAX_CHUNK_LINE_BYTES, "chunk-size line")
            framed(line)
            # Hexadecimal digits alone (RFC 9112 7.1), then optional space
            # before an extension. int() would also take a 0x prefix, a sign,
            # underscores and leading space, so a size another reader of the
            # same bytes refuses, or reads as another length, was read here.
            digits = line.split(b";", 1)[0].rstrip(b" \t\r\n")
            if not _CHUNK_SIZE.fullmatch(digits):
                raise ProtocolError(PARSE_ERROR, "Malformed chunked body")
            size = int(digits, 16)
            if size == 0:
                # The trailer section, which an empty line ends. A client that
                # stops before that line has not finished its request. It is
                # bounded as a whole, since none of it is used.
                trailer = 0
                while True:
                    line = self._framing_line(
                        _MAX_TRAILER_BYTES, "trailer line", status=431
                    )
                    if not line.strip():
                        return bytes(chunks)
                    trailer += len(line)
                    if trailer > _MAX_TRAILER_BYTES:
                        raise ProtocolError(
                            INVALID_REQUEST,
                            f"A trailer section is over {_MAX_TRAILER_BYTES} bytes",
                            http_status=431,
                        )
            if len(chunks) + size > _MAX_POST_BYTES:
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"Request body too large (limit: {_MAX_POST_BYTES} bytes)",
                )
            chunk = self.rfile.read(size)
            if len(chunk) < size:
                raise ProtocolError(PARSE_ERROR, "Truncated chunked body")
            chunks += chunk
            line = self._framing_line(_MAX_CHUNK_LINE_BYTES, "chunk-size line")
            framed(line)
            if line.strip():
                raise ProtocolError(PARSE_ERROR, "Malformed chunked body")

    def do_POST(self):
        if self._reject_headers() or self._reject_non_mcp_path():
            return

        accept = self.headers.get("Accept", "")
        if not _accepts_json(accept):
            self._send_status(406, "Accept must include application/json")
            return
        try:
            validate_content_type(self.headers.get("Content-Type"))
        except ProtocolError as exc:
            self._send_rpc_error(None, exc)
            return

        if not self._answer_expectation():
            return

        request_id = None
        try:
            body = self._read_body()
            self._body_read = True
            message = parse_message(body)
            refuse_unencodable_text(message)

            # Read the id before validating, so a malformed envelope is still
            # answered against the request the client believes it sent.
            if isinstance(message, dict) and is_request_id(message.get("id")):
                request_id = message["id"]
            validate_envelope(message)
            # Read whole first, so the refusal names the request's id.
            if self.server.listener.closed:
                raise stopped_error()

            era, session = self._prepare(message)
            method = message["method"]
            params = message.get("params") or {}

            if request_id is None:
                # A notification is accepted and answered with no body.
                self._accept_notification(message, era, session)
                self._send_status(202)
                return

            if method == "tools/call":
                self._serve_tool_call(message, era, session)
                return
            if method == "subscriptions/listen" and era == ERA_MODERN:
                self._serve_listen(message)
                return
            if method == "initialize" and era == ERA_LEGACY:
                result, session_id = self._initialize(params)
                self._send_json(rpc_result(request_id, result), session_id=session_id)
                return

            if method == "resources/read":
                self._serve_resource_read(message, era, session)
                return

            result = self._call_method(method, params, era)
            self._send_json(rpc_result(request_id, result))

        except (_ClientGoneError, ConnectionError, TimeoutError):
            # Nothing to report and nowhere to report it. In 2026-07-28 the
            # dropped connection already cancelled the task; on a legacy
            # session it runs to the end, since a drop does not cancel there.
            return
        except ProtocolError as exc:
            self._send_rpc_error(request_id, exc)
        except Exception as exc:  # noqa: BLE001 - the transport's last resort
            # An unexpected condition anywhere in handling is reported as an
            # internal error. Letting it escape would drop the connection and
            # give the client a transport failure to explain instead of a
            # server error.
            self._send_rpc_error(
                request_id, ProtocolError(INTERNAL_ERROR, f"Internal error: {exc}")
            )

    # --------------------------------------------------------- dispatch

    def _prepare(self, message: dict) -> tuple:
        """Validate one message and settle its era. Returns (era, session).

        The session is the live legacy session the message names, or None: a
        modern request never names one, and a legacy ``initialize`` or
        ``server/discover`` needs none.
        """
        headers = self._headers_dict()
        era = era_of_request(message, headers)
        self._era = era
        method = message["method"]

        if "id" not in message:
            # A notification. 2026-07-28 defines no `_meta` or header rule for
            # one (a notification's `_meta` carries no protocol version), so
            # one is accepted as it stands. An initialize-era one is a
            # session request like any other: its version header must name a
            # served version and a session it names must be live.
            if era == ERA_LEGACY:
                validate_legacy_version_header(headers)
                return era, self._legacy_session(required=False)
            return era, None

        validate_meta_object(message)
        if era == ERA_MODERN:
            meta = request_meta(message)
            validate_modern_meta(meta)
            validate_request_headers(headers, message, meta)
            return era, None

        if method == "initialize":
            # The header is not required here, the handshake being what fixes
            # the version, but an unserved one is 400 on any request.
            validate_legacy_version_header(headers)
            return era, None
        validate_legacy_version_header(headers)
        if method == "server/discover":
            return era, None
        # Every legacy request after the handshake names its session.
        return era, self._legacy_session(required=True)

    def _legacy_session(self, *, required: bool):
        """The live session the request names, refusing a missing or ended one.

        A request naming a session that has ended is answered 404, which is
        what tells an initialize-era client to open a new one. A missing id is
        400, since the request was never session-bound at all.
        """
        session_id = self.headers.get("Mcp-Session-Id", "")
        if not session_id:
            if not required:
                return None
            raise ProtocolError(
                INVALID_REQUEST,
                "Missing Mcp-Session-Id. Open a session with an initialize "
                f"request ({' or '.join(LEGACY_PROTOCOL_VERSIONS)}), "
                f"or send a stateless {LATEST_PROTOCOL_VERSION} request "
                "carrying params._meta.",
            )
        session = get_session(session_id)
        if session is None:
            raise unknown_session_error()
        return session

    def _accept_notification(self, message: dict, era: str, session) -> None:
        """Act on a notification the transport has accepted.

        The only one with an effect is a legacy ``notifications/cancelled``,
        which stops the in-flight request it names on its own session. One
        naming a request that already finished, or none at all, is ignored,
        because it can always arrive after the response it meant to stop.
        """
        if era != ERA_LEGACY or session is None:
            return
        if message["method"] != "notifications/cancelled":
            return
        params = message.get("params") or {}
        target = params.get("requestId")
        if is_request_id(target):
            session.cancel_request(target)

    def _call_method(self, method: str, params: dict, era: str) -> dict:
        if method == "server/discover":
            return self._discover(era)
        if method == "ping" and era == ERA_LEGACY:
            # The initialize era's liveness check, answered with an empty
            # result. 2026-07-28 removed it, so there it is an unknown method.
            return {}
        if method == "tools/list":
            return self._tools_list(params, era)
        # tools/call and resources/read never reach here: do_POST hands them
        # to the methods that wait for Blender's main thread, which own the
        # socket because a cancelled request is answered with nothing.
        if method == "resources/list":
            return self._resources_list(params, era)
        if method == "resources/templates/list":
            return self._resource_templates_list(params, era)
        if method == "prompts/list":
            return self._prompts_list(params, era)
        if method == "prompts/get":
            return self._prompts_get(params, era)
        raise ProtocolError(METHOD_NOT_FOUND, f"Method not found: {method}")

    # ---------------------------------------------------------- methods

    def _discover(self, era: str) -> dict:
        # `server/discover` exists only in 2026-07-28, so there is no era in
        # which a bare result is the right shape: it is stamped as a modern
        # result even when the request that asked for it carried no `_meta`.
        # A client calls this precisely when it does not yet know what to send.
        era = ERA_MODERN
        return cacheable(
            complete(
                {
                    "supportedVersions": list(SUPPORTED_PROTOCOL_VERSIONS),
                    "capabilities": _CAPABILITIES,
                    "instructions": _INSTRUCTIONS,
                    "_meta": {"io.modelcontextprotocol/serverInfo": server_info()},
                },
                era=era,
            ),
            era=era,
            ttl_ms=_TTL_DISCOVER_MS,
            scope="private",
        )

    def _initialize(self, params: dict) -> tuple:
        """The initialize-era handshake. Returns (result, minted session id).

        The version answered is the one the client asked for when this server
        serves it in that era, and the newest such version otherwise, which is
        the negotiation both revisions define: a client that cannot speak the
        answer disconnects. A request that fails validation mints nothing.
        """
        validate_initialize_params(params)
        version = negotiate_legacy_version(params["protocolVersion"])
        session = create_session(version, self.server.listener)
        return (
            {
                "protocolVersion": version,
                "capabilities": _CAPABILITIES,
                "serverInfo": self._server_info(),
                "instructions": _INSTRUCTIONS,
            },
            session.id,
        )

    def _tools_list(self, params: dict, era: str) -> dict:
        reject_unknown_cursor(params)
        # A deterministic order lets a client cache the list and keeps a
        # model's prompt stable across calls.
        tools = sorted(
            self.server.listener.tools, key=lambda tool: tool.get("name", "")
        )
        return cacheable(
            complete({"tools": tools}, era=era),
            era=era,
            ttl_ms=_TTL_TOOLS_MS,
            scope="private",
        )

    def _serve_tool_call(self, message: dict, era: str, session=None) -> None:
        """Run one tool call and write its response to the socket.

        A tool call is the only request whose duration this server cannot
        bound: it runs add-on code on Blender's main thread, and building a
        scene or starting a solve legitimately takes longer than any fixed
        deadline. So the wait is not fixed. The call is answered inline when
        it finishes promptly, and on an event stream when it does not, which
        is what lets a slow tool report as running rather than as failed.

        Cancellation differs by era. In 2026-07-28 closing the response
        stream is the cancellation. On a legacy *session* a dropped connection
        is not, and a ``notifications/cancelled`` naming this request's id is;
        a cancelled call then gets no response at all, as both revisions ask.
        """
        request_id = message["id"]
        params = message.get("params") or {}
        meta = request_meta(message)

        tool_name = params.get("name")
        if not isinstance(tool_name, str) or not tool_name:
            raise ProtocolError(
                INVALID_PARAMS, "Invalid params: 'name' must be a non-empty string"
            )
        tool_name = current_tool(tool_name)
        if tool_name not in get_integrated_handlers():
            # An unknown tool is a malformed request, not a tool that ran and
            # failed, so it is a protocol error rather than an isError result.
            raise ProtocolError(INVALID_PARAMS, f"Unknown tool: {tool_name}")
        # Absent is no arguments; present, it is an object, null included.
        arguments = params.get("arguments", {})
        if not isinstance(arguments, dict):
            raise ProtocolError(INVALID_PARAMS, "'arguments' must be an object")
        if era == ERA_MODERN:
            validate_input_response_params(params)
        progress_token = validate_progress_token(meta)

        def respond(result):
            payload = rpc_result(request_id, self._tool_result(result, era))
            if self._stream_committed:
                self._write_event(payload)
            else:
                self._send_json(payload)

        self._run_on_main_thread(
            tool_name, arguments, era, session, request_id, respond,
            stream=self._client_accepts_sse(), progress_token=progress_token,
        )

    def _run_on_main_thread(
        self, task_type, arguments, era, session, request_id, respond, *,
        stream, progress_token=None,
    ) -> None:
        """Queue a task for Blender's main thread and answer with its result.

        *respond* writes the response from the result. It is not called for a
        request that was cancelled, which is answered with nothing. On every
        way out the task is either collected, cancelled or given up, so none
        is left holding a result for a reader that is not coming.
        """
        entry = None if session is None else session.begin_request(request_id)
        task_id = None
        lost = False
        try:
            def post():
                return post_mcp_task(task_type, arguments, self.server.listener)

            task_id = post() if entry is None else session.post_task(entry, post)
            if task_id is None:
                # Cancelled before it could be queued: it never runs.
                self.close_connection = True
                return
            result = self._await_task(
                task_id, progress_token, task_type, stream=stream, era=era,
                cancelled=None if entry is None else entry.cancelled,
            )
            if result is not None:
                respond(result)
        except _ClientGoneError:
            lost = True
            raise
        finally:
            if task_id is not None:
                # Does nothing to a task already collected or cancelled.
                orphan_mcp_task(task_id)
            # A session's call whose client dropped the connection is not
            # cancelled by that, and stays in flight while its call is
            # pending: the notification that does cancel it may come at any
            # time until then.
            if entry is not None:
                if lost:
                    session.drop_request(entry)
                else:
                    session.end_request(entry)

    def _abandon_cancelled(self, task_id) -> None:
        """Drop a call its client cancelled, and answer it with nothing.

        A response not yet begun is never sent: the connection closes instead,
        which is what "no response for the cancelled request" means on HTTP.
        A stream already open simply ends.
        """
        cancel_mcp_task(task_id)
        self.close_connection = True

    def _await_task(
        self, task_id, progress_token, tool_name, *, stream, era, cancelled=None
    ):
        """Wait for *task_id*, emitting progress if the client asked for it.

        Returns the handler's result, or None when the call was cancelled by a
        ``notifications/cancelled`` (*cancelled* is set), in which case nothing
        may be sent for it. A call Stop refused before it ran raises the
        stopped protocol error, as one arriving after Stop does. In 2026-07-28 closing the connection cancels the
        call: that is the transport's cancellation signal, so the connection is
        watched for it, and a call that has not started then never runs. On a
        legacy session a disconnect is not a cancellation, so the task runs on.

        With ``stream`` true, a call still running after the inline window is
        moved to an event stream. Until then, and with ``stream`` false,
        nothing at all is written: no status line has been sent yet, so any
        byte written here would arrive ahead of it and corrupt the response.
        """
        started = time.monotonic()
        next_progress = started + _TOOL_CALL_PROGRESS_SECONDS
        while True:
            found, result = try_get_mcp_result(task_id)
            if found:
                return result
            if cancelled is not None and cancelled.is_set():
                self._abandon_cancelled(task_id)
                return None
            if era == ERA_MODERN and self._client_hung_up():
                self._client_gone(task_id, era)

            now = time.monotonic()
            elapsed = now - started
            if elapsed > _TOOL_CALL_MAX_SECONDS:
                if cancel_mcp_task(task_id):
                    fate = (
                        "It never started, behind a call that holds Blender's "
                        "main thread, and will not run"
                    )
                else:
                    fate = (
                        "The call was abandoned and its result will be "
                        "discarded. A scene it was still preparing is not "
                        "sent; any other handler may still be running on "
                        "Blender's main thread, which this server cannot "
                        "interrupt"
                    )
                return {
                    "status": "error",
                    "message": (
                        f"Tool {tool_name!r} did not finish within "
                        f"{_TOOL_CALL_MAX_SECONDS:.0f} seconds. {fate}"
                    ),
                }

            if not stream or elapsed < _TOOL_CALL_INLINE_SECONDS:
                time.sleep(0.01)
                continue
            if not self._stream_committed:
                try:
                    self._open_event_stream()
                except OSError:
                    self._client_gone(task_id, era)
            if now >= next_progress:
                next_progress = now + _TOOL_CALL_PROGRESS_SECONDS
                if progress_token is None:
                    written = self._write_keepalive()
                else:
                    step = preparing_step(task_id)
                    written = self._write_event(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": {
                                "progressToken": progress_token,
                                "progress": round(elapsed, 1),
                                "message": f"{tool_name} still running"
                                + (f": {step}" if step else ""),
                            },
                        }
                    )
                if not written:
                    self._client_gone(task_id, era)
            time.sleep(0.01)

    def _client_gone(self, task_id, era: str) -> None:
        """End the wait for a call whose client disconnected.

        Only 2026-07-28 reads the disconnect as cancellation. The initialize
        era says it SHOULD NOT be, so there the handler finishes and its
        result, which nobody can now receive, is discarded.
        """
        if era == ERA_MODERN:
            cancel_mcp_task(task_id)
        raise _ClientGoneError()

    def _tool_result(self, result, era: str) -> dict:
        """The CallToolResult envelope for a handler's return value."""
        result = decimal_floats(result)
        tool_result = {
            "content": [{"type": "text", "text": self._encode_result(result)}]
        }
        if isinstance(result, dict):
            # The same payload, parsed. A client that wants fields reads them
            # here instead of parsing the text block, which is written for a
            # model to read. No tool declares an outputSchema, and the schema
            # only constrains structuredContent when one is declared.
            tool_result["structuredContent"] = result
            if result.get("status") == "error":
                tool_result["isError"] = True
        return complete(tool_result, era=era)

    def _encode_result(self, value) -> str:
        """*value* as JSON text, or an internal error saying the call ran.

        NaN and infinity are not JSON, so a result holding one cannot be sent.
        """
        try:
            return json.dumps(value, indent=2, allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ProtocolError(
                INTERNAL_ERROR,
                "Internal error: the call ran, but its result cannot be "
                f"written as JSON: {exc}",
            ) from exc

    def _client_hung_up(self) -> bool:
        """Whether the client has closed this connection.

        The socket reads as ready with nothing to read only once the other
        side has closed. Anything it sent after its request is taken and
        dropped: the connection serves this one request, and the close stays
        hidden behind bytes left unread.
        """
        with selectors.DefaultSelector() as selector:
            selector.register(self.connection, selectors.EVENT_READ)
            if not selector.select(timeout=0):
                return False
        try:
            return self.connection.recv(65_536) == b""
        except OSError:
            return True

    def _client_accepts_sse(self) -> bool:
        return _accepts_sse(self.headers.get("Accept", ""))

    def _open_event_stream(self) -> None:
        self._stream_committed = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()

    def _hold_stream(self, ended) -> bool:
        """Keep an open event stream until *ended* is set (True) or its
        client leaves (False).

        A client that closes the stream is seen within one turn of the wait,
        not at the next keep-alive: a keep-alive written to a socket its peer
        has closed can still succeed, so that alone took up to two of them,
        half a minute, and meanwhile the stream held its place under
        ``_MAX_STREAMS``. A client that reconnects its stream would find its
        own old ones taking those places.
        """
        keepalive_at = time.monotonic() + _SSE_KEEPALIVE_SECONDS
        while not ended.wait(_STREAM_CHECK_SECONDS):
            if self._client_hung_up():
                return False
            if time.monotonic() >= keepalive_at:
                if not self._write_keepalive():
                    return False
                keepalive_at = time.monotonic() + _SSE_KEEPALIVE_SECONDS
        return True

    def _write_event(self, payload: dict) -> bool:
        """Write one SSE event. False means the client is gone."""
        try:
            data = json.dumps(payload, allow_nan=False)
            self.wfile.write(f"data: {data}\n\n".encode())
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _write_keepalive(self) -> bool:
        try:
            self.wfile.write(b": keep-alive\n\n")
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    # [feature] resource:scene
    def _resources_list(self, params: dict, era: str) -> dict:
        reject_unknown_cursor(params)
        resources = [
            {
                "uri": _SCENE_RESOURCE_URI,
                "name": "Current Blender Scene",
                "title": "Current Blender Scene",
                "description": (
                    "Objects, frame range and solver-relevant properties of "
                    "the scene open in Blender right now."
                ),
                "mimeType": "application/json",
            }
        ]
        return cacheable(
            complete({"resources": resources}, era=era),
            era=era,
            ttl_ms=_TTL_RESOURCE_LIST_MS,
            scope="private",
        )

    def _resource_templates_list(self, params: dict, era: str) -> dict:
        """This server has no templated resource URIs.

        Every resource it serves is enumerable, so the list is empty. The
        method still answers, because a client that sees the ``resources``
        capability is entitled to ask.
        """
        reject_unknown_cursor(params)
        return cacheable(
            complete({"resourceTemplates": []}, era=era),
            era=era,
            ttl_ms=_TTL_TEMPLATES_MS,
            scope="public",
        )

    def _serve_resource_read(self, message: dict, era: str, session) -> None:
        """Answer ``resources/read``.

        The scene is read on Blender's main thread, so the read waits its turn
        behind whatever is running there, as a tool call does.
        """
        request_id = message["id"]
        params = message.get("params") or {}
        uri = params.get("uri")
        if not isinstance(uri, str) or not uri:
            raise ProtocolError(
                INVALID_PARAMS, "Invalid params: 'uri' must be a non-empty string"
            )
        if era == ERA_MODERN:
            validate_input_response_params(params)

        if uri != _SCENE_RESOURCE_URI:
            # A URI this server does not serve, under the code the client's
            # revision defines for it.
            raise resource_not_found(uri, era=era)

        def respond(scene_info):
            if isinstance(scene_info, dict) and scene_info.get("status") == "error":
                # The scene could not be read. Reporting it as content would
                # hand the client an error message dressed as scene data.
                raise ProtocolError(
                    INTERNAL_ERROR,
                    f"Could not read {uri}: {scene_info.get('message', 'unknown error')}",
                )
            result = cacheable(
                complete(
                    {
                        "contents": [
                            {
                                "uri": uri,
                                "mimeType": "application/json",
                                "text": self._encode_result(decimal_floats(scene_info)),
                            }
                        ]
                    },
                    era=era,
                ),
                era=era,
                ttl_ms=_TTL_SCENE_MS,
                scope="private",
            )
            self._send_json(rpc_result(request_id, result))

        self._run_on_main_thread(
            "get_scene_info", {}, era, session, request_id, respond, stream=False
        )

    def _prompts_list(self, params: dict, era: str) -> dict:
        reject_unknown_cursor(params)
        return cacheable(
            complete({"prompts": prompt_registry.list_prompts()}, era=era),
            era=era,
            ttl_ms=_TTL_PROMPTS_MS,
            scope="public",
        )

    def _prompts_get(self, params: dict, era: str) -> dict:
        # prompts/get is not on the cacheable list: its result depends on the
        # arguments, which are not part of a cache key.
        if era == ERA_MODERN:
            validate_input_response_params(params)
        return complete(
            prompt_registry.get_prompt(params.get("name"), params.get("arguments", {})),
            era=era,
        )

    def _serve_listen(self, message: dict) -> None:
        """Answer ``subscriptions/listen`` with its long-lived event stream.

        The stream opens with the acknowledgment, which names the subset of
        the requested notifications this server will send. That subset is
        always empty: the tool, prompt and resource lists are fixed for the
        life of the process and no resource is watched, which is what the
        capabilities already say (``listChanged`` and ``subscribe`` false). The
        stream then carries keep-alive comments until the client closes it,
        which cancels the subscription, or the server stops, which ends it
        with the graceful ``subscriptions/listen`` result.
        """
        request_id = message["id"]
        validate_listen_filter(message.get("params") or {})
        if not self._client_accepts_sse():
            raise ProtocolError(
                INVALID_REQUEST,
                "subscriptions/listen is answered on an event stream: the "
                "request's Accept must include text/event-stream",
                http_status=406,
            )
        subscription = open_subscription(request_id, self.server.listener)
        try:
            self._open_event_stream()
            acknowledged = {
                "jsonrpc": "2.0",
                "method": "notifications/subscriptions/acknowledged",
                "params": {
                    "_meta": {META_SUBSCRIPTION_ID: request_id},
                    "notifications": {},
                },
            }
            if not self._write_event(acknowledged):
                return
            if not self._hold_stream(subscription.ended):
                # The client closed the stream, which cancels the
                # subscription; nothing more may be sent for it.
                return
            closed = complete({"_meta": {META_SUBSCRIPTION_ID: request_id}}, era=ERA_MODERN)
            self._write_event(rpc_result(request_id, closed))
        finally:
            close_subscription(subscription)
