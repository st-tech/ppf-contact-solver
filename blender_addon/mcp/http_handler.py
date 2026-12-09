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
import selectors
import socket
import time

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from . import prompts as prompt_registry
from .integration import get_integrated_handlers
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
    http_status_for_error,
    is_loopback_authority,
    is_loopback_origin,
    is_request_id,
    negotiate_legacy_version,
    normalize_header_fields,
    parse_message,
    reject_unknown_cursor,
    repeated_header_error,
    request_meta,
    resource_not_found,
    rpc_error,
    rpc_result,
    server_info,
    validate_envelope,
    validate_initialize_params,
    validate_input_response_params,
    validate_legacy_version_header,
    validate_listen_filter,
    validate_modern_meta,
    validate_progress_token,
    validate_request_headers,
)
from .sessions import create_session, delete_session, get_session
from .subscriptions import close_subscription, open_subscription
from .task_system import (
    cancel_mcp_task,
    orphan_mcp_task,
    post_mcp_task,
    try_get_mcp_result,
)

# Kept as module attributes because the add-on's own tooling reads them.
PROTOCOL_VERSION = LATEST_PROTOCOL_VERSION
SERVER_NAME = server_info()["name"]
SERVER_VERSION = server_info()["version"]

_MAX_POST_BYTES = 10 * 1024 * 1024

# How long a client may take to send one whole request, and how long one write
# to it may block. Each bounds only the client's side of the socket, so a call
# that runs for minutes and a stream that stays open for hours are not touched,
# while a client that stalls cannot hold a request thread for good.
_REQUEST_READ_SECONDS = 60.0
_WRITE_SECONDS = 60.0
_SSE_KEEPALIVE_SECONDS = 15.0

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
    "build, solve, fetch."
)


def _accepts_json(accept: str) -> bool:
    """Return True when an Accept header permits a JSON response.

    An absent or wildcard Accept is treated as acceptable. Otherwise the
    media-type tokens are compared exactly (after stripping ``;`` parameters)
    so that e.g. ``application/json-seq`` is not mistaken for ``application/json``.
    """
    if not accept:
        return True
    for token in accept.split(","):
        media_type = token.split(";", 1)[0].strip().lower()
        if media_type in ("application/json", "application/*", "*/*"):
            return True
    return False


def _is_local_origin(origin: str) -> bool:
    if not origin:
        # No Origin header: non-browser clients (rmcp, curl).
        return True
    # Only explicit loopback hostnames count as local. An empty/unparseable
    # host (e.g. Origin: null, file://) is rejected.
    return is_loopback_origin(origin)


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

    def __init__(self, connection, seconds: float):
        super().__init__()
        self._connection = connection
        self._deadline = time.monotonic() + seconds

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:
        left = self._deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("the request was not received in time")
        self._connection.settimeout(left)
        try:
            return self._connection.recv_into(buffer)
        finally:
            self._connection.settimeout(_WRITE_SECONDS)


class MCPHTTPServer(ThreadingHTTPServer):
    """The listening socket of one run of the MCP server.

    *listener* is that run: every request thread registers what it opens
    against it, so Stop leaves nothing behind (see ``mcp.listener``).
    """

    def __init__(self, address, listener):
        self.listener = listener
        super().__init__(address, MCPRequestHandler)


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
        self.rfile = io.BufferedReader(
            _RequestReader(self.connection, _REQUEST_READ_SECONDS)
        )

    def log_message(self, format, *args):
        return

    def parse_request(self):
        """Parse the request, and read its header fields as HTTP defines them."""
        if not super().parse_request():
            return False
        fields, repeated = normalize_header_fields(list(self.headers.items()))
        for name in list(self.headers.keys()):
            del self.headers[name]
        for name, value in fields:
            self.headers[name] = value
        self._repeated_headers = tuple(repeated)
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

    def _send_status(self, status, message="", *, allow=None):
        body = message.encode("utf-8") if message else b""
        self.send_response(status)
        if body:
            self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        if allow:
            self.send_header("Allow", allow)
        self._cors_headers()
        self.end_headers()
        if body:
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
        # Every line of each: one foreign value among them is enough.
        refused = next(
            (
                f"{name} not allowed: {value}"
                for name, allowed in (
                    ("Origin", _is_local_origin),
                    ("Host", _is_local_host),
                )
                for value in self.headers.get_all(name, [])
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
        if self._reject_headers():
            return
        self.send_response(204)
        self._cors_headers()
        self.end_headers()

    def do_GET(self):
        """Legacy session event stream, or 405.

        The 2026-07-28 transport has no GET endpoint. A GET is served only
        when it names a live legacy session, which a stateless client never
        has.
        """
        if self._reject_headers() or self._reject_non_mcp_path():
            return

        session_id = self.headers.get("Mcp-Session-Id", "")
        if session_id and self._reject_unserved_version():
            return
        session = get_session(session_id)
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

        accept = self.headers.get("Accept", "")
        if "text/event-stream" not in accept:
            self._send_status(405, "Method Not Allowed", allow="POST, OPTIONS")
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()

        # The server never pushes events, so this stream carries only keep-alive
        # comments, and ends as soon as its session does.
        while not session.ended.wait(_SSE_KEEPALIVE_SECONDS):
            if not self._write_keepalive():
                return

    def do_DELETE(self):
        """End a legacy session, or 405."""
        if self._reject_headers() or self._reject_non_mcp_path():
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

    def _read_body(self) -> bytes:
        """The request body, whole, honoring chunked transfer encoding.

        A client that streams the body sends no Content-Length. Reading only
        Content-Length would take such a request as empty and answer a parse
        error for a body that was in fact sent. A body that ends before its
        framing says it does is refused: its first part can read as a complete
        message, which the client had not finished sending.
        """
        try:
            encoding = (self.headers.get("Transfer-Encoding") or "").lower()
            if "chunked" in encoding:
                return self._read_chunks()
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError as exc:
                raise ProtocolError(PARSE_ERROR, "Invalid Content-Length") from exc
            if length < 0 or length > _MAX_POST_BYTES:
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"Request body too large (limit: {_MAX_POST_BYTES} bytes)",
                )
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

    def _read_chunks(self) -> bytes:
        chunks = bytearray()
        while True:
            line = self.rfile.readline(65_536)
            if not line.endswith(b"\n"):
                raise ProtocolError(PARSE_ERROR, "Truncated chunked body")
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError as exc:
                raise ProtocolError(PARSE_ERROR, "Malformed chunked body") from exc
            # int() takes a sign, and read(-1) would wait for the client
            # to close.
            if size < 0:
                raise ProtocolError(PARSE_ERROR, "Malformed chunked body")
            if size == 0:
                # The trailer section, which an empty line ends.
                while self.rfile.readline(65_536).strip():
                    pass
                return bytes(chunks)
            if len(chunks) + size > _MAX_POST_BYTES:
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"Request body too large (limit: {_MAX_POST_BYTES} bytes)",
                )
            chunk = self.rfile.read(size)
            if len(chunk) < size:
                raise ProtocolError(PARSE_ERROR, "Truncated chunked body")
            chunks += chunk
            if self.rfile.readline(65_536).strip():
                raise ProtocolError(PARSE_ERROR, "Malformed chunked body")

    def do_POST(self):
        if self._reject_headers() or self._reject_non_mcp_path():
            return

        accept = self.headers.get("Accept", "")
        if not _accepts_json(accept):
            self._send_status(406, "Accept must include application/json")
            return

        request_id = None
        try:
            body = self._read_body()
            self._body_read = True
            message = parse_message(body)

            # Read the id before validating, so a malformed envelope is still
            # answered against the request the client believes it sent.
            if isinstance(message, dict) and is_request_id(message.get("id")):
                request_id = message["id"]
            validate_envelope(message)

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

        if era == ERA_MODERN:
            meta = request_meta(message)
            validate_modern_meta(meta)
            validate_request_headers(headers, message, meta)
            return era, None

        if method == "initialize":
            # The handshake is what fixes the version, so a version header
            # sent with it has nothing yet to agree with.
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
            raise ProtocolError(
                INVALID_REQUEST,
                "Unknown or ended Mcp-Session-Id: start a new session with an "
                "initialize request that names no session",
                http_status=404,
            )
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
        if tool_name not in get_integrated_handlers():
            # An unknown tool is a malformed request, not a tool that ran and
            # failed, so it is a protocol error rather than an isError result.
            raise ProtocolError(INVALID_PARAMS, f"Unknown tool: {tool_name}")
        arguments = params.get("arguments", {})
        if arguments is None:
            arguments = {}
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
        may be sent for it. In 2026-07-28 closing the connection cancels the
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
                        "discarded; the handler itself may still be running "
                        "on Blender's main thread, which this server cannot "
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
                    written = self._write_event(
                        {
                            "jsonrpc": "2.0",
                            "method": "notifications/progress",
                            "params": {
                                "progressToken": progress_token,
                                "progress": round(elapsed, 1),
                                "message": f"{tool_name} still running",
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
        accept = self.headers.get("Accept", "")
        return "text/event-stream" in accept

    def _open_event_stream(self) -> None:
        self._stream_committed = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache, no-transform")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self._cors_headers()
        self.end_headers()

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
                                "text": self._encode_result(scene_info),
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
            prompt_registry.get_prompt(params.get("name"), params.get("arguments")),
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
            while not subscription.ended.wait(_SSE_KEEPALIVE_SECONDS):
                if not self._write_keepalive():
                    # The client closed the stream, which cancels the
                    # subscription; nothing more may be sent for it.
                    return
            closed = complete({"_meta": {META_SUBSCRIPTION_ID: request_id}}, era=ERA_MODERN)
            self._write_event(rpc_result(request_id, closed))
        finally:
            close_subscription(subscription)
