# File: mcp/protocol.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Wire-level vocabulary for the MCP server: protocol versions, error codes,
# result envelopes, and the header and `_meta` validation the Streamable HTTP
# transport requires.
#
# Everything here is pure: no bpy, no sockets, no add-on state. That is what
# lets the conformance gate in ``addon_host_tests`` drive it on a plain
# interpreter.
#
# TWO ERAS ARE SERVED FROM ONE ENDPOINT. Protocol version 2026-07-28 is
# stateless: a request carries its own version, client capabilities and client
# identity in ``params._meta``, and there is no handshake and no session.
# Versions 2025-11-25 and 2025-06-18 open with an ``initialize`` request, which
# negotiates one of them, and carry an ``Mcp-Session-Id`` on every later
# request. A request selects its era by its own shape (see
# ``era_of_request``), so one server answers both.

from __future__ import annotations

import base64
import binascii
import json
import math
import re
import tomllib

from pathlib import Path
from typing import Any

# ---------------------------------------------------------------- versions

LATEST_PROTOCOL_VERSION = "2026-07-28"

# The initialize-era revisions this server negotiates, newest first. An
# `initialize` naming one of them is answered with that same version; one
# naming anything else is answered with the newest, which is what version
# negotiation in those revisions requires. 2025-11-25 is the last revision of
# that era.
LEGACY_PROTOCOL_VERSIONS = ("2025-11-25", "2025-06-18")
LEGACY_PROTOCOL_VERSION = LEGACY_PROTOCOL_VERSIONS[0]

# Ordered newest first. Every version this server answers in some era, which is
# what `server/discover` reports: a dual-era client may pick any, and reaches
# a legacy one through the `initialize` handshake rather than through `_meta`.
SUPPORTED_PROTOCOL_VERSIONS = (LATEST_PROTOCOL_VERSION, *LEGACY_PROTOCOL_VERSIONS)

# The versions a STATELESS request may declare in its `_meta`. A legacy version
# is deliberately absent: `_meta` does not exist in that revision, so a request
# declaring it is incoherent, and serving it statelessly would hand a client
# validating against the legacy schema the fields that schema does not define.
# This is also what the `data.supported` of an UnsupportedProtocolVersion error
# on the stateless path must list, or the retry it invites fails the same way.
MODERN_PROTOCOL_VERSIONS = (LATEST_PROTOCOL_VERSION,)

# Versions whose requests are self-describing. Date-stamped version strings
# order correctly under plain string comparison, which is what makes this a
# range test rather than a membership test: a future revision is treated as
# modern and then rejected by name, not silently handled as legacy.
MODERN_ERA_FLOOR = LATEST_PROTOCOL_VERSION

ERA_MODERN = "modern"
ERA_LEGACY = "legacy"

SERVER_NAME = "zozo_contact_solver"


def _addon_version() -> str:
    """The add-on release, from the manifest Blender installs it by.

    serverInfo names the server a client talks to, which is the add-on, so a
    release moves it. A manifest that cannot be read stops the import rather
    than naming a version that is not there.
    """
    path = Path(__file__).resolve().parent.parent / "blender_manifest.toml"
    with path.open("rb") as handle:
        return str(tomllib.load(handle)["version"])


SERVER_VERSION = _addon_version()


# ------------------------------------------------------------ `_meta` keys

META_PROTOCOL_VERSION = "io.modelcontextprotocol/protocolVersion"
META_CLIENT_CAPABILITIES = "io.modelcontextprotocol/clientCapabilities"
META_CLIENT_INFO = "io.modelcontextprotocol/clientInfo"
META_LOG_LEVEL = "io.modelcontextprotocol/logLevel"
META_SERVER_INFO = "io.modelcontextprotocol/serverInfo"
META_SUBSCRIPTION_ID = "io.modelcontextprotocol/subscriptionId"


# ----------------------------------------------------------- error codes

# JSON-RPC 2.0 base codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

# Codes the MCP specification allocates from the reserved -32020..-32099 band.
HEADER_MISMATCH = -32020
MISSING_REQUIRED_CLIENT_CAPABILITY = -32021
UNSUPPORTED_PROTOCOL_VERSION = -32022

# Resource not found in the initialize era. 2026-07-28 retired it in favour of
# -32602 and forbids emitting it, so it is only ever sent on a legacy session,
# whose revision still defines it.
LEGACY_RESOURCE_NOT_FOUND = -32002

# The HTTP status that must accompany each JSON-RPC error class. A client
# distinguishes an unimplemented method on a live MCP endpoint (404 with a
# parseable JSON-RPC body) from an endpoint that is not there at all (404 with
# no body), so the status and the body are chosen together, never separately.
_STATUS_FOR_CODE = {
    PARSE_ERROR: 400,
    INVALID_REQUEST: 400,
    METHOD_NOT_FOUND: 404,
    INVALID_PARAMS: 400,
    INTERNAL_ERROR: 500,
    HEADER_MISMATCH: 400,
    MISSING_REQUIRED_CLIENT_CAPABILITY: 400,
    UNSUPPORTED_PROTOCOL_VERSION: 400,
}


# The codes that say the HTTP message itself was unusable, before any method
# ran: an unparseable body, or an envelope that is not one request.
_TRANSPORT_CODES = (PARSE_ERROR, INVALID_REQUEST)


def http_status_for_error(
    code: int, era: str | None = None, *, override: int | None = None
) -> int:
    """HTTP status that carries JSON-RPC error *code* on this transport.

    2026-07-28 assigns every error class its own status. The initialize era
    assigns none to a JSON-RPC error answering a well-formed request: its
    revisions name statuses only for transport failures (a missing or ended
    session, an unsupported version header, a body that is not one request),
    and a client of that era treats any other non-2xx answer as the transport
    failing rather than as the method's error. So on a legacy session a
    method's error travels with 200, and only the transport codes keep 400.

    *override* is the status a transport failure fixed when it was raised,
    such as 404 for a session that has ended.
    """
    if override is not None:
        return override
    if era == ERA_LEGACY and code not in _TRANSPORT_CODES:
        return 200
    return _STATUS_FOR_CODE.get(code, 400)


class ProtocolError(Exception):
    """A JSON-RPC error raised from anywhere in request handling.

    Carries the code, message and optional structured `data` member all the
    way out to the transport, which maps the code to an HTTP status. Raising
    this is the only way to fail a request: a handler never returns a
    half-formed envelope, and no failure reaches the client as a successful
    result.

    ``http_status`` is set only by a transport failure whose status the
    revision fixes regardless of code; otherwise the code decides.
    """

    def __init__(
        self,
        code: int,
        message: str,
        data: Any = None,
        *,
        http_status: int | None = None,
    ):
        super().__init__(message)
        self.code = code
        self.message = message
        self.data = data
        self.http_status = http_status


# ------------------------------------------------------- result envelopes


def server_info() -> dict[str, str]:
    return {"name": SERVER_NAME, "version": SERVER_VERSION}


def rpc_result(request_id: Any, result: dict[str, Any]) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def rpc_error(
    request_id: Any, code: int, message: str, data: Any = None
) -> dict[str, Any]:
    """A JSON-RPC error response.

    ``id`` is omitted entirely when *request_id* is None, which is the case
    when the id could not be read (an unparseable body). The 2026-07-28 schema
    types the error-response id as a string or number, so a null id is not a
    value the envelope admits.
    """
    error: dict[str, Any] = {"code": code, "message": message}
    if data is not None:
        error["data"] = data
    response: dict[str, Any] = {"jsonrpc": "2.0", "error": error}
    if request_id is not None:
        response["id"] = request_id
    return response


def complete(result: dict[str, Any], *, era: str) -> dict[str, Any]:
    """Stamp *result* as a finished result for the client's era.

    In the modern era a result carries ``resultType`` and identifies the
    server under ``_meta``. In the legacy era it carries neither, because the
    2025-06-18 schema has no place for them and a client validating against
    that schema would reject the extra fields.
    """
    if era != ERA_MODERN:
        return result
    stamped = dict(result)
    stamped["resultType"] = "complete"
    meta = dict(stamped.get("_meta") or {})
    meta.setdefault(META_SERVER_INFO, server_info())
    stamped["_meta"] = meta
    return stamped


def cacheable(
    result: dict[str, Any], *, era: str, ttl_ms: int, scope: str
) -> dict[str, Any]:
    """Attach the caching hints a cacheable result is required to carry.

    The set of operations that MUST carry them is closed: ``server/discover``,
    ``tools/list``, ``prompts/list``, ``resources/list``,
    ``resources/templates/list`` and ``resources/read``. Do not attach them
    elsewhere; ``tools/call`` in particular is not cacheable, because its
    result depends on Blender state the cache key does not name.

    ``scope`` is "private" for anything that reflects the state of this
    Blender session, and "public" only for content identical for every caller,
    which here means the documentation bundle shipped inside the add-on.
    """
    if era != ERA_MODERN:
        return result
    if ttl_ms < 0:
        raise ValueError(f"ttlMs must be >= 0, got {ttl_ms}")
    if scope not in ("public", "private"):
        raise ValueError(f"cacheScope must be 'public' or 'private', got {scope!r}")
    hinted = dict(result)
    hinted["ttlMs"] = ttl_ms
    hinted["cacheScope"] = scope
    return hinted


# --------------------------------------------------------- header fields

# The fields a client may send on several lines, each line adding to one list.
_LIST_FIELDS = ("accept", "transfer-encoding", "content-encoding", "expect")

# The fields this server reads one value of. A request repeating one is
# refused: two readers of it (a proxy that routes, this server that acts)
# could each take a different line.
_SINGLE_FIELDS = (
    "host",
    "origin",
    "content-length",
    "content-type",
    "mcp-protocol-version",
    "mcp-method",
    "mcp-name",
    "mcp-session-id",
)


def normalize_header_fields(
    fields: list[tuple[str, str]],
) -> tuple[list[tuple[str, str]], list[str]]:
    """The header fields of a request as RFC 9110 reads them.

    Returns the fields to read and the names of the single-valued ones the
    request repeats. Space and tab around a value are not part of it, and the
    lines of a list field are one value, joined by commas.
    """
    read: list[tuple[str, str]] = []
    where: dict[str, int] = {}
    repeated: list[str] = []
    for name, value in fields:
        value = value.strip(" \t")
        key = name.lower()
        if key in where and key in _LIST_FIELDS:
            first_name, first_value = read[where[key]]
            read[where[key]] = (first_name, f"{first_value}, {value}")
            continue
        if key in where and key in _SINGLE_FIELDS and name not in repeated:
            repeated.append(name)
        where.setdefault(key, len(read))
        read.append((name, value))
    return read, repeated


def header_list_members(value: str | None) -> list[str]:
    """The members of a list field's value, lower case, in order.

    RFC 9110 5.6.1.2: a recipient ignores an empty list element, so a field
    line left empty beside another one (``Content-Encoding:`` then
    ``Content-Encoding: identity``, which are joined as ``, identity``) or a
    stray comma adds no member.
    """
    return [
        member for member in (part.strip(" \t").lower() for part in (value or "").split(","))
        if member
    ]


# RFC 9110 5.6.2: the characters a field name (a token) is made of.
_TOKEN_CHARS = frozenset(
    "!#$%&'*+-.^_`|~0123456789"
    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
)


def malformed_header_section(headers) -> str | None:
    """Why the header section *headers* (an ``email.message.Message``) cannot
    be read as HTTP defines it, or None when it can.

    The standard library's parser is a mail parser. It joins a line that
    starts with space or tab onto the field above it (obs-fold), drops a
    first line that does so, and stops reading fields at a line that is not
    one (``Host : x`` among them), keeping what follows as a body. A server
    must refuse each with 400 (RFC 9112 5.1 and 5.2), since a proxy in front
    of it may read the same bytes as different fields. A value holding CR, LF
    or NUL is refused for the same reason (RFC 9110 5.5).
    """
    if headers.defects:
        return (
            "Malformed header section: "
            + ", ".join(type(defect).__name__ for defect in headers.defects)
        )
    for name, value in headers.items():
        if not name or not set(name) <= _TOKEN_CHARS:
            return f"Malformed header field name {name!r}"
        if "\n" in value or "\r" in value:
            return (
                f"Header {name} is folded over several lines (obs-fold), "
                "which HTTP/1.1 no longer allows"
            )
        if "\0" in value:
            return f"Header {name} holds a NUL character"
    return None


def _split_parameters(value: str) -> list[str]:
    """*value* cut at the semicolons that are not inside a quoted string
    (RFC 9110 5.6.4): ``x="a;b"`` is one parameter."""
    parts, start, quoted, escaped = [], 0, False, False
    for index, char in enumerate(value):
        if escaped:
            escaped = False
        elif quoted and char == "\\":
            escaped = True
        elif char == '"':
            quoted = not quoted
        elif char == ";" and not quoted:
            parts.append(value[start:index])
            start = index + 1
    parts.append(value[start:])
    return parts


def validate_content_type(value: str | None) -> None:
    """Refuse a request body that is not declared as JSON.

    The body is read as JSON in UTF-8 and nothing else, so one declared as
    another media type (a form, plain text) or in another charset would be
    read as something its sender did not write. RFC 9110 15.5.16 answers such
    a body 415. Parameters are allowed; a ``charset`` among them must name
    UTF-8, the only encoding JSON has (RFC 8259 8.1).
    """
    if value is None or not value.strip():
        raise ProtocolError(
            INVALID_REQUEST,
            "Missing Content-Type: a request body is application/json",
            http_status=415,
        )
    media_type, *params = (part.strip() for part in _split_parameters(value))
    if media_type.lower() != "application/json":
        raise ProtocolError(
            INVALID_REQUEST,
            f"Unsupported Content-Type {value!r}: a request body is application/json",
            http_status=415,
        )
    for param in params:
        name, _, param_value = param.partition("=")
        if name.strip().lower() != "charset":
            continue
        charset = param_value.strip()
        if len(charset) >= 2 and charset[0] == charset[-1] == '"':
            charset = charset[1:-1]
        charset = charset.lower()
        if charset not in ("utf-8", "utf8"):
            raise ProtocolError(
                INVALID_REQUEST,
                f"Unsupported charset {param_value.strip()!r}: a JSON body is UTF-8",
                http_status=415,
            )


def repeated_header_error(names: list[str]) -> ProtocolError:
    """The refusal of a request that repeats a single-valued header."""
    mirrored = any(name.lower() in ("mcp-method", "mcp-name") for name in names)
    return ProtocolError(
        HEADER_MISMATCH if mirrored else INVALID_REQUEST,
        f"Header sent more than once: {', '.join(names)}",
        http_status=400,
    )


# --------------------------------------------------------- header values

_SENTINEL_PREFIX = "=?base64?"
_SENTINEL_SUFFIX = "?="


def decode_header_value(raw: str) -> str:
    """Decode a standard MCP header value, undoing the Base64 sentinel.

    A value that cannot travel as plain ASCII arrives as
    ``=?base64?<base64 of UTF-8>?=``. The markers are case-sensitive and
    lowercase. A value that is not in that form is returned unchanged.
    """
    if raw.startswith(_SENTINEL_PREFIX) and raw.endswith(_SENTINEL_SUFFIX):
        payload = raw[len(_SENTINEL_PREFIX) : -len(_SENTINEL_SUFFIX)]
        try:
            return base64.b64decode(payload, validate=True).decode("utf-8")
        except (binascii.Error, UnicodeDecodeError, ValueError) as exc:
            raise ProtocolError(
                HEADER_MISMATCH,
                f"Malformed Base64 header value: {exc}",
            ) from exc
    return raw


def _header_value_is_transmittable(value: str) -> bool:
    """True when *value* is legal in an HTTP field value without encoding.

    RFC 9110 admits visible ASCII, space and horizontal tab, and forbids
    leading or trailing whitespace.
    """
    if value != value.strip(" \t"):
        return False
    return all(ch == "\t" or 0x20 <= ord(ch) <= 0x7E for ch in value)


# The methods whose `Mcp-Name` header is required, and the params member each
# one sources it from.
NAME_HEADER_SOURCE = {
    "tools/call": "name",
    "resources/read": "uri",
    "prompts/get": "name",
}


def validate_request_headers(
    headers: dict[str, str], message: dict[str, Any], meta: dict[str, Any]
) -> None:
    """Check the standard request headers against the request body.

    An intermediary may route on a header while the server executes on the
    body, so the two must agree or the request is refused. Raises
    ``ProtocolError`` with HEADER_MISMATCH on any disagreement, missing
    required header, or untransmittable value.
    """

    def header(name: str) -> str | None:
        # RFC 9110 field names are case-insensitive.
        lowered = name.lower()
        for key, value in headers.items():
            if key.lower() == lowered:
                return value
        return None

    method = message.get("method")

    version_header = header("MCP-Protocol-Version")
    if version_header is None:
        raise ProtocolError(
            HEADER_MISMATCH,
            "Missing required header: MCP-Protocol-Version",
        )
    body_version = meta.get(META_PROTOCOL_VERSION)
    if version_header != body_version:
        raise ProtocolError(
            HEADER_MISMATCH,
            f"Header mismatch: MCP-Protocol-Version header value "
            f"{version_header!r} does not match body value {body_version!r}",
        )

    method_header = header("Mcp-Method")
    if method_header is None:
        raise ProtocolError(HEADER_MISMATCH, "Missing required header: Mcp-Method")
    # The Base64 sentinel is defined for Mcp-Name and Mcp-Param-* only, so an
    # Mcp-Method value is compared as sent. The parser reads header bytes as
    # Latin-1, so a value outside visible ASCII could otherwise equal a body
    # method spelled in those characters: it is refused for what it holds.
    for name, value in (("MCP-Protocol-Version", version_header),
                        ("Mcp-Method", method_header)):
        if not _header_value_is_transmittable(value):
            raise ProtocolError(
                HEADER_MISMATCH,
                f"{name} contains characters a header value may not carry",
            )
    if method_header != method:
        raise ProtocolError(
            HEADER_MISMATCH,
            f"Header mismatch: Mcp-Method header value {method_header!r} "
            f"does not match body value {method!r}",
        )

    source = NAME_HEADER_SOURCE.get(method or "")
    if source is None:
        return

    name_header = header("Mcp-Name")
    if name_header is None:
        raise ProtocolError(
            HEADER_MISMATCH,
            f"Missing required header: Mcp-Name (required for {method})",
        )
    if not _header_value_is_transmittable(name_header):
        raise ProtocolError(
            HEADER_MISMATCH,
            "Mcp-Name contains characters that require the Base64 sentinel encoding",
        )
    params = message.get("params")
    body_name = params.get(source) if isinstance(params, dict) else None
    if decode_header_value(name_header) != body_name:
        raise ProtocolError(
            HEADER_MISMATCH,
            f"Header mismatch: Mcp-Name header value {name_header!r} does "
            f"not match body value {body_name!r}",
        )


# --------------------------------------------------- envelope and `_meta`


def _refuse_constant(text: str):
    raise ProtocolError(PARSE_ERROR, f"Parse error: {text} is not a JSON value")


def _finite_float(text: str) -> float:
    value = float(text)
    if not math.isfinite(value):
        raise ProtocolError(
            PARSE_ERROR, f"Parse error: the number {text} is out of range"
        )
    return value


def _object_without_repeats(pairs: list) -> dict:
    """A JSON object whose member names are all different.

    A name given twice is read by one party as its first value and by another
    as its last, so a header mirrored from the body (``Mcp-Method``) could
    agree with the one and the dispatcher act on the other.
    """
    names = [name for name, _ in pairs]
    if len(set(names)) != len(names):
        repeated = next(name for name in names if names.count(name) > 1)
        raise ProtocolError(
            PARSE_ERROR, f"Parse error: the member {repeated!r} appears twice"
        )
    return dict(pairs)


def parse_message(raw: bytes) -> Any:
    """The JSON value a request body holds.

    Python's decoder also reads ``NaN``, ``Infinity`` and numbers too large
    to hold, none of which is JSON, and any of which would reach a Blender
    property as a value no panel can enter. All are refused here.
    """
    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=_refuse_constant,
            parse_float=_finite_float,
            object_pairs_hook=_object_without_repeats,
        )
    # ValueError covers bad syntax, bad UTF-8 and an integer with more digits
    # than the interpreter reads.
    except (ValueError, RecursionError) as exc:
        raise ProtocolError(PARSE_ERROR, "Parse error") from exc


def refuse_unencodable_text(message: Any) -> None:
    """Refuse a message holding a string that is not Unicode text.

    JSON's ``\\ud800`` escape spells half of a surrogate pair, which is no
    character at all: such a string cannot be written as UTF-8, and RFC 7493
    2.1 has a receiver refuse it rather than pass it on. Here it would be
    echoed back as the response's id or progress token, quoted in an error
    message, or handed to Blender as a name. The whole message is refused as
    an invalid request, without its id, since the id may be the string.
    """
    pending = [message]
    while pending:
        value = pending.pop()
        if isinstance(value, dict):
            pending.extend(value.keys())
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
        elif isinstance(value, str):
            try:
                value.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ProtocolError(
                    INVALID_REQUEST,
                    "The message holds a string that is not Unicode text (an "
                    "unpaired surrogate escape)",
                ) from exc


def is_request_id(value: Any) -> bool:
    """Whether *value* is a request id or progress token: a string or integer.

    JSON does not tell 1.0 from 1, so a whole float is an integer. bool is a
    subclass of int in Python and is not one.
    """
    if isinstance(value, bool):
        return False
    if isinstance(value, float):
        return value.is_integer()
    return isinstance(value, (str, int))


def validate_progress_token(meta: dict[str, Any]) -> Any:
    """The request's progress token, or None when it asked for no progress.

    The token is echoed in every progress notification, so one of another
    type would make this server send notifications the schema refuses.
    """
    if "progressToken" not in meta:
        return None
    token = meta["progressToken"]
    if not is_request_id(token):
        raise ProtocolError(
            INVALID_PARAMS, "'progressToken' must be a string or an integer"
        )
    return token


# The members of ClientCapabilities that every served revision types as an
# object. A member of another type is a malformed request, not a client that
# supports less.
_CAPABILITY_OBJECTS = (
    "elicitation", "experimental", "extensions", "roots", "sampling", "tasks"
)

# LoggingLevel of 2026-07-28: the levels `_meta.io.modelcontextprotocol/logLevel`
# may name.
LOGGING_LEVELS = (
    "debug", "info", "notice", "warning", "error", "critical", "alert",
    "emergency",
)


def validate_client_capabilities(capabilities: dict[str, Any], where: str) -> None:
    """Refuse client capabilities whose members are not the objects the schema
    types them as. *where* names the member for the message."""
    for member in _CAPABILITY_OBJECTS:
        if member in capabilities and not isinstance(capabilities[member], dict):
            raise ProtocolError(
                INVALID_PARAMS, f"{where}.{member} must be an object"
            )


def validate_client_info(info: Any, where: str) -> None:
    """Refuse a client identity that is not an Implementation: an object with
    a string ``name`` and ``version``, whose optional text members are
    strings."""
    if not isinstance(info, dict):
        raise ProtocolError(INVALID_PARAMS, f"{where} must be an object")
    for member in ("name", "version"):
        if not isinstance(info.get(member), str):
            raise ProtocolError(
                INVALID_PARAMS, f"{where}.{member} is required and must be a string"
            )
    for member in ("title", "description", "websiteUrl"):
        if member in info and not isinstance(info[member], str):
            raise ProtocolError(
                INVALID_PARAMS, f"{where}.{member} must be a string"
            )


def validate_meta_object(message: dict[str, Any]) -> None:
    """Refuse a request whose ``params._meta`` is present and not an object,
    and one whose progress token is neither a string nor an integer.

    ``request_meta`` reads such a member as absent, which would serve the
    request as if the client had sent none. The token is checked for every
    method, not only the one that reports progress: a request naming one the
    schema refuses is malformed whatever it asks for.
    """
    params = message.get("params")
    if isinstance(params, dict) and "_meta" in params:
        if not isinstance(params["_meta"], dict):
            raise ProtocolError(INVALID_PARAMS, "'_meta' must be an object")
    validate_progress_token(request_meta(message))


def validate_envelope(message: Any) -> None:
    """Check *message* is a single JSON-RPC request or notification.

    One POST carries exactly one of those. An array (the batch form), a
    response frame sent by a client, and a request whose id is null are all
    rejected here rather than being partially served.
    """
    if isinstance(message, list):
        raise ProtocolError(
            INVALID_REQUEST,
            "JSON-RPC batching is not supported: send one request or "
            "notification per POST",
        )
    if not isinstance(message, dict):
        raise ProtocolError(INVALID_REQUEST, "Request body must be a JSON-RPC object")
    if message.get("jsonrpc") != "2.0":
        raise ProtocolError(INVALID_REQUEST, 'Request body must carry "jsonrpc": "2.0"')
    if "result" in message or "error" in message:
        raise ProtocolError(
            INVALID_REQUEST,
            "Clients must not send JSON-RPC responses to this endpoint",
        )
    method = message.get("method")
    if not isinstance(method, str) or not method:
        raise ProtocolError(
            INVALID_REQUEST, 'Request body must carry a non-empty "method"'
        )
    if "id" in message and message["id"] is None:
        raise ProtocolError(
            INVALID_REQUEST,
            "A request id must be a string or an integer; use a notification "
            '(omit "id") when no response is wanted',
        )
    if "id" in message and not is_request_id(message["id"]):
        raise ProtocolError(
            INVALID_REQUEST, "A request id must be a string or an integer"
        )
    # Present, it is an object: JSON-RPC's "params" is a structured value, so
    # null is no more an empty one than a null id is a missing id.
    if "params" in message and not isinstance(message["params"], dict):
        raise ProtocolError(INVALID_REQUEST, '"params" must be an object')


def request_meta(message: dict[str, Any]) -> dict[str, Any]:
    """The `_meta` object of a request's params, or an empty dict."""
    params = message.get("params")
    if not isinstance(params, dict):
        return {}
    meta = params.get("_meta")
    return meta if isinstance(meta, dict) else {}


def era_of_request(message: dict[str, Any], headers: dict[str, str]) -> str:
    """Which protocol era *message* is written in.

    A request is modern when it describes itself: either its `_meta` carries
    a protocol version, or its ``MCP-Protocol-Version`` header names a version
    from the modern era. Anything else is legacy, which covers the
    ``initialize`` handshake and every request that follows it.

    The header is consulted as well as the body so that a modern client which
    omits `_meta` is answered with the specific error naming what is missing,
    rather than being served silently under legacy rules.
    """
    if request_meta(message).get(META_PROTOCOL_VERSION) is not None:
        return ERA_MODERN
    for key, value in headers.items():
        if (
            key.lower() == "mcp-protocol-version"
            and _is_version_string(value)
            and value >= MODERN_ERA_FLOOR
        ):
            return ERA_MODERN
    return ERA_LEGACY


def _is_version_string(value: str) -> bool:
    """True for a date-stamped revision name such as ``2026-07-28``.

    Only such a name orders correctly under string comparison. Anything else
    in the header (a typo, a word) would compare above the floor merely
    because a letter sorts after a digit, and be served as a modern request
    missing its metadata instead of being refused as the bad version it is.
    """
    parts = value.split("-")
    return (
        len(parts) == 3
        and [len(part) for part in parts] == [4, 2, 2]
        and all(part.isascii() and part.isdigit() for part in parts)
    )


def validate_modern_meta(meta: dict[str, Any]) -> None:
    """Check the `_meta` fields every modern request is required to carry.

    ``protocolVersion`` and ``clientCapabilities`` are both required. A
    version the server does not serve is refused by name, with the list of
    versions it does serve, so the client can pick one and retry.
    """
    version = meta.get(META_PROTOCOL_VERSION)
    if not isinstance(version, str) or not version:
        raise ProtocolError(
            INVALID_PARAMS,
            f"Missing required request metadata: params._meta[{META_PROTOCOL_VERSION!r}]",
        )
    if version not in MODERN_PROTOCOL_VERSIONS:
        raise ProtocolError(
            UNSUPPORTED_PROTOCOL_VERSION,
            "Unsupported protocol version",
            {
                "supported": list(MODERN_PROTOCOL_VERSIONS),
                "requested": version,
            },
        )
    capabilities = meta.get(META_CLIENT_CAPABILITIES)
    if not isinstance(capabilities, dict):
        raise ProtocolError(
            INVALID_PARAMS,
            f"Missing required request metadata: params._meta[{META_CLIENT_CAPABILITIES!r}]",
        )
    validate_client_capabilities(capabilities, f"params._meta[{META_CLIENT_CAPABILITIES!r}]")
    if META_CLIENT_INFO in meta:
        validate_client_info(meta[META_CLIENT_INFO], f"params._meta[{META_CLIENT_INFO!r}]")
    if META_LOG_LEVEL in meta and meta[META_LOG_LEVEL] not in LOGGING_LEVELS:
        raise ProtocolError(
            INVALID_PARAMS,
            f"params._meta[{META_LOG_LEVEL!r}] must be one of "
            f"{', '.join(LOGGING_LEVELS)}",
        )


def reject_unknown_cursor(params: dict[str, Any]) -> None:
    """Refuse a pagination cursor, because this server mints none.

    Every list this server serves fits in one page, so it never returns a
    ``nextCursor``. A cursor arriving here was therefore not issued by this
    server, and serving page one in answer to it would silently repeat
    results the client believes it has already read.
    """
    if "cursor" in params and params.get("cursor") is not None:
        raise ProtocolError(
            INVALID_PARAMS,
            "Invalid cursor: this server returns every list in a single page "
            "and issues no pagination cursors",
        )


# ------------------------------------------------------- initialize era


def negotiate_legacy_version(requested: Any) -> str:
    """The protocol version an ``initialize`` naming *requested* is answered with.

    A version this server serves in the initialize era is echoed back, as the
    revision requires; any other is answered with the newest such version, and
    a client that cannot speak it is expected to disconnect.
    """
    if requested in LEGACY_PROTOCOL_VERSIONS:
        return requested
    return LEGACY_PROTOCOL_VERSION


def validate_initialize_params(params: dict[str, Any]) -> None:
    """Check the members an ``initialize`` request is required to carry.

    The handshake cannot negotiate without the client's version, and the
    revisions require its capabilities and identity alongside it. A request
    missing any of the three is malformed, so it mints no session.
    """
    version = params.get("protocolVersion")
    if not isinstance(version, str) or not version:
        raise ProtocolError(
            INVALID_PARAMS,
            "initialize requires params.protocolVersion, a non-empty string",
        )
    for member in ("capabilities", "clientInfo"):
        if not isinstance(params.get(member), dict):
            raise ProtocolError(
                INVALID_PARAMS, f"initialize requires params.{member}, an object"
            )
    validate_client_capabilities(params["capabilities"], "params.capabilities")
    validate_client_info(params["clientInfo"], "params.clientInfo")


def validate_legacy_version_header(headers: dict[str, str]) -> None:
    """Refuse an initialize-era request whose version header names no served version.

    The header is optional in that era, since the session already fixes the
    version, but a value that is present and not a version this server
    negotiates must be answered 400, which INVALID_REQUEST carries on every
    session.
    """
    for key, value in headers.items():
        if key.lower() == "mcp-protocol-version":
            if value not in LEGACY_PROTOCOL_VERSIONS:
                raise ProtocolError(
                    INVALID_REQUEST,
                    f"Unsupported MCP-Protocol-Version header {value!r}: a "
                    "session opened with initialize speaks one of "
                    f"{', '.join(LEGACY_PROTOCOL_VERSIONS)}",
                    {
                        "supported": list(LEGACY_PROTOCOL_VERSIONS),
                        "requested": value,
                    },
                )
            return


# ------------------------------------------------------ method errors


def resource_not_found(uri: str, *, era: str) -> ProtocolError:
    """The error for a ``resources/read`` of a URI this server does not serve.

    The code is the one the client's revision defines: -32602 in 2026-07-28,
    which forbids -32002, and -32002 in the initialize era, which defines it.
    """
    code = LEGACY_RESOURCE_NOT_FOUND if era == ERA_LEGACY else INVALID_PARAMS
    return ProtocolError(code, f"Resource not found: {uri}", {"uri": uri})


def validate_input_response_params(params: dict[str, Any]) -> None:
    """Check the multi round-trip members of a retried request, if present.

    This server never answers with an InputRequiredResult, so it has nothing
    to read from them and ignores what they carry. Their types are still part
    of the request schema, and one of the wrong type is a malformed request.
    """
    if "inputResponses" in params and not isinstance(params["inputResponses"], dict):
        raise ProtocolError(INVALID_PARAMS, "'inputResponses' must be an object")
    if "requestState" in params and not isinstance(params["requestState"], str):
        raise ProtocolError(INVALID_PARAMS, "'requestState' must be a string")


# The boolean members of a `subscriptions/listen` notification filter.
_LISTEN_FLAGS = ("toolsListChanged", "promptsListChanged", "resourcesListChanged")


def validate_listen_filter(params: dict[str, Any]) -> dict[str, Any]:
    """Return the notification filter of a ``subscriptions/listen`` request.

    The filter is required, and each member it names has a fixed type. A
    filter that breaks either rule is a malformed request rather than an
    empty subscription, which would acknowledge a stream the client did not
    ask for.
    """
    notifications = params.get("notifications")
    if not isinstance(notifications, dict):
        raise ProtocolError(
            INVALID_PARAMS,
            "subscriptions/listen requires params.notifications, an object",
        )
    for flag in _LISTEN_FLAGS:
        if flag in notifications and not isinstance(notifications[flag], bool):
            raise ProtocolError(
                INVALID_PARAMS, f"notifications.{flag} must be a boolean"
            )
    uris = notifications.get("resourceSubscriptions")
    if uris is not None and not (
        isinstance(uris, list) and all(isinstance(uri, str) for uri in uris)
    ):
        raise ProtocolError(
            INVALID_PARAMS,
            "notifications.resourceSubscriptions must be an array of strings",
        )
    return notifications


# ------------------------------------------------------------- hosts

# The names a request to this server may carry in Host or Origin. The server
# binds to localhost only, so a request naming any other host reached it
# through a name the attacker controls: a DNS-rebinding page resolves its own
# domain to 127.0.0.1, and the browser then sends that domain in both headers.
# RFC 3986 3.2: an authority here is host [":" port], the port digits only (and
# possibly none). The match is on the whole value, so a character past the host
# (a "#", "?" or "/" a URL parser would cut the value at, or a tab it would
# drop) is not read around: it makes the value no host at all.
_AUTHORITY = re.compile(
    r"(?P<host>localhost|127\.0\.0\.1|\[::1\])(?::(?P<port>[0-9]{0,5}))?",
    re.IGNORECASE | re.ASCII,
)
_ORIGIN = re.compile(
    r"https?://(?P<authority>[^/?#@\\\s]*)", re.IGNORECASE | re.ASCII
)


def is_loopback_authority(authority: str) -> bool:
    """True when a Host header value names this machine's loopback interface.

    The port is not compared (only a client that already reached the bound
    port can send the header at all), but it must be one: digits up to 65535.
    """
    match = _AUTHORITY.fullmatch(authority)
    if match is None:
        return False
    port = match.group("port")
    return not port or int(port) <= 65535


def is_loopback_origin(origin: str) -> bool:
    """True when an Origin header value is a page served from loopback.

    An origin is exactly ``scheme://host[:port]`` (RFC 6454 7), http or https.
    An empty, unparseable or opaque origin (``null``, ``file://``), one with a
    path, query or fragment, userinfo, or another scheme is not.
    """
    match = _ORIGIN.fullmatch(origin)
    return match is not None and is_loopback_authority(match.group("authority"))
