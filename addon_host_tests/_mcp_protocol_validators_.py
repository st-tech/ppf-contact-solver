# File: addon_host_tests/_mcp_protocol_validators_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The request validators of `mcp/protocol.py`, called directly: each refuses
# what the schema types otherwise and accepts what it allows, including the
# empty, the zero and the absent.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def proto():
    return load_addon_module("mcp.protocol")


def _refused(proto, call, *args, text=None):
    with pytest.raises(proto.ProtocolError) as caught:
        call(*args)
    assert caught.value.code == proto.INVALID_PARAMS
    if text is not None:
        assert text in caught.value.message
    return caught.value


def test_a_client_identity_is_an_object_with_a_name_and_a_version(proto):
    proto.validate_client_info({"name": "c", "version": "1"}, "info")
    proto.validate_client_info({"name": "", "version": ""}, "info")
    for info in (None, [], "x", 0, ["name"]):
        _refused(proto, proto.validate_client_info, info, "info", text="info must be an object")
    for info, member in (({"version": "1"}, "name"), ({"name": "c"}, "version"),
                         ({"name": 1, "version": "1"}, "name"),
                         ({"name": "c", "version": None}, "version"),
                         ({"name": "c", "version": 1.0}, "version"),
                         ({"name": ["c"], "version": "1"}, "name")):
        _refused(proto, proto.validate_client_info, info, "info",
                 text=f"info.{member} is required and must be a string")


def test_the_optional_text_members_of_an_identity_are_strings(proto):
    base = {"name": "c", "version": "1"}
    for member in ("title", "description", "websiteUrl"):
        proto.validate_client_info({**base, member: "text"}, "i")
        proto.validate_client_info({**base, member: ""}, "i")
        for bad in (None, 0, 1.5, [], {}, True):
            _refused(proto, proto.validate_client_info, {**base, member: bad}, "i",
                     text=f"i.{member} must be a string")
    proto.validate_client_info({**base, "other": 5}, "i")


def test_client_capabilities_are_objects_where_the_schema_says_so(proto):
    proto.validate_client_capabilities({}, "caps")
    members = ("elicitation", "experimental", "extensions", "roots", "sampling", "tasks")
    proto.validate_client_capabilities({m: {} for m in members}, "caps")
    proto.validate_client_capabilities({m: {"a": 1} for m in members}, "caps")
    proto.validate_client_capabilities({"unknown": 5}, "caps")
    for member in members:
        for bad in (None, 0, False, "x", [], [1]):
            _refused(proto, proto.validate_client_capabilities, {member: bad}, "caps",
                     text=f"caps.{member} must be an object")


def test_a_progress_token_is_a_string_or_a_whole_number(proto):
    assert proto.validate_progress_token({}) is None
    for token in ("t", "", 0, 7, -3, 1.0):
        assert proto.validate_progress_token({"progressToken": token}) == token
    for bad in (None, True, False, 1.5, [], {}, float("nan"), float("inf")):
        if isinstance(bad, float) and bad != bad:
            with pytest.raises((proto.ProtocolError, ValueError, OverflowError)):
                proto.validate_progress_token({"progressToken": bad})
            continue
        _refused(proto, proto.validate_progress_token, {"progressToken": bad},
                 text="'progressToken' must be a string or an integer")


def test_a_request_id_is_a_string_or_an_integer_and_never_a_bool(proto):
    for good in ("a", "", 0, 5, -1, 2.0):
        assert proto.is_request_id(good), good
    for bad in (True, False, None, 1.5, [], {}, b"x"):
        assert not proto.is_request_id(bad), bad


def test_a_meta_that_is_present_must_be_an_object(proto):
    proto.validate_meta_object({})
    proto.validate_meta_object({"params": {}})
    proto.validate_meta_object({"params": {"_meta": {}}})
    proto.validate_meta_object({"params": {"_meta": {"progressToken": 0}}})
    proto.validate_meta_object({"params": [1]})
    proto.validate_meta_object({"params": None})
    for bad in (None, 0, "x", [], [1], False):
        _refused(proto, proto.validate_meta_object, {"params": {"_meta": bad}},
                 text="'_meta' must be an object")


def test_the_progress_token_is_judged_for_every_method(proto):
    for method in ("tools/call", "tools/list", "ping", "anything"):
        message = {"method": method, "params": {"_meta": {"progressToken": True}}}
        _refused(proto, proto.validate_meta_object, message,
                 text="'progressToken' must be a string or an integer")
        proto.validate_meta_object(
            {"method": method, "params": {"_meta": {"progressToken": "ok"}}})


def test_an_envelope_is_one_request_or_notification(proto):
    def refuse(message, text):
        with pytest.raises(proto.ProtocolError) as caught:
            proto.validate_envelope(message)
        assert caught.value.code == proto.INVALID_REQUEST
        assert text in caught.value.message

    good = {"jsonrpc": "2.0", "method": "ping"}
    proto.validate_envelope(good)
    proto.validate_envelope({**good, "id": 0})
    proto.validate_envelope({**good, "id": ""})
    proto.validate_envelope({**good, "id": 2.0})
    proto.validate_envelope({**good, "params": {}})
    refuse([good], "batching")
    refuse([], "batching")
    for body in (None, 1, "x", True):
        refuse(body, "JSON-RPC object")
    refuse({"method": "ping"}, '"jsonrpc": "2.0"')
    refuse({**good, "jsonrpc": "1.0"}, '"jsonrpc": "2.0"')
    refuse({**good, "result": {}}, "must not send JSON-RPC responses")
    refuse({**good, "error": {}}, "must not send JSON-RPC responses")
    for method in (None, "", 5, ["ping"]):
        refuse({"jsonrpc": "2.0", "method": method}, "non-empty")
    refuse({"jsonrpc": "2.0"}, "non-empty")
    refuse({**good, "id": None}, "must be a string or an integer")
    refuse({**good, "id": True}, "string or an integer")
    refuse({**good, "id": 1.5}, "string or an integer")
    refuse({**good, "id": []}, "string or an integer")
    refuse({**good, "params": None}, '"params" must be an object')
    refuse({**good, "params": []}, '"params" must be an object')
    refuse({**good, "params": "x"}, '"params" must be an object')


def test_request_meta_reads_the_object_or_an_empty_one(proto):
    assert proto.request_meta({"params": {"_meta": {"a": 1}}}) == {"a": 1}
    assert proto.request_meta({"params": {"_meta": {}}}) == {}
    for message in ({}, {"params": None}, {"params": []}, {"params": {}},
                    {"params": {"_meta": None}}, {"params": {"_meta": [1]}}):
        assert proto.request_meta(message) == {}
