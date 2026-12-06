# File: _session_cbor_dict_refuses_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: Apache v2.0

"""A session that cannot name its parameters or its output directory is not
saved with empty ones: ``fixed_session_to_cbor_dict`` lets the failure out."""

from types import SimpleNamespace

import pytest

from .._session_ import fixed_session_to_cbor_dict


class _BrokenParams:
    def items(self):
        raise RuntimeError("param table unreadable")


def _session(param, output):
    return SimpleNamespace(
        session=SimpleNamespace(param=param),
        info=SimpleNamespace(name="s", path="/p"),
        output=output,
        _cmd_path="",
    )


def test_a_readable_session_is_described():
    out = _session({"dt": 0.01, "arr": [1, 2]}, SimpleNamespace(path="/out"))
    d = fixed_session_to_cbor_dict(out, b"x")
    assert d["params"] == {"dt": 0.01}
    assert d["output_path"] == "/out"


def test_unreadable_params_are_refused_not_saved_empty():
    with pytest.raises(RuntimeError, match="param table unreadable"):
        fixed_session_to_cbor_dict(_session(_BrokenParams(), SimpleNamespace(path="/out")), b"x")


def test_an_unreadable_output_path_is_refused_not_saved_empty():
    class _NoPath:
        @property
        def path(self):
            raise OSError("output directory unreachable")

    with pytest.raises(OSError, match="output directory unreachable"):
        fixed_session_to_cbor_dict(_session({}, _NoPath()), b"x")
