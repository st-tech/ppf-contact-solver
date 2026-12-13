# File: addon_host_tests/_float_text_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# The decimal a C float was written with (`core/float_text.py`): a float
# property widens to a double (0.3 reads 0.30000001192092896), and a reply, a
# message or a profile file shows the shortest decimal that is the same float.

from __future__ import annotations

import math
import struct

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def ft():
    return load_addon_module("core.float_text")


def _image(value):
    return struct.unpack("f", struct.pack("f", value))[0]


@pytest.mark.parametrize("written", [
    0.3, 0.001, 0.002, 9.8, 0.37, 1e-05, 1e9, 123456.7, 3.4028235e+38, 0.7,
])
def test_a_written_decimal_comes_back(ft, written):
    assert ft.float32_decimal(_image(written)) == written
    assert ft.decimal_floats(_image(written)) == written


def test_the_decimal_is_the_same_float(ft):
    for value in (0.1, 1 / 3, 2.5e-7, 77.77, 0.30000001):
        stored = _image(value)
        assert _image(ft.float32_decimal(stored)) == stored


def test_a_double_that_is_no_float_is_left_alone(ft):
    for value in (0.1, 1 / 3, math.pi, 1e-300):
        assert ft.decimal_floats(value) == value


def test_short_values_infinity_and_other_types_pass_through(ft):
    for value in (0.5, 2.0, 0.0, -0.25, 7, True, "0.30000001192092896", None):
        assert ft.decimal_floats(value) == value
    assert math.isinf(ft.decimal_floats(math.inf))
    assert math.isnan(ft.decimal_floats(math.nan))


def test_it_walks_dicts_and_lists(ft):
    reply = {"a": [_image(0.3), {"b": _image(0.002)}], "c": (_image(9.8), 1)}
    assert ft.decimal_floats(reply) == {"a": [0.3, {"b": 0.002}], "c": [9.8, 1]}


def test_the_largest_float_has_a_decimal(ft):
    biggest = struct.unpack("f", struct.pack("I", 0x7F7FFFFF))[0]
    assert ft.float32_decimal(biggest) == 3.4028235e+38


def test_the_short_decimal_threshold_is_twelve_characters(ft):
    # 1.2197265625 is a float whose repr is 12 characters: "short already", so
    # it is left as it is, though a shorter decimal has the same image.
    short = 1.2197265625
    assert len(repr(short)) == 12 and _image(short) == short
    assert ft.decimal_floats(short) == short
    assert ft.float32_decimal(short) == 1.2197266
    # one character longer is shortened
    longer = 0.75146484375
    assert len(repr(longer)) == 13 and _image(longer) == longer
    assert ft.decimal_floats(longer) == 0.75146484


def test_a_magnitude_no_float_holds_is_returned_as_it_is(ft):
    past = 3.4028235677973366e+38
    for value in (past, -past, 1e39, -1e300):
        assert ft.float32_decimal(value) == value
        assert ft.decimal_floats(value) == value
    just_below = struct.unpack("f", struct.pack("I", 0x7F7FFFFF))[0]
    assert ft.float32_decimal(just_below) == 3.4028235e+38


def test_the_decimal_is_the_shortest_one(ft):
    # 0.118511446 needs nine digits; 1.0000001 needs eight; 0.5 needs one.
    assert ft.float32_decimal(_image(0.118511446)) == 0.118511446
    assert ft.float32_decimal(_image(1.0000001)) == 1.0000001
    assert ft.float32_decimal(0.5) == 0.5
    import random
    rng = random.Random(7)
    for _ in range(2000):
        bits = rng.getrandbits(32) & 0x7FFFFFFF
        value = struct.unpack("f", struct.pack("I", bits))[0]
        if not math.isfinite(value):
            continue
        got = ft.float32_decimal(value)
        assert _image(got) == value
        digits = len(repr(got).replace("-", "").replace(".", "").lstrip("0").split("e")[0].rstrip("0") or "0")
        for fewer in range(1, max(1, digits)):
            assert _image(float("%.*g" % (fewer, value))) != value
