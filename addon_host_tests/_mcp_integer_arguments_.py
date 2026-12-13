# File: addon_host_tests/_mcp_integer_arguments_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# How a whole number given to a tool is read (`mcp/decorators.py`): ASCII
# digits and a leading minus only, a whole float, never a bool, within the 32
# bits a Blender property holds, and a refusal that quotes the text it was
# given without printing a megabyte of it.

from __future__ import annotations

import pytest

from conftest import load_addon_module


@pytest.fixture(scope="module")
def dec():
    return load_addon_module("mcp.decorators")


@pytest.mark.parametrize("text, number", [
    ("0", 0), ("10", 10), ("-3", -3), ("007", 7), ("-0", 0),
    ("2147483647", 2147483647), ("-2147483648", -2147483648),
    ("0" * 50 + "5", 5),
])
def test_text_that_spells_a_whole_number_is_that_number(dec, text, number):
    assert dec.whole_number_text(text) == number
    assert dec.integer_argument("n", text) == number


@pytest.mark.parametrize("text", [
    "", "-", "--1", "+1", " 1", "1 ", "1_0", "1.0", "1e3", "0x10", "ten",
    "１２", "١٢", "1\n", "- 1",
])
def test_text_int_would_take_but_a_reader_would_not_is_refused(dec, text):
    assert dec.whole_number_text(text) is None
    with pytest.raises(dec.ValidationError, match="must be an integer"):
        dec.integer_argument("n", text)


def test_the_digit_cap_counts_significant_digits_only(dec):
    assert dec.whole_number_text("9" * 20) == int("9" * 20)
    assert dec.whole_number_text("1" + "0" * 20) is None
    assert dec.whole_number_text("0" * 100 + "9" * 20) == int("9" * 20)
    assert dec.whole_number_text("-" + "9" * 21) is None
    assert dec.whole_number_text("9" * 5000) is None


def test_a_number_past_32_bits_is_refused_by_name(dec):
    for value in (2147483648, -2147483649, 10 ** 12, "2147483648", 3e9):
        with pytest.raises(dec.ValidationError, match=r"'n' must be within"):
            dec.integer_argument("n", value)
    assert dec.integer_argument("n", 2147483647) == 2147483647
    assert dec.integer_argument("n", -2147483648) == -2147483648


def test_a_float_is_read_only_when_it_is_whole(dec):
    assert dec.integer_argument("n", 10.0) == 10
    assert dec.integer_argument("n", -0.0) == 0
    assert dec.integer_argument("n", 0.0) == 0
    for value in (10.5, 0.1, -2.000001, float("inf"), float("nan")):
        with pytest.raises((dec.ValidationError, OverflowError, ValueError)):
            dec.integer_argument("n", value)
    with pytest.raises(dec.ValidationError, match="whole number"):
        dec.integer_argument("n", 10.5)


def test_a_bool_none_list_and_dict_are_no_integer(dec):
    for value in (True, False, None, [1], {"a": 1}, (1,)):
        with pytest.raises(dec.ValidationError, match="must be an integer"):
            dec.integer_argument("n", value)
    assert dec.integer_argument("n", 0) == 0
    assert dec.integer_argument("n", 1) == 1


def test_a_refused_text_is_quoted_and_a_long_one_is_cut_and_said(dec):
    assert dec.clipped_repr("abc") == "'abc'"
    assert dec.clipped_repr("") == "''"
    assert dec.clipped_repr("a" * 40) == repr("a" * 40)
    cut = dec.clipped_repr("a" * 41)
    assert cut == f"{'a' * 40!r}... (41 characters in all)"
    assert dec.clipped_repr("a" * 1000).endswith("(1000 characters in all)")
    assert dec.clipped_repr("abcdef", limit=5) == "'abcde'... (6 characters in all)"
    with pytest.raises(dec.ValidationError) as caught:
        dec.integer_argument("n", "x" * 5000)
    assert len(str(caught.value)) < 200
    assert "5000 characters in all" in str(caught.value)


def test_a_bool_text_is_read_by_one_rule(dec):
    for text in ("true", "TRUE", " True ", "1", "yes", "on"):
        assert dec.parse_bool_text(text) is True, text
    for text in ("false", "0", "no", "off", "", "  "):
        assert dec.parse_bool_text(text) is False, text
    for text in ("2", "maybe", "t", "y"):
        assert dec.parse_bool_text(text) is None, text
