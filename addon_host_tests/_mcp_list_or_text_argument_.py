# File: _mcp_list_or_text_argument_.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# An argument typed `list[int] | str` takes a real list as well as text: the
# union is checked by its members, not by their names.

import pytest

from conftest import load_addon_module

D = load_addon_module("mcp.decorators")


def test_a_list_is_taken_by_a_list_or_text_union():
    assert D.checked_argument("x", [0, 7], list[int] | str) == [0, 7]
    assert D.checked_argument("x", (0, 7), list[int] | str) == [0, 7]


def test_text_is_still_taken_and_an_item_is_still_checked():
    assert D.checked_argument("x", "0-7", list[int] | str) == "0-7"
    with pytest.raises(D.ValidationError):
        D.checked_argument("x", ["a"], list[int] | str)


def test_another_type_is_refused():
    with pytest.raises(D.ValidationError):
        D.checked_argument("x", 3.5, list[int] | str)
