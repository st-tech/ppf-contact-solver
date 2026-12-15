# File: list_buttons.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# When a list's Remove and move buttons can act.
#
# The operators behind them refuse (or do nothing) when the list's selected
# row is not a row, or when a move would leave the list. The panels grey the
# button under the same test, so a lit button always acts.


def can_remove(collection, index: int) -> bool:
    """True when *index* names a row of *collection*."""
    return 0 <= index < len(collection)


def can_move(collection, index: int, direction: int) -> bool:
    """True when the row at *index* has a row to swap with at *direction*."""
    return can_remove(collection, index) and can_remove(collection, index + direction)
