# File: selected_row.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Selecting what a panel operator acts on, for a caller that is not the panel
# (an MCP tool or the scripting API), without leaving the artist's selection
# moved by a call that did nothing.

import contextlib


@contextlib.contextmanager
def selected_row(owner, prop: str, value, keep: bool = True):
    """Select the row a panel operator is to act on, for the call inside.

    The panel's operators act on whatever its list or pulldown has selected,
    so a handler selects what it names first, as a click would. A refused or
    failed call puts the selection back, and so does a successful one when
    *keep* is False.
    """
    before = getattr(owner, prop)

    def restore():
        # A pulldown whose stored choice names no current item reads as "",
        # which cannot be written back; unsetting it is the way off the row.
        if before == "":
            owner.property_unset(prop)
        else:
            setattr(owner, prop, before)

    setattr(owner, prop, value)
    try:
        yield
    except BaseException:
        restore()
        raise
    if not keep:
        restore()
