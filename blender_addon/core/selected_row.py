# File: selected_row.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
#
# Selecting what a panel operator acts on, for a caller that is not the panel
# (an MCP tool or the scripting API), without leaving the artist's selection
# moved by a call that did nothing.

import contextlib


def name_key(prop: str) -> str:
    """Where a dropdown kept by name (models/enum_props.py) stores its choice."""
    return prop + "_name"


@contextlib.contextmanager
def selected_row(owner, prop: str, value, keep: bool = True):
    """Select the row a panel operator is to act on, for the call inside.

    The panel's operators act on whatever its list or pulldown has selected,
    so a handler selects what it names first, as a click would. A refused or
    failed call puts the selection back, and so does a successful one when
    *keep* is False.
    """
    before = getattr(owner, prop)
    # A dropdown kept by name (models/enum_props.py) is put back to what it
    # had stored, which may name an item that is not listed now.
    key = name_key(prop)
    stored = owner.get(key) if hasattr(owner, "get") else None
    kept_by_name_ = stored is not None

    def restore():
        if kept_by_name_:
            if before != "NONE":
                setattr(owner, prop, before)
            owner[key] = stored
            return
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
