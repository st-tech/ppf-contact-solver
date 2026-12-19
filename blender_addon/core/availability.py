# File: availability.py
# Code: Claude Code
# Review: Ryoichi Ando (ryoichi.ando@zozo.com)
# License: GPL-3.0-or-later
"""One predicate for an operator's availability: its poll.

Blender asks an operator's poll before it runs it, but not again when the run
waits behind a dialog or a file browser (``invoke_props_dialog``,
``invoke_confirm``, ``fileselect_add``): the state can change between the click
and the OK (a run starts, the server goes away, a capture begins, the object is
deleted). An ``execute`` that did not look again then acted on a state its own
poll refuses.

``refuse_when_unavailable`` makes ``execute`` begin with the same ``poll``,
applied to the class, so the two cannot name different conditions. A refusal is
an error report and ``CANCELLED`` with nothing changed.
"""

import functools

from ..i18n.text import iface_


def refuse_when_unavailable(cls):
    """Class decorator: ``execute`` refuses whenever the class's poll does."""
    inner = cls.execute

    @functools.wraps(inner)
    def execute(self, context):
        # A subclass that only overrides poll is judged by its own poll.
        owner = type(self) if isinstance(self, cls) else cls
        if not owner.poll(context):
            # [feature] msg:refuse_when_unavailable.is_not_available_in_the_current
            self.report(
                {"ERROR"},
                iface_("{name} is not available in the current state").format(
                    name=iface_(owner.bl_label)
                ),
            )
            return {"CANCELLED"}
        return inner(self, context)

    cls.execute = execute
    return cls


def not_taken_up(op):
    """Report that the add-on turned the operator's request down, and cancel.

    The poll passed on the state before the events still queued; a request
    processed after one of them (a lost server) can be refused all the same.
    The reason is what the panel's status line then says.
    """
    from .facade import communicator

    op.report({"ERROR"}, iface_(communicator.info.status.value))
    return {"CANCELLED"}
